#!/usr/bin/env python3
"""
Grade ListVisualObservations outputs against human-annotated *visual* reasoning steps.

For every ListVisualObservations run (each source-VLM, both HumanGen and AIGen):
  * Skip questions with no annotation in AnnotationWebUIFull/annotations.json.
  * Validate the annotation: every step's "description" must start with
    "Visual: ", "Knowledge: ", or "Synthesis: ". A violation prints where and crashes.
  * Keep only the "Visual: " steps.
  * Ask Opus 4.8, per trial, whether the observations mention/attempt each visual step.
    An observation counts as an "attempt" even if it gets the step wrong; it only fails
    to count if it never engages with the thing the step is about.
  * Judge output is a JSON dict: {"reasoning": str, "attempted": ["yes"/"no", ...]}
    with one item per visual step.
  * Output mirrors the ListVisualObservations shape, one row per question, with
    per-trial judgments. A trial that can't be judged (5 retries exhausted) is recorded
    as the string "ERROR" in place of its judgment; reruns redo only ERROR/missing trials.

Run:
    conda run -n ai2thor3 python3 evaluate_list_obs_attempts.py <num_workers> [--no-moonshot] [--source HumanGen|AIGen] [--mock]
"""

import os
import sys
import json
import re
import time
import random
import argparse
import multiprocessing

import anthropic

# Reuse the model registry from the inference pipeline so the VLM list stays in sync.
from universal_vlm_inference_pipeline import MODELS, SKIP_MODELS
from openai_utils import CLAUDE_API_KEY

SCRIPT_DIR       = os.path.dirname(os.path.abspath(__file__))
RESULTS_BASE     = os.path.join(SCRIPT_DIR, 'UniversalVLMInferenceResults')
ANNOTATIONS_PATH = os.path.join(SCRIPT_DIR, 'AnnotationWebUIFull', 'annotations.json')

JUDGE_MODEL_ID       = 'claude-opus-4-8'
JUDGE_MAX_TOKENS     = 2048
MAX_RETRIES          = 5
SAVE_FREQ_PER_WORKER = 3

VALID_PREFIXES  = ('Visual: ', 'Knowledge: ', 'Synthesis: ')
VISUAL_PREFIX   = 'Visual: '

# Key names accepted from the judge (case-insensitive) — tolerates near-misses.
REASONING_KEYS = {'reasoning', 'reason', 'reasonings', 'rationale'}
ATTEMPTED_KEYS = {'attempted', 'attempt', 'attempts', 'attempted_steps', 'attempted_list'}


# ── Annotation handling ────────────────────────────────────────────────────────

def validate_annotation(example_id, steps):
    """Every step description must start with a valid prefix, else print + crash."""
    for i, step in enumerate(steps):
        desc = step.get('description', '')
        if not desc.startswith(VALID_PREFIXES):
            print(
                f"INVALID ANNOTATION: example '{example_id}', step {i + 1} (1-indexed):\n"
                f"  description does not start with 'Visual: ', 'Knowledge: ', or 'Synthesis: '.\n"
                f"  Offending description: {desc!r}",
                file=sys.stderr,
            )
            sys.exit(1)


def visual_steps_of(steps):
    """Return the descriptions of the 'Visual:' steps, prefix stripped."""
    return [s['description'][len(VISUAL_PREFIX):].strip()
            for s in steps
            if s.get('description', '').startswith(VISUAL_PREFIX)]


# ── Judge prompt + output parsing ──────────────────────────────────────────────

def make_judge_prompt(visual_steps, observations_text):
    steps_block = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(visual_steps))
    n = len(visual_steps)
    return f"""You are evaluating whether a set of visual observations attempts each of several required visual reasoning steps.

You are given two things:
1. A list of required VISUAL REASONING STEPS. Each step describes something that must be visually determined from an image in order to answer a question.
2. A block of VISUAL OBSERVATIONS: free-text output that another model produced when it was asked to list the visual observations needed to answer that question (it was told not to actually answer the question).

For EACH visual reasoning step, decide whether ANY part of the observations mentions or attempts that step.

The observations do NOT need to get the step correct in order to count as an attempt. They only need to mention or engage with the same thing the step is about.
- Example: if the step is "the shadows go from left to right", then it COUNTS as an attempt if the observations say "the shadows go from right to left" (wrong direction), or even "there are no shadows" (denies them) — because in both cases they engage with the shadows.
- However, it does NOT count as an attempt if the observations make no mention of shadows at all.

REQUIRED VISUAL REASONING STEPS:
{steps_block}

VISUAL OBSERVATIONS (between the markers):
<<<BEGIN OBSERVATIONS>>>
{observations_text}
<<<END OBSERVATIONS>>>

Respond with a single JSON object and nothing else. It must have exactly two fields:
- "reasoning": a string briefly explaining, step by step, why each step was or was not attempted.
- "attempted": a JSON list with exactly {n} items, one per step in the same order, where each item is "yes" (the observations mention or attempt that step) or "no" (they do not).

Output only the JSON object."""


def extract_json_obj(raw):
    """Pull a JSON object out of a possibly fenced / chatty response."""
    s = re.sub(r'```(?:json)?', '', raw).strip().strip('`').strip()
    try:
        return json.loads(s)
    except Exception:
        pass
    start, end = s.find('{'), s.rfind('}')
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(s[start:end + 1])
        except Exception:
            return None
    return None


def normalize_judge_obj(obj, n_steps):
    """Validate + normalize the judge output. Returns dict or None if invalid."""
    if not isinstance(obj, dict):
        return None
    reasoning, attempted = None, None
    for k, v in obj.items():
        kl = str(k).strip().lower()
        if reasoning is None and kl in REASONING_KEYS:
            reasoning = v
        if attempted is None and kl in ATTEMPTED_KEYS:
            attempted = v
    if reasoning is None or attempted is None:
        return None
    if not isinstance(attempted, list) or len(attempted) != n_steps:
        return None
    norm = []
    for item in attempted:
        s = str(item).strip().lower()
        if s in ('yes', 'y'):
            norm.append('yes')
        elif s in ('no', 'n'):
            norm.append('no')
        else:
            return None
    return {'reasoning': str(reasoning), 'attempted': norm}


# ── Judging ────────────────────────────────────────────────────────────────────

def judge_one_trial(client, visual_steps, observations_text, mock=False):
    """Judge a single trial. Returns {reasoning, attempted} or None on failure."""
    n = len(visual_steps)
    if n == 0:
        return {'reasoning': 'No visual steps to evaluate.', 'attempted': []}
    if mock or client is None:
        return {'reasoning': 'MOCK: not a real judgment',
                'attempted': [random.choice(['yes', 'no']) for _ in range(n)]}

    prompt = make_judge_prompt(visual_steps, observations_text)
    for attempt in range(MAX_RETRIES):
        try:
            resp = client.messages.create(
                model=JUDGE_MODEL_ID,
                max_tokens=JUDGE_MAX_TOKENS,
                messages=[{'role': 'user', 'content': [{'type': 'text', 'text': prompt}]}],
            )
            raw  = resp.content[0].text.strip()
            obj  = extract_json_obj(raw)
            norm = normalize_judge_obj(obj, n) if obj is not None else None
            if norm is not None:
                return norm
            print(f"    Invalid judge output, retrying ({attempt + 1}/{MAX_RETRIES})...",
                  file=sys.stderr)
        except Exception as exc:
            msg = str(exc).lower()
            if 'throttl' in msg or 'rate' in msg or 'overloaded' in msg or '429' in msg:
                wait = 2 ** attempt
                print(f"    Throttled, retrying in {wait}s ({attempt + 1}/{MAX_RETRIES})...",
                      file=sys.stderr)
                time.sleep(wait)
            else:
                print(f"    Error: {exc}", file=sys.stderr)
    print("    Max attempts exceeded", file=sys.stderr)
    return None


def judge_one_example(task, client, mock=False, tag=None):
    """Judge all needed trials for one question, preserving already-good trials."""
    ex_id        = task['example_id']
    visual_steps = task['visual_steps']
    trial_texts  = task['trial_texts']
    existing     = task['existing_outputs']

    outputs = []
    for i, obs_text in enumerate(trial_texts):
        prev = existing[i] if i < len(existing) else None
        if isinstance(prev, dict) and 'attempted' in prev:   # preserve good trial
            outputs.append(prev)
            continue
        result = judge_one_trial(client, visual_steps, obs_text, mock=mock)
        if result is None:
            outputs.append('ERROR')
            if tag:
                print(f"  [{tag}] {ex_id} ERROR on trial {i + 1}", flush=True)
        else:
            outputs.append(result)
            if tag:
                print(f"  [{tag}] {ex_id} trial {i + 1}/{len(trial_texts)} judged", flush=True)

    return {
        'example_id':   ex_id,
        'source_vlm':   task['source_vlm'],
        'example':      task['example'],
        'visual_steps': visual_steps,
        'outputs':      outputs,
    }


# ── Multiprocessing worker ─────────────────────────────────────────────────────

_judge_client = None
_judge_mock   = False

def _worker_init(mock):
    global _judge_client, _judge_mock
    _judge_mock   = mock
    _judge_client = None if mock else anthropic.Anthropic(api_key=CLAUDE_API_KEY)

def _worker_fn(task):
    tag = f"pid={os.getpid()} {task['source']}/{task['source_vlm_safe']}"
    return judge_one_example(task, _judge_client, mock=_judge_mock, tag=tag)


# ── Main ───────────────────────────────────────────────────────────────────────

def trial_needs_work(prev):
    return not (isinstance(prev, dict) and 'attempted' in prev)


def build_tasks(source, model_id, safe, source_rows, cached, annotations):
    """Assemble the (re)judge task list for one source-VLM. Crashes on bad annotations."""
    tasks = []
    n_no_ann, n_src_err, n_done = 0, 0, 0
    for ex_id, srow in source_rows.items():
        steps = annotations.get(ex_id, {}).get('steps', [])
        if not steps:                                   # absent OR seeded-but-empty
            n_no_ann += 1
            continue
        validate_annotation(ex_id, steps)               # print + crash on bad prefix
        if 'ERROR' in srow or not srow.get('outputs'):  # source produced no observations
            n_src_err += 1
            continue

        vsteps      = visual_steps_of(steps)
        trial_texts = [o.get('text', '') for o in srow['outputs']]
        existing    = cached.get(ex_id, {}).get('outputs', []) if ex_id in cached else []

        needs = (len(existing) != len(trial_texts)
                 or any(trial_needs_work(existing[i]) for i in range(len(trial_texts))))
        if not needs:
            n_done += 1
            continue

        tasks.append({
            'example_id':       ex_id,
            'source':           source,
            'source_vlm':       model_id,
            'source_vlm_safe':  safe,
            'example':          srow.get('example'),
            'visual_steps':     vsteps,
            'trial_texts':      trial_texts,
            'existing_outputs': existing,
        })
    return tasks, n_no_ann, n_src_err, n_done


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('num_workers', type=int)
    parser.add_argument('--no-moonshot', action='store_true',
                        help='Skip moonshotai.kimi-k2.5 (it is slow)')
    parser.add_argument('--source', choices=['HumanGen', 'AIGen'],
                        help='Restrict to one source (default: both)')
    parser.add_argument('--mock', action='store_true',
                        help='Do not call Opus; emit random yes/no (for debugging)')
    args = parser.parse_args()

    num_workers = args.num_workers
    mock        = args.mock
    sources     = [args.source] if args.source else ['HumanGen', 'AIGen']
    skip_models = set(SKIP_MODELS)
    if args.no_moonshot:
        skip_models.add('moonshotai.kimi-k2.5')

    with open(ANNOTATIONS_PATH) as f:
        annotations = json.load(f).get('items', {})
    print(f'Loaded {len(annotations)} annotation(s) from {ANNOTATIONS_PATH}')

    for vlm_name in MODELS:
        model_id = vlm_name[0]
        if model_id in skip_models:
            continue
        safe = model_id.split('/')[-1].replace(':', '_')

        for source in sources:
            list_obs_dir = os.path.join(RESULTS_BASE, source, 'L3-list-obs', 'full_results')
            out_dir      = os.path.join(RESULTS_BASE, source, 'L3-list-obs-eval', 'full_results')
            in_file      = os.path.join(list_obs_dir, f'{safe}.jsonl')
            out_file     = os.path.join(out_dir, f'{safe}.jsonl')

            if not os.path.isfile(in_file):
                print(f'\n[{source}/{model_id}] no list-obs file — skipping')
                continue
            os.makedirs(out_dir, exist_ok=True)

            source_rows = {}
            with open(in_file) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        r = json.loads(line)
                        source_rows[r['example_id']] = r

            cached = {}
            if os.path.isfile(out_file):
                with open(out_file) as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            r = json.loads(line)
                            cached[r['example_id']] = r

            tasks, n_no_ann, n_src_err, n_done = build_tasks(
                source, model_id, safe, source_rows, cached, annotations)

            print(f'\n[{source}/{model_id}] {len(source_rows)} source rows | '
                  f'{n_done} already done | {len(tasks)} to (re)judge | '
                  f'{n_no_ann} no-annotation | {n_src_err} source-error')

            if not tasks:
                continue

            batch_size = SAVE_FREQ_PER_WORKER * num_workers
            with multiprocessing.Pool(processes=num_workers,
                                      initializer=_worker_init,
                                      initargs=(mock,)) as pool:
                for bs in range(0, len(tasks), batch_size):
                    batch   = tasks[bs:bs + batch_size]
                    results = pool.map(_worker_fn, batch)
                    with open(out_file, 'a') as f:
                        for r in results:
                            f.write(json.dumps(r, default=str) + '\n')
                    print(f'  batch done: {min(bs + batch_size, len(tasks))}/{len(tasks)}')

            # Post-run summary for this source-VLM
            final = {}
            with open(out_file) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        r = json.loads(line)
                        final[r['example_id']] = r
            n_err_rows = sum(1 for r in final.values()
                             if any(o == 'ERROR' for o in r.get('outputs', [])))
            print(f'  {out_file} ({len(final)} rows, {n_err_rows} with an ERROR trial)')

    print('\nDone.')


if __name__ == '__main__':
    main()
