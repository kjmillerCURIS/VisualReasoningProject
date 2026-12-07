#!/usr/bin/env python3
"""
rephrase_humangen_with_ai.py

Has Gemini 2.5 Pro restate every HumanGen L3 question in its own words, writing the
rephrasings to HumanGenRephrasedWithAI/ as a parallel question set that the inference
pipeline can run exactly like HumanGen.

    WHY
    The HumanGen questions are written by people, and their phrasing is idiosyncratic --
    long stems, embedded spatial clauses, polarity words like "less dangerous". Any
    VLM-vs-human gap on them could be a gap in reasoning or a gap in reading that
    particular prose. Rephrasing the question with a model, and nothing else, holds the
    image and the inference fixed and varies only the wording.

    WHAT THE REPHRASER SEES
    The question, the two options, and which option is correct. NOTHING ELSE: no image,
    no PixMo-Cap caption, no author's `reasoning` field, no L1/L2 decomposition, no
    sibling questions on the same image. That is deliberate -- a rephraser that could see
    the image could repair an under-specified question, or leak a visual detail into the
    stem, and the rephrasing would no longer be a pure wording change. It is told which
    answer is correct only so it can keep that answer correct.

    VALIDATION
    A malformed rephrasing is worse than none, because make_prompt renders every key of
    `options` as an answer choice and the whole pipeline is two-option everywhere. Each
    response must parse as JSON and carry a non-empty `question`, an `options` dict whose
    keys are exactly A and B with non-empty distinct text, and a `correct_answer` equal to
    the original. It must ALSO be an actual restatement: a question reusing
    MAX_QUESTION_SIMILARITY or more of the original's words is rejected like a malformed
    one, since the prompt explicitly forbids handing the wording back unchanged and a
    near-copy makes the item useless for the experiment. A response failing any of those
    is retried, up to MAX_ATTEMPTS times, after which the question is left unwritten and
    named in the closing summary.

    WARNED ABOUT BUT NOT RETRIED
    A possible A/B SWAP, caught by a token-overlap heuristic: if new-A looks more like
    old-B than like old-A (and vice versa), the letters may have been exchanged, which
    would invert correctness invisibly. The heuristic misfires on heavy rewrites, so it
    flags rather than rejects -- the flagged ids are printed at the end and recorded as
    `possible_option_swap` in the meta file, to be eyeballed.

    OUTPUT
    HumanGenRephrasedWithAI/<image_id>-<qnum>-output.json   question, options,
                                                            correct_answer -- nothing
                                                            else, so results JSONL stays
                                                            small
    HumanGenRephrasedWithAI/meta/<image_id>-<qnum>-meta.json  provenance: the original
                                                            wording, the model, the
                                                            attempt count, every raw
                                                            response, the warnings

    Already-written questions are skipped, so the script is resumable and re-running it
    costs nothing; --overwrite forces a fresh rephrasing.

    USAGE
    python3 rephrase_humangen_with_ai.py                  # all 61, skipping what exists
    python3 rephrase_humangen_with_ai.py --limit 3         # try three first
    python3 rephrase_humangen_with_ai.py --dry-run         # print a prompt, call nothing
    python3 rephrase_humangen_with_ai.py --overwrite
"""

import os
import sys

from openai_utils import GOOGLE_API_KEY          # noqa: F401  (sets up the key below)

import argparse
import datetime
import difflib
import json
import re
import time

import google.generativeai as genai

from data_utils import SCRIPT_DIR, load_HumanGen_data

REPHRASED_DIR = os.path.join(SCRIPT_DIR, 'HumanGenRephrasedWithAI')
META_DIR      = os.path.join(REPHRASED_DIR, 'meta')
MODEL_ID      = 'gemini-2.5-pro'
MAX_ATTEMPTS  = 5
TEMPERATURE   = 0.0
# 2.5 Pro spends thinking tokens out of this same budget, and at 2048 several questions
# came back with finish_reason=MAX_TOKENS and no text at all -- a truncation that the
# retry loop papered over. 8192 leaves room for the thinking plus a three-field object.
MAX_TOKENS    = 8192
# A restatement that reuses this fraction or more of the original question's words has
# not honoured REWRITE_REQUIREMENT, so it is rejected and retried like a malformed one.
# 0.90 is permissive on purpose: even a seven-word question clears it by changing one word.
MAX_QUESTION_SIMILARITY = 0.90
RETRY_SLEEP   = 2.0          # seconds between attempts, so a transient 429 can clear

# The instruction is quoted verbatim from the experiment design; do not reword it
# casually, since every rephrasing in the dataset was produced under this exact text.
INSTRUCTION = (
    'Please rephrase the question, and answer options, in your own words, without '
    'changing the meaning. The indicated correct answer must remain correct, and the '
    'other answer must remain incorrect. Do not add or subtract any information.'
)

# Kept separate from INSTRUCTION so that the quoted experiment instruction above stays
# verbatim and auditable, and this added demand is visible as an addition.
REWRITE_REQUIREMENT = (
    'You must not leave the question exactly or almost exactly the same. Genuinely '
    'restate it: use different words and, where it reads naturally, a different sentence '
    'structure. Copying the original wording back with only a word or two altered is not '
    'an acceptable answer. The same applies to each answer option. None of this licenses '
    'a change of meaning -- the restatement must still say precisely what the original '
    'said, no more and no less.'
)

FORMAT_SPEC = """Return ONLY a JSON object and nothing else -- no code fences, no commentary, no explanation before or after. The object must have exactly these three fields:

{"question": "<your rephrasing of the question>", "options": {"A": "<your rephrasing of the option labelled A>", "B": "<your rephrasing of the option labelled B>"}, "correct_answer": "<the correct_answer letter you were given, copied unchanged>"}

Requirements:
- Exactly two options, labelled "A" and "B".
- Keep each letter attached to the same answer it is attached to in the input. Rephrase the text of option A in place, under the key "A"; likewise for B. Do NOT swap them.
- Copy "correct_answer" through unchanged.
- Every field is a plain string. Do not nest anything further."""


def build_prompt(question):
    """The full text sent to the rephraser, for one question.

    `question` carries only the three fields the rephraser is allowed to see; the caller
    builds it with payload_of, which is the single place that decides that.
    """
    return (f'{INSTRUCTION}\n\n'
            f'{REWRITE_REQUIREMENT}\n\n'
            f'Here is the question:\n\n'
            f'{json.dumps(question, indent=2, ensure_ascii=False)}\n\n'
            f'{FORMAT_SPEC}\n')


def payload_of(l3_question):
    """Exactly what the rephraser is shown: the question, the options, the answer key.

    Everything else in the source file -- notably the author's `reasoning` -- is withheld
    here, which is the point of the experiment, so this function is the one to read if
    you want to know what the model saw.
    """
    return {'question':       l3_question['question'],
            'options':        dict(l3_question['options']),
            'correct_answer': l3_question['correct_answer']}


# ── Parsing and validation ──────────────────────────────────────────────────────

FENCE_RE = re.compile(r'^\s*```(?:json)?\s*(.*?)\s*```\s*$', re.S)


def strip_fences(raw):
    """The JSON inside a ```json ... ``` block, or `raw` unchanged if there is none."""
    m = FENCE_RE.match(raw)
    return m.group(1) if m else raw.strip()


def extract_json(text):
    """The outermost balanced {...} in `text`, or None.

    Used only after a direct parse has already failed, to salvage a well-formed object
    that arrived wrapped in a sentence ("Sure, here you go: {...}"). Quoted braces and
    escapes are tracked so a brace inside a string cannot end the object early. The
    salvaged text still goes through the full validation below, so this loosens what
    counts as a parseable RESPONSE, never what counts as an acceptable QUESTION.
    """
    start = text.find('{')
    if start < 0:
        return None
    depth, in_str, esc = 0, False, False
    for i, ch in enumerate(text[start:], start):
        if in_str:
            if esc:
                esc = False
            elif ch == '\\':
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == '{':
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


def validate(raw, original):
    """(question_dict, extra_keys) on success, or (None, reason) on failure.

    Enforces the shape the pipeline needs: a non-empty question, options keyed exactly
    A and B with non-empty distinct text, and the original correct_answer untouched.
    Unknown top-level keys are dropped rather than rejected -- a stray "reasoning" field
    is harmless and not worth burning a retry on -- but they are reported so the meta
    file records that the model volunteered something.
    """
    text = strip_fences(raw)
    if not text:
        return None, 'empty response'
    try:
        got = json.loads(text)
    except json.JSONDecodeError as e:
        salvaged = extract_json(text)
        if salvaged is None:
            return None, f'not valid JSON ({e.msg} at char {e.pos})'
        try:
            got = json.loads(salvaged)
        except json.JSONDecodeError as e2:
            return None, f'not valid JSON ({e2.msg} at char {e2.pos})'
    if not isinstance(got, dict):
        return None, f'top level is {type(got).__name__}, not an object'

    for field in ('question', 'options', 'correct_answer'):
        if field not in got:
            return None, f'missing field "{field}"'

    q = got['question']
    if not isinstance(q, str) or not q.strip():
        return None, 'question is empty or not a string'

    options = got['options']
    if not isinstance(options, dict):
        return None, f'options is {type(options).__name__}, not an object'
    if set(options) != {'A', 'B'}:
        return None, f'options keys are {sorted(options)}, expected exactly A and B'
    for k in ('A', 'B'):
        if not isinstance(options[k], str) or not options[k].strip():
            return None, f'option {k} is empty or not a string'
    if options['A'].strip() == options['B'].strip():
        return None, 'the two options are identical'

    if got['correct_answer'] != original['correct_answer']:
        return None, (f'correct_answer changed from {original["correct_answer"]!r} '
                      f'to {got["correct_answer"]!r}')

    extra = sorted(set(got) - {'question', 'options', 'correct_answer'})
    return ({'question':       q.strip(),
             'options':        {'A': options['A'].strip(), 'B': options['B'].strip()},
             'correct_answer': original['correct_answer']}, extra)


def norm(text):
    """Lowercased alphanumeric words, for comparing two wordings."""
    return set(re.findall(r'[a-z0-9]+', text.lower()))


def jaccard(a, b):
    A, B = norm(a), norm(b)
    return len(A & B) / len(A | B) if (A or B) else 1.0


def looks_swapped(new, original):
    """True if A and B may have been exchanged.

    Compares the straight pairing (new A with old A, new B with old B) against the
    crossed one by token overlap. A rephrasing keeps some content words, so the straight
    pairing normally wins; when the crossed pairing wins outright the letters have
    probably been exchanged, which would make the preserved correct_answer point at the
    wrong text. Heuristic only -- a thorough rewrite that shares no vocabulary can trip
    it, which is why the caller warns instead of retrying.
    """
    straight = (jaccard(new['options']['A'], original['options']['A']) +
                jaccard(new['options']['B'], original['options']['B']))
    crossed  = (jaccard(new['options']['A'], original['options']['B']) +
                jaccard(new['options']['B'], original['options']['A']))
    return crossed > straight


def question_similarity(new, original):
    """Word-level similarity of the two question stems, 1.0 meaning no change at all.

    Compared case-insensitively on word tokens, so punctuation and capitalisation alone
    cannot pass for a rewrite.
    """
    key    = lambda t: t.lower() if t.strip() else t
    tok    = lambda s: [key(t) for t in re.findall(r'\s+|\w+|[^\w\s]', s or '')]
    return difflib.SequenceMatcher(a=tok(original['question']),
                                   b=tok(new['question'])).ratio()


# ── The model ───────────────────────────────────────────────────────────────────

def make_client(model_id):
    genai.configure(api_key=GOOGLE_API_KEY)
    return genai.GenerativeModel(model_id)


def ask(client, prompt):
    """The model's raw text, or None with the error string on failure."""
    try:
        response = client.generate_content(
            prompt,
            generation_config={'temperature': TEMPERATURE,
                               'max_output_tokens': MAX_TOKENS},
        )
        return (response.text or '').strip(), None
    except Exception as e:                      # network, quota, safety block, empty text
        return None, f'{type(e).__name__}: {e}'


def rephrase_one(client, l3_id, l3_question, max_attempts=MAX_ATTEMPTS, verbose=True):
    """(question_dict, meta) with question_dict None if every attempt failed."""
    original = payload_of(l3_question)
    prompt   = build_prompt(original)
    attempts = []

    for n in range(1, max_attempts + 1):
        raw, err = ask(client, prompt)
        if err is not None:
            attempts.append({'attempt': n, 'raw': None, 'error': err})
            if verbose:
                print(f'    attempt {n}/{max_attempts} failed: {err}')
            time.sleep(RETRY_SLEEP)
            continue

        new, info = validate(raw, original)
        if new is None:
            attempts.append({'attempt': n, 'raw': raw, 'error': info})
            if verbose:
                print(f'    attempt {n}/{max_attempts} rejected: {info}')
            time.sleep(RETRY_SLEEP)
            continue

        # the prompt demands a real restatement, so a near-copy is a failed attempt
        sim = question_similarity(new, original)
        if sim >= MAX_QUESTION_SIMILARITY:
            reason = (f'question is {100 * sim:.0f}% unchanged, at or above the '
                      f'{100 * MAX_QUESTION_SIMILARITY:.0f}% limit -- not a restatement')
            attempts.append({'attempt': n, 'raw': raw, 'error': reason})
            if verbose:
                print(f'    attempt {n}/{max_attempts} rejected: {reason}')
            time.sleep(RETRY_SLEEP)
            continue

        attempts.append({'attempt': n, 'raw': raw, 'error': None, 'extra_keys': info})
        warnings = []
        if looks_swapped(new, original):
            warnings.append('possible_option_swap')
        if info:
            warnings.append('extra_keys_dropped:' + ','.join(info))

        meta = {
            'l3_id':            l3_id,
            'rephrased_by':     MODEL_ID,
            'rephrased_at':     datetime.datetime.now().isoformat(timespec='seconds'),
            'temperature':      TEMPERATURE,
            'attempts_used':    n,
            'question_similarity': round(sim, 4),
            'warnings':         warnings,
            'instruction':      INSTRUCTION,
            'original':         original,
            'original_reasoning_withheld': l3_question.get('reasoning'),
            'rephrased':        new,
            'raw_responses':    attempts,
        }
        return new, meta

    return None, {
        'l3_id':         l3_id,
        'rephrased_by':  MODEL_ID,
        'rephrased_at':  datetime.datetime.now().isoformat(timespec='seconds'),
        'attempts_used': max_attempts,
        'failed':        True,
        'original':      original,
        'raw_responses': attempts,
    }


# ── Files ───────────────────────────────────────────────────────────────────────

def paths_for(l3_id):
    """(question_path, meta_path) for a HumanGen l3_id.

    The question file is named exactly as HumanGen names its own, so the loader for the
    rephrased set can reuse the same filename pattern.
    """
    _, _, image_id, qnum = l3_id.split('-')
    return (os.path.join(REPHRASED_DIR, f'{image_id}-{qnum}-output.json'),
            os.path.join(META_DIR,      f'{image_id}-{qnum}-meta.json'))


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
        f.write('\n')


# ── Main ────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--limit', type=int, default=None,
                    help='rephrase at most this many questions (for a trial run)')
    ap.add_argument('--overwrite', action='store_true',
                    help='re-rephrase questions that already have an output file')
    ap.add_argument('--dry-run', action='store_true',
                    help='print the prompt for the first question and exit without '
                         'calling the model')
    ap.add_argument('--model', default=MODEL_ID, help=f'rephraser (default {MODEL_ID})')
    ap.add_argument('--max-attempts', type=int, default=MAX_ATTEMPTS)
    args = ap.parse_args()

    _, _, l3_to_question, _, _ = load_HumanGen_data()
    l3_ids = sorted(l3_to_question)
    print(f'HumanGen: {len(l3_ids)} L3 questions')

    if args.dry_run:
        l3_id = l3_ids[0]
        print(f'\n--- prompt for {l3_id} ' + '-' * 40)
        print(build_prompt(payload_of(l3_to_question[l3_id])))
        print('-' * 60)
        print('(--dry-run: nothing was sent and nothing was written)')
        return

    todo, skipped = [], []
    for l3_id in l3_ids:
        out_path, _ = paths_for(l3_id)
        if os.path.isfile(out_path) and not args.overwrite:
            skipped.append(l3_id)
        else:
            todo.append(l3_id)
    if args.limit is not None:
        todo = todo[:args.limit]

    if skipped and not args.overwrite:
        print(f'{len(skipped)} already written, skipping (use --overwrite to redo)')
    print(f'Rephrasing {len(todo)} with {args.model}\n')
    if not todo:
        return

    client = make_client(args.model)
    written, failed, warned = [], [], []

    for i, l3_id in enumerate(todo, 1):
        print(f'[{i}/{len(todo)}] {l3_id}')
        new, meta = rephrase_one(client, l3_id, l3_to_question[l3_id],
                                 max_attempts=args.max_attempts)
        out_path, meta_path = paths_for(l3_id)
        write_json(meta_path, meta)

        if new is None:
            failed.append(l3_id)
            print(f'    GAVE UP after {args.max_attempts} attempts')
            continue

        write_json(out_path, new)
        written.append(l3_id)
        if meta['warnings']:
            warned.append((l3_id, meta['warnings']))
        print(f'    Q: {new["question"]}')
        print(f'    A: {new["options"]["A"]}')
        print(f'    B: {new["options"]["B"]}')
        print(f'    correct {new["correct_answer"]}, {meta["attempts_used"]} attempt(s)'
              + (f'  [{", ".join(meta["warnings"])}]' if meta['warnings'] else ''))

    print(f'\n{"=" * 70}')
    print(f'wrote   {len(written)} -> {REPHRASED_DIR}')
    print(f'skipped {len(skipped)} (already present)')
    print(f'failed  {len(failed)}')
    for l3_id in failed:
        _, meta_path = paths_for(l3_id)
        print(f'    {l3_id}  (every attempt in {meta_path})')
    if warned:
        print(f'\n{len(warned)} written with warnings -- worth an eyeball:')
        for l3_id, ws in warned:
            print(f'    {l3_id}  {", ".join(ws)}')


if __name__ == '__main__':
    main()
