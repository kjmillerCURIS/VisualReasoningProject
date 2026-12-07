#!/usr/bin/env python3
"""
apply_l12_corrections.py

Reads L12ReviewWebUI_<question_source>/answers.json and applies corrections to:
  1. Source L1/L2 question JSON files
  2. VLM inference JSONL result files in UniversalVLMInferenceResults/

For each file that needs modification, the script prints a summary of changes
and asks for permission before making any edits.

Usage:
    python3 apply_l12_corrections.py AIGen
    python3 apply_l12_corrections.py HumanGen --no-moonshot
"""

import argparse
import json
import os
import pdb
import re
import sys

from data_utils import SCRIPT_DIR, FULLAI_BASE, KEPT_PIXMOCAP_PATHS, HUMAN_GEN_DIRS, \
                       load_AIGen_data, load_HumanGen_data

MOONSHOT_MODEL_ID = "moonshotai.kimi-k2.5"

MODELS = [
    ("moonshotai.kimi-k2.5",                         "openai_style", "us-east-2"),
    ("qwen.qwen3-vl-235b-a22b",                      "openai_style", "us-east-2"),
    ("nvidia.nemotron-nano-12b-v2",                  "openai_style", "us-east-2"),
    ("google.gemma-3-4b-it",                         "openai_style", "us-east-2"),
    ("google.gemma-3-12b-it",                        "openai_style", "us-east-2"),
    ("google.gemma-3-27b-it",                        "openai_style", "us-east-2"),
    ("writer.palmyra-vision-7b",                     "openai_style", "us-east-2"),
    ("us.mistral.pixtral-large-2502-v1:0",           "openai_style", "us-east-2"),
    ("us.meta.llama3-2-11b-instruct-v1:0",           "converse",     "us-east-2"),
    ("us.meta.llama4-scout-17b-instruct-v1:0",       "converse",     "us-east-2"),
    ("us.meta.llama4-maverick-17b-instruct-v1:0",    "converse",     "us-east-2"),
    ("us.amazon.nova-pro-v1:0",                      "nova",         "us-east-2"),
    ("arn:aws:bedrock:us-east-2:109370254440:inference-profile/us.amazon.nova-2-pro-preview-20251202-v1:0",
                                                     "nova",         "us-east-2"),
    ("us.anthropic.claude-haiku-4-5-20251001-v1:0",  "claude",       "us-east-2"),
    ("us.anthropic.claude-sonnet-4-5-20250929-v1:0", "claude",       "us-east-2"),
    ("us.anthropic.claude-opus-4-1-20250805-v1:0",   "claude",       "us-east-2"),
    ("gemini-2.5-pro",                               "gemini",       "gemini"),
]

SKIP_MODELS = {
    "nvidia.nemotron-nano-12b-v2",
    "writer.palmyra-vision-7b",
    "us.mistral.pixtral-large-2502-v1:0",
    "us.amazon.nova-pro-v1:0",
    "arn:aws:bedrock:us-east-2:109370254440:inference-profile/us.amazon.nova-2-pro-preview-20251202-v1:0",
}


# ── Helpers ────────────────────────────────────────────────────────────────────

def model_to_filename(model_id):
    return model_id.split('/')[-1].replace(':', '_') + '.jsonl'


def parse_l12_id(l12_id):
    """
    Returns (question_source, level, image_id, qnum, array_idx).
    AIGen format:    AIGen-L{level}-{image_id}-0-{idx}
    HumanGen format: HumanGen-L{level}-{image_id}-{qnum}-{idx}
    """
    m = re.match(r'^(AIGen|HumanGen)-L(\d+)-(\d+)-(\d+)-(\d+)$', l12_id)
    if not m:
        raise ValueError(f'Cannot parse l12_id: {l12_id}')
    return m.group(1), int(m.group(2)), m.group(3), m.group(4), int(m.group(5))


def subdir_for_flags(not_critical, low_quality):
    """LOW_QUALITY takes priority if both flags are set."""
    if low_quality:
        return 'LOW_QUALITY'
    if not_critical:
        return 'NOT_CRITICAL'
    return None


def ask_permission(lines):
    """Print lines, ask y/n. Returns True if user approves."""
    print('\n'.join(lines))
    while True:
        resp = input('Apply these changes? [y/N] ').strip().lower()
        if resp in ('y', 'yes'):
            return True
        if resp in ('n', 'no', ''):
            return False
        print('Please enter y or n.')


def build_aigen_source_map():
    """image_id -> path to level1_2_questions.json"""
    mapping = {}
    for kept_path in KEPT_PIXMOCAP_PATHS:
        data_dir   = os.path.dirname(kept_path)
        source_tag = os.path.basename(os.path.dirname(os.path.dirname(data_dir)))
        with open(kept_path) as f:
            entries = json.load(f)
        for entry in entries:
            image_id     = os.path.splitext(os.path.basename(entry))[0]
            examples_dir = os.path.join(FULLAI_BASE, 'examples_5_12', f'{source_tag}__{image_id}')
            l12_path     = os.path.join(examples_dir, 'level1_2_questions.json')
            if os.path.isfile(l12_path):
                mapping[image_id] = l12_path
    return mapping


def build_humangen_source_map():
    """(image_id, qnum) -> path to <image_id>-<qnum>-output-L1L2.json"""
    mapping  = {}
    l3_pat   = re.compile(r'^(\d+)-(\d+)-output-L1L2\.json$')
    for hgen_dir in HUMAN_GEN_DIRS:
        for fname in sorted(os.listdir(hgen_dir)):
            m = l3_pat.match(fname)
            if m:
                mapping[(m.group(1), m.group(2))] = os.path.join(hgen_dir, fname)
    return mapping


# ── Phase 1: source file corrections ──────────────────────────────────────────

def apply_source_corrections(answers, l12_to_question, question_source):
    print('\n' + '=' * 64)
    print('PHASE 1: Source L1/L2 file corrections')
    print('=' * 64)

    if question_source == 'AIGen':
        src_map    = build_aigen_source_map()
        def get_src_path(image_id, qnum): return src_map.get(image_id)
    else:
        src_map    = build_humangen_source_map()
        def get_src_path(image_id, qnum): return src_map.get((image_id, qnum))

    # Group changes by source file path.
    # Each value: {'flips': [(level_key, idx, old, new, l12_id)],
    #              'marks': [(level_key, idx, subdir, l12_id)]}
    file_changes = {}

    for l12_id, state in answers.items():
        src_q = l12_to_question.get(l12_id)
        if src_q is None:
            continue  # not in source (already _status-marked or missing)
        orig           = src_q['correct_answer']
        new            = state.get('answer')
        is_flipped     = new is not None and new != orig
        subdir         = subdir_for_flags(state.get('not_critical', False),
                                          state.get('low_quality',  False))
        current_status = src_q.get('_status')
        wants_clear    = current_status is not None and subdir is None
        if not is_flipped and subdir is None and not wants_clear:
            continue

        try:
            _, level, image_id, qnum, idx = parse_l12_id(l12_id)
        except ValueError as e:
            print(f'  Warning: {e}', file=sys.stderr)
            continue

        src_path = get_src_path(image_id, qnum)
        if src_path is None:
            print(f'  Warning: source file not found for {l12_id}', file=sys.stderr)
            continue

        fc = file_changes.setdefault(src_path, {'flips': [], 'marks': [], 'clears': []})
        level_key = f'level{level}'
        if is_flipped:
            fc['flips'].append((level_key, idx, orig, new, l12_id))
        if subdir:
            fc['marks'].append((level_key, idx, subdir, l12_id))
        if wants_clear:
            fc['clears'].append((level_key, idx, current_status, l12_id))

    if not file_changes:
        print('No source file changes needed.')
        return

    print(f'Found changes across {len(file_changes)} source file(s).\n')

    for src_path, chg in sorted(file_changes.items()):
        lines = [f'Source file: {os.path.relpath(src_path, SCRIPT_DIR)}']
        for level_key, idx, old, new, l12_id in sorted(chg['flips']):
            qtext = l12_to_question.get(l12_id, {}).get('question', '')
            short = qtext[:72] + ('…' if len(qtext) > 72 else '')
            lines.append(f'  FLIP  {l12_id}  {old} → {new}  |  {short}')
        for level_key, idx, subdir, l12_id in sorted(chg['marks']):
            qtext = l12_to_question.get(l12_id, {}).get('question', '')
            short = qtext[:72] + ('…' if len(qtext) > 72 else '')
            lines.append(f'  MARK  {l12_id}  _status={subdir}  |  {short}')
        for level_key, idx, old_status, l12_id in sorted(chg['clears']):
            qtext = l12_to_question.get(l12_id, {}).get('question', '')
            short = qtext[:72] + ('…' if len(qtext) > 72 else '')
            lines.append(f'  CLEAR {l12_id}  _status={old_status} → (none)  |  {short}')

        if not ask_permission(lines):
            print('  Skipped.\n')
            continue

        with open(src_path) as f:
            data = json.load(f)

        # Apply flips (before any pops, so indices are still valid)
        for level_key, idx, old, new, l12_id in chg['flips']:
            arr = data.get(level_key, [])
            if idx < len(arr):
                arr[idx]['correct_answer'] = new
            else:
                print(f'  Warning: {level_key}[{idx}] out of range in {src_path}')

        # Mark entries in-place with _status (preserves array indices / l12_ids).
        for level_key, idx, subdir, l12_id in chg['marks']:
            arr = data.get(level_key, [])
            if idx < len(arr):
                arr[idx]['_status'] = subdir
                print(f'  Marked {l12_id} as {subdir}')
            else:
                print(f'  Warning: {level_key}[{idx}] out of range in {src_path}')

        # Clear _status from entries that have been un-flagged.
        for level_key, idx, old_status, l12_id in chg['clears']:
            arr = data.get(level_key, [])
            if idx < len(arr):
                arr[idx].pop('_status', None)
                print(f'  Cleared {l12_id} _status (was {old_status})')
            else:
                print(f'  Warning: {level_key}[{idx}] out of range in {src_path}')

        with open(src_path, 'w') as f:
            json.dump(data, f, indent=2)
        print(f'  Saved {os.path.relpath(src_path, SCRIPT_DIR)}\n')


# ── Prediction consistency check ──────────────────────────────────────────────

def check_predictions(entries, jsonl_path):
    """
    For every non-ERROR entry, verify that credit and agg_credit are consistent
    with pred vs correct_answer.  pred format is '[AB]([AB])'; the parenthesised
    letter is the actual prediction.
    Drops into pdb (with the record as local variable 'entry') on first failure
    per entry so you can inspect it interactively.
    """
    pred_pat     = re.compile(r'^[AB]\(([AB])\)$')
    total_failures = 0

    for entry in entries:
        if 'ERROR' in entry:
            continue
        eid     = entry['example_id']
        correct = entry['example']['correct_answer']
        outputs = entry['outputs']
        trial_credits  = []
        entry_failures = []

        for i, o in enumerate(outputs):
            pred = o['output']['pred']
            m    = pred_pat.match(pred)
            if not m:
                entry_failures.append(
                    f'  {eid} trial {i}: pred {pred!r} does not match [AB]([AB])'
                )
                continue
            actual_letter   = m.group(1)
            expected_credit = 1 if actual_letter == correct else 0
            got_credit      = o['credit']
            if got_credit != expected_credit:
                entry_failures.append(
                    f'  {eid} trial {i}: pred={pred!r} correct_answer={correct}'
                    f' → expected credit={expected_credit}, got {got_credit}'
                )
            trial_credits.append(expected_credit)

        if trial_credits:
            expected_agg = sum(trial_credits) / len(trial_credits)
            got_agg      = entry['agg_credit']
            if abs(got_agg - expected_agg) > 1e-6:
                entry_failures.append(
                    f'  {eid}: expected agg_credit={expected_agg:.6f}, got {got_agg}'
                )

        if entry_failures:
            total_failures += len(entry_failures)
            print(f'\n!! PREDICTION CHECK FAILURE(S) for {eid}:')
            for msg in entry_failures:
                print(msg)
            print(f'Record is in local variable: entry')
            print(json.dumps(entry, indent=2))
            pdb.set_trace()

    if total_failures:
        rel = os.path.relpath(jsonl_path, SCRIPT_DIR)
        print(f'\n!! {total_failures} prediction check failure(s) total in {rel}\n')

    return total_failures == 0


# ── Phase 2: JSONL output corrections ─────────────────────────────────────────

def apply_jsonl_corrections(answers, l12_to_question, question_source, skip_models):
    print('\n' + '=' * 64)
    print('PHASE 2: VLM inference JSONL corrections')
    print('=' * 64)

    results_dir = os.path.join(
        SCRIPT_DIR, 'UniversalVLMInferenceResults', question_source, 'L12', 'full_results'
    )
    if not os.path.isdir(results_dir):
        print(f'Results directory not found: {results_dir}')
        return

    # Build lookup: l12_id -> {'new_answer': str|None, 'subdir': str|None}
    l12_changes = {}
    for l12_id, state in answers.items():
        new    = state.get('answer')
        subdir = subdir_for_flags(state.get('not_critical', False),
                                  state.get('low_quality',  False))
        src_q        = l12_to_question.get(l12_id)
        is_flipped   = src_q is not None and new is not None and new != src_q['correct_answer']
        clear_status = src_q is not None and src_q.get('_status') is not None and subdir is None
        if is_flipped or subdir or clear_status:
            l12_changes[l12_id] = {
                'new_answer':   new if is_flipped else None,
                'subdir':       subdir,
                'clear_status': clear_status,
            }

    if not l12_changes:
        print('No JSONL changes needed.')
        return

    for vlm_name in MODELS:
        model_id = vlm_name[0]
        if model_id in skip_models:
            continue

        filename  = model_to_filename(model_id)
        jsonl_path = os.path.join(results_dir, filename)
        if not os.path.isfile(jsonl_path):
            continue

        entries = []
        with open(jsonl_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    entries.append(json.loads(line))

        relevant = [(i, e) for i, e in enumerate(entries) if e['example_id'] in l12_changes]

        applied = False
        if relevant:
            lines = [f'JSONL file: {os.path.relpath(jsonl_path, SCRIPT_DIR)}']
            for _, entry in relevant:
                eid  = entry['example_id']
                chg  = l12_changes[eid]
                parts = []
                if chg['new_answer']:
                    agg = entry.get('agg_credit')
                    if isinstance(agg, float):
                        parts.append(f'flip credits (agg_credit {agg:.2f} → {1.0 - agg:.2f})')
                    else:
                        parts.append('flip credits (ERROR entry — no credit to flip)')
                if chg['subdir']:
                    parts.append(f'_status={chg["subdir"]}')
                if chg['clear_status'] and '_status' in entry:
                    parts.append(f'clear _status (was {entry["_status"]})')
                lines.append(f'  {eid}: ' + ', '.join(parts))

            if ask_permission(lines):
                for entry in entries:
                    chg = l12_changes.get(entry['example_id'])
                    if chg is None:
                        continue
                    if chg['new_answer'] and 'outputs' in entry and 'ERROR' not in entry:
                        for o in entry['outputs']:
                            if isinstance(o.get('credit'), (int, float)):
                                o['credit'] = 1 - int(o['credit'])
                        if isinstance(entry.get('agg_credit'), float):
                            entry['agg_credit'] = round(1.0 - entry['agg_credit'], 10)
                        entry['example']['correct_answer'] = chg['new_answer']
                    if chg['subdir']:
                        entry['_status'] = chg['subdir']
                    elif chg['clear_status'] and '_status' in entry:
                        del entry['_status']
                applied = True
            else:
                print('  Skipped.\n')

        check_predictions(entries, jsonl_path)

        if applied:
            with open(jsonl_path, 'w') as f:
                for entry in entries:
                    f.write(json.dumps(entry) + '\n')
            print(f'  Updated {os.path.relpath(jsonl_path, SCRIPT_DIR)}')
            print()


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='Apply L1/L2 review corrections to source files and VLM results.')
    parser.add_argument('question_source', choices=['AIGen', 'HumanGen'])
    parser.add_argument('--no-moonshot', action='store_true',
                        help=f'Skip {MOONSHOT_MODEL_ID} when updating JSONL files')
    parser.add_argument('--review-dir', default=None, metavar='PATH',
                        help='Review folder to read answers.json from (default: '
                             'L12ReviewWebUI_<question_source>). Use this for a filtered review '
                             'folder produced by make_l12_review_webuis.py --only-folder.')
    args = parser.parse_args()

    question_source = args.question_source
    skip_models     = set(SKIP_MODELS)
    if args.no_moonshot:
        skip_models.add(MOONSHOT_MODEL_ID)

    webui_folder = (args.review_dir if args.review_dir
                    else os.path.join(SCRIPT_DIR, f'L12ReviewWebUI_{question_source}'))
    answers_path = os.path.join(webui_folder, 'answers.json')

    if not os.path.isfile(answers_path):
        print(f'Error: no answers.json in {webui_folder}')
        sys.exit(1)

    with open(answers_path) as f:
        saved = json.load(f)
    answers = saved.get('answers', {})

    summary = saved.get('summary', {})
    print(f'Dataset: {question_source}')
    print(f'  Total answered:      {summary.get("total_answered", len(answers))}')
    print(f'  Answers changed:     {summary.get("answers_changed", "?")}')
    print(f'  Marked not_critical: {summary.get("marked_not_critical", "?")}')
    print(f'  Marked low_quality:  {summary.get("marked_low_quality", "?")}')

    print(f'\nLoading {question_source} source data...')
    loader = load_AIGen_data if question_source == 'AIGen' else load_HumanGen_data
    _, _, _, l12_to_question, _ = loader(ignore_status=True)
    print(f'  {len(l12_to_question)} L1/L2 questions loaded from source files')

    apply_source_corrections(answers, l12_to_question, question_source)
    apply_jsonl_corrections(answers, l12_to_question, question_source, skip_models)

    print('\nDone.')


if __name__ == '__main__':
    main()
