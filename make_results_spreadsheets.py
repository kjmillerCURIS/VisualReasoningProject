#!/usr/bin/env python3
"""
make_results_spreadsheets.py

Turn every results JSONL in the share folder into a readable CSV sitting next to it:

    .../L3/full_results/gemini-2.5-pro.jsonl        -> gemini-2.5-pro.csv
    .../L3-oracle-img/full_results/<m>-oracle-img.jsonl -> <m>-oracle-img.csv

One CSV per model per condition. The two step-attempt-probe directories
(L3-list-obs, L3-list-obs-eval) are skipped -- annotation_sprobe_spreadsheets/
already covers those.

COLUMNS
  L3 and the four oracle conditions
      image_filename, L3_id, question, correct_option, incorrect_option,
      generator_reasoning, agg_credit,
      trial{n}_reasoning, trial{n}_credit  for each trial
  L12
      image_filename, L12_id, L3_id, question, correct_option, incorrect_option,
      agg_credit

The question text, options and generator reasoning come from questions_dump.json, so
the CSV says what was actually asked rather than repeating the stored prompt.

ROW SELECTION (the standard conventions for this data)
  * duplicate example_ids are deduped, keeping the LAST occurrence
  * ERROR rows are dropped
  * ids absent from questions_dump.json are dropped -- these are L1/L2 questions that
    were rejected in quality review after inference ran
  * the three legacy models (moonshotai.kimi-k2.5, claude-opus-4-1, claude-opus-5) are
    skipped entirely, leaving the 15 models of the main sweep
  * rows are sorted by (image_id, example_id), so the CSVs in a directory line up where
    their coverage overlaps. Coverage is still not quite identical -- a few models are
    missing the odd question -- so join on the id column rather than assuming row i
    means the same thing in two files.

Run:
    conda run -n ai2thor3 python3 make_results_spreadsheets.py [base_dir]
"""

import os, sys, json, csv

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
DEFAULT_BASE = os.path.join(SCRIPT_DIR, 'VisualReasoningProjectData',
                            'UniversalVLMInferenceResults')
Q_PATH      = os.path.join(SCRIPT_DIR, 'questions_dump.json')

# Written wherever a value does not exist. Never leave a numeric cell blank: an empty
# cell reads as 0 in several spreadsheet tools, and 0 is a meaningful credit. pandas
# reads 'NaN' as NaN. A NaN in a *_reasoning column means the model returned no text.
MISSING = 'NaN'

SKIP_DIRS = {'L3-list-obs', 'L3-list-obs-eval'}   # covered by the S-probe spreadsheets
L12_DIRS  = {'L12'}

# Legacy models: present in only some directories, not part of the main 15-model sweep,
# and not worth a spreadsheet. Matched against the filename stem with any -oracle*
# suffix already stripped.
SKIP_MODELS = {'moonshotai.kimi-k2.5',
               'us.anthropic.claude-opus-4-1-20250805-v1_0',
               'claude-opus-5'}


def model_of(filename):
    """Filename stem with the condition suffix removed: 'x-oracle-img.jsonl' -> 'x'."""
    stem = os.path.splitext(filename)[0]
    for suffix in ('-oracle-img-cap', '-oracle-img', '-oracle-cap', '-oracle'):
        if stem.endswith(suffix):
            return stem[:-len(suffix)]
    return stem


def load_rows(path):
    """{example_id: row}, last occurrence wins, ERROR rows dropped."""
    rows = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                rows[r['example_id']] = r
    return {k: v for k, v in rows.items() if 'ERROR' not in v}


def blank_to_nan(v):
    """MISSING for anything absent or empty, so no cell is ever silently blank."""
    return MISSING if v is None or v == '' else v


def image_filename(entry):
    """Basename of the image, e.g. '000021762.png'.

    Taken from image_path rather than built from image_id, so it stays correct if an
    extension ever differs; falls back to <image_id>.png if the path is missing.
    """
    path = entry.get('image_path', '')
    return os.path.basename(path) if path else (entry.get('image_id', '') + '.png')


def options_of(entry):
    """(correct text, incorrect text) for a two-option question."""
    correct = entry.get('correct_answer', '')
    other = 'B' if correct == 'A' else 'A'
    opts = entry.get('options', {})
    return opts.get(correct, ''), opts.get(other, '')


def max_trials(rows):
    return max((len(r.get('outputs') or []) for r in rows.values()), default=0)


def l3_header(n_trials):
    cols = ['image_filename', 'L3_id', 'question', 'correct_option', 'incorrect_option',
            'generator_reasoning', 'agg_credit']
    for i in range(1, n_trials + 1):
        cols += [f'trial{i}_reasoning', f'trial{i}_credit']
    return cols


def l3_row(eid, row, entry, n_trials):
    correct, incorrect = options_of(entry)
    out = [image_filename(entry), eid, entry.get('question', ''),
           correct, incorrect, entry.get('reasoning', ''),
           blank_to_nan(row.get('agg_credit'))]
    outputs = row.get('outputs') or []
    for i in range(n_trials):
        if i < len(outputs):              # the trial ran
            o = outputs[i]
            out += [blank_to_nan((o.get('output') or {}).get('reasoning')),
                    blank_to_nan(o.get('credit'))]
        else:                             # fewer trials than this file's maximum
            out += [MISSING, MISSING]
    return out


L12_HEADER = ['image_filename', 'L12_id', 'L3_id', 'question',
              'correct_option', 'incorrect_option', 'agg_credit']


def l12_row(eid, row, entry):
    correct, incorrect = options_of(entry)
    return [image_filename(entry), eid, entry.get('l3_id', ''),
            entry.get('question', ''), correct, incorrect,
            blank_to_nan(row.get('agg_credit'))]


def convert(path, questions, is_l12):
    rows = load_rows(path)
    known = {k: v for k, v in rows.items() if k in questions}
    dropped = len(rows) - len(known)
    order = sorted(known, key=lambda k: (questions[k].get('image_id', ''), k))

    out_path = os.path.splitext(path)[0] + '.csv'
    with open(out_path, 'w', newline='') as f:
        w = csv.writer(f)
        if is_l12:
            w.writerow(L12_HEADER)
            for eid in order:
                w.writerow(l12_row(eid, known[eid], questions[eid]))
        else:
            n = max_trials(known)
            w.writerow(l3_header(n))
            for eid in order:
                w.writerow(l3_row(eid, known[eid], questions[eid], n))
    return len(order), dropped


def main():
    base = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_BASE
    with open(Q_PATH) as f:
        questions = json.load(f)

    total_files = total_rows = total_dropped = 0
    for dataset in sorted(os.listdir(base)):
        ds_dir = os.path.join(base, dataset)
        if not os.path.isdir(ds_dir):
            continue
        for cond in sorted(os.listdir(ds_dir)):
            if cond in SKIP_DIRS:
                continue
            fr = os.path.join(ds_dir, cond, 'full_results')
            if not os.path.isdir(fr):
                continue
            jsonls = sorted(f for f in os.listdir(fr)
                            if f.endswith('.jsonl') and model_of(f) not in SKIP_MODELS)
            if not jsonls:
                continue
            is_l12 = cond in L12_DIRS
            counts, drops = [], 0
            for j in jsonls:
                n, d = convert(os.path.join(fr, j), questions, is_l12)
                counts.append(n); drops += d
                total_files += 1; total_rows += n
            total_dropped += drops
            rng = f'{min(counts)}' if min(counts) == max(counts) else f'{min(counts)}-{max(counts)}'
            note = f', {drops} rows dropped as not in questions_dump' if drops else ''
            print(f'{dataset}/{cond:18s} {len(jsonls):2d} CSVs, {rng} rows each{note}')

    print(f'\nwrote {total_files} CSVs, {total_rows} rows total')
    if total_dropped:
        print(f'dropped {total_dropped} rows whose example_id is absent from '
              f'questions_dump.json (rejected in quality review)')


if __name__ == '__main__':
    main()
