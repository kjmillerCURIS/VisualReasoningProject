#!/usr/bin/env python3
"""
make_rephrased_bundle.py

Packages the AI-rephrased HumanGen question set -- Gemini 2.5 Pro's restatement of every
HumanGen L3 question, and the inference results on it -- into VisualReasoningProjectData,
in the same shape as the rest of that bundle.

WHAT IT WRITES  (everything under VisualReasoningProjectData/)

    HumanGenRephrasedWithAI/
        <a verbatim mirror of the working HumanGenRephrasedWithAI/ directory: every
         <image_id>-<qnum>-output.json, meta/<image_id>-<qnum>-meta.json and
         meaning_changed.txt>
        humangen_rephrased_questions.json   DERIVED: all 61 rephrasings in one file,
                                            with the original wording beside each
        humangen_rephrased_questions.csv    DERIVED: the same, flat
        rephrase_prompt.txt                 DERIVED: the instruction the rephraser got

    UniversalVLMInferenceResults/HumanGenRephrasedWithAI/L3/full_results/
        <model>.jsonl                       copied verbatim from the live results
        <model>.csv                         the bundle's standard L3 columns, plus
                                            original_question

Only .DS_Store is skipped by the mirror, and a file that has gone from the source is
removed from the mirror, so the two stay in step. The per-question meta/ files are
mirrored in full, raw API responses included; the questions JSON carries their
provenance fields without the raw text.

STATUS OF A REPHRASING
    kept             the rephrasing is a faithful restatement; inference ran on it
    meaning_changed  read by hand and judged to have changed what the question asks.
                     Listed in meaning_changed.txt, dropped by the loader, never sent to
                     inference, so no results file contains it. Kept in the bundle so the
                     rate is visible and the rejects can be read.

Idempotent: rerunning overwrites the same files with the same content.

Run:
    /opt/miniconda3/envs/ai2thor3/bin/python3 make_rephrased_bundle.py
"""

import os, re, csv, json, glob, shutil, collections

import data_utils
from data_utils import (HUMANGEN_REPHRASED_DIR, REPHRASED_SUFFIX,
                        HUMANGEN_REPHRASED_EXCLUDE_PATH,
                        load_HumanGenRephrasedWithAI_exclusions)

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
BUNDLE      = os.path.join(SCRIPT_DIR, 'VisualReasoningProjectData')
REPH_DIR    = os.path.join(BUNDLE, 'HumanGenRephrasedWithAI')
RESULTS_SRC = os.path.join(SCRIPT_DIR, 'UniversalVLMInferenceResults',
                           'HumanGenRephrasedWithAI', 'L3', 'full_results')
RESULTS_DST = os.path.join(BUNDLE, 'UniversalVLMInferenceResults',
                           'HumanGenRephrasedWithAI', 'L3', 'full_results')
Q_PATH      = os.path.join(BUNDLE, 'questions_dump.json')

OUT_PATTERN = re.compile(r'^(\d+)-(\d+)-output\.json$')
MISSING     = 'NaN'


def cell(v):
    return MISSING if v is None or v == '' else v


DERIVED = {'humangen_rephrased_questions.json',
           'humangen_rephrased_questions.csv',
           'rephrase_prompt.txt'}


def mirror_source():
    """Copy HumanGenRephrasedWithAI/ into the bundle verbatim, minus .DS_Store.

    Files deleted from the source are deleted from the mirror, so a rerun cannot leave
    a stale rephrasing behind. The derived files this script writes are named in
    DERIVED so the sweep never removes them.
    """
    n_copied = 0
    for root, dirs, files in os.walk(HUMANGEN_REPHRASED_DIR):
        rel = os.path.relpath(root, HUMANGEN_REPHRASED_DIR)
        dst_root = REPH_DIR if rel == '.' else os.path.join(REPH_DIR, rel)
        os.makedirs(dst_root, exist_ok=True)
        for fname in files:
            if fname == '.DS_Store':
                continue
            src, dst = os.path.join(root, fname), os.path.join(dst_root, fname)
            if not (os.path.exists(dst)
                    and os.path.getsize(src) == os.path.getsize(dst)
                    and os.path.getmtime(src) <= os.path.getmtime(dst)):
                shutil.copy2(src, dst)
                os.chmod(dst, 0o644)
            n_copied += 1

    removed = 0
    for root, dirs, files in os.walk(REPH_DIR, topdown=False):
        rel = os.path.relpath(root, REPH_DIR)
        src_root = (HUMANGEN_REPHRASED_DIR if rel == '.'
                    else os.path.join(HUMANGEN_REPHRASED_DIR, rel))
        for fname in files:
            if rel == '.' and fname in DERIVED:
                continue
            if not os.path.exists(os.path.join(src_root, fname)):
                os.remove(os.path.join(root, fname))
                removed += 1
        if rel != '.' and not os.path.isdir(src_root) and not os.listdir(root):
            os.rmdir(root)

    print(f'  mirrored {n_copied} files from HumanGenRephrasedWithAI/'
          + (f', removed {removed} stale' if removed else ''))


# ── the questions ──────────────────────────────────────────────────────────────

def collect_questions(humangen):
    """{l3_id: record} for every rephrasing on disk, kept or excluded."""
    excluded = load_HumanGenRephrasedWithAI_exclusions()
    out = {}
    for fname in sorted(os.listdir(HUMANGEN_REPHRASED_DIR)):
        m = OUT_PATTERN.match(fname)
        if not m:
            continue                       # meta/, meaning_changed.txt
        image_id, qnum = m.group(1), m.group(2)
        original_id = f'HumanGen-L3-{image_id}-{qnum}'
        l3_id       = f'{original_id}-{REPHRASED_SUFFIX}'

        with open(os.path.join(HUMANGEN_REPHRASED_DIR, fname)) as f:
            q = json.load(f)
        meta_path = os.path.join(HUMANGEN_REPHRASED_DIR, 'meta',
                                 f'{image_id}-{qnum}-meta.json')
        meta = {}
        if os.path.isfile(meta_path):
            with open(meta_path) as f:
                meta = json.load(f)

        orig = humangen[original_id]
        if q.get('correct_answer') != orig.get('correct_answer'):
            raise RuntimeError(f'{l3_id}: answer letter differs from the original')

        out[l3_id] = {
            'dataset':           'HumanGenRephrasedWithAI',
            'level':             3,
            'image_id':          image_id,
            'original_l3_id':    original_id,
            'status':            'meaning_changed' if l3_id in excluded else 'kept',
            'question':          q.get('question'),
            'options':           q.get('options'),
            'correct_answer':    q.get('correct_answer'),
            # the rephraser never saw it; carried over from the HumanGen author
            'reasoning':         orig.get('reasoning'),
            'original_question': orig.get('question'),
            'original_options':  orig.get('options'),
            'rephrased_by':      meta.get('rephrased_by'),
            'rephrased_at':      meta.get('rephrased_at'),
            'temperature':       meta.get('temperature'),
            'attempts_used':     meta.get('attempts_used'),
            'question_similarity': meta.get('question_similarity'),
            'warnings':          meta.get('warnings') or [],
        }
    return out


Q_HEADER = ['L3_id', 'original_L3_id', 'image_filename', 'status',
            'question', 'correct_option', 'incorrect_option', 'correct_answer_letter',
            'original_question', 'original_correct_option', 'original_incorrect_option',
            'question_similarity', 'attempts_used', 'warnings',
            'rephrased_by', 'generator_reasoning']


def q_row(l3_id, r):
    correct = r['correct_answer']
    other   = 'B' if correct == 'A' else 'A'
    opts    = r['options'] or {}
    oopts   = r['original_options'] or {}
    return [l3_id, r['original_l3_id'], r['image_id'] + '.png', r['status'],
            cell(r['question']), cell(opts.get(correct)), cell(opts.get(other)),
            cell(correct), cell(r['original_question']),
            cell(oopts.get(correct)), cell(oopts.get(other)),
            cell(r['question_similarity']), cell(r['attempts_used']),
            cell('; '.join(r['warnings'])), cell(r['rephrased_by']),
            cell(r['reasoning'])]


# ── the results ────────────────────────────────────────────────────────────────

def load_jsonl(path):
    rows = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                rows[r['example_id']] = r
    return {k: v for k, v in rows.items() if 'ERROR' not in v}


def r_header(n_trials):
    cols = ['image_filename', 'L3_id', 'original_L3_id', 'question', 'original_question',
            'correct_option', 'incorrect_option', 'generator_reasoning', 'agg_credit']
    for i in range(1, n_trials + 1):
        cols += [f'trial{i}_reasoning', f'trial{i}_credit']
    return cols


def r_row(eid, row, q, n_trials):
    correct = q['correct_answer']
    other   = 'B' if correct == 'A' else 'A'
    opts    = q['options'] or {}
    out = [q['image_id'] + '.png', eid, q['original_l3_id'], q['question'],
           q['original_question'], opts.get(correct, ''), opts.get(other, ''),
           cell(q['reasoning']), cell(row.get('agg_credit'))]
    outputs = row.get('outputs') or []
    for i in range(n_trials):
        if i < len(outputs):
            o = outputs[i]
            out += [cell((o.get('output') or {}).get('reasoning')),
                    cell(o.get('credit'))]
        else:
            out += [MISSING, MISSING]
    return out


def write_results(questions):
    os.makedirs(RESULTS_DST, exist_ok=True)
    for fname in sorted(f for f in os.listdir(RESULTS_SRC) if f.endswith('.jsonl')):
        src = os.path.join(RESULTS_SRC, fname)
        shutil.copy2(src, os.path.join(RESULTS_DST, fname))

        rows    = load_jsonl(src)
        known   = {k: v for k, v in rows.items() if k in questions}
        n_trial = max((len(r.get('outputs') or []) for r in known.values()), default=0)
        order   = sorted(known, key=lambda k: (questions[k]['image_id'], k))
        with open(os.path.join(RESULTS_DST, fname[:-6] + '.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(r_header(n_trial))
            for eid in order:
                w.writerow(r_row(eid, known[eid], questions[eid], n_trial))
        print(f'  {fname[:-6]:48s} {len(order):3d} answered, '
              f'{len(rows) - len(known):2d} unmatched')


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(REPH_DIR, exist_ok=True)
    print('mirror:')
    mirror_source()
    print()
    with open(Q_PATH) as f:
        humangen = json.load(f)

    questions = collect_questions(humangen)

    with open(os.path.join(REPH_DIR, 'humangen_rephrased_questions.json'), 'w') as f:
        json.dump(questions, f, indent=1)
    with open(os.path.join(REPH_DIR, 'humangen_rephrased_questions.csv'),
              'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(Q_HEADER)
        for l3_id in sorted(questions, key=lambda k: (questions[k]['image_id'], k)):
            w.writerow(q_row(l3_id, questions[l3_id]))

    # the instruction is identical in every meta file; take it from one and say so
    instruction = next((r for r in (json.load(open(p))
                                    for p in sorted(glob.glob(os.path.join(
                                        HUMANGEN_REPHRASED_DIR, 'meta', '*.json'))))
                        if r.get('instruction')), {}).get('instruction', '')
    with open(os.path.join(REPH_DIR, 'rephrase_prompt.txt'), 'w') as f:
        f.write('# the instruction given to the rephraser, identical for every '
                'question\n'
                '# model: gemini-2.5-pro, temperature 0.0, up to 5 attempts\n'
                '# the rephraser saw ONLY the question, the two options and which\n'
                '# option is correct -- no image, no caption, no author reasoning\n\n'
                + instruction.strip() + '\n')

    status = collections.Counter(r['status'] for r in questions.values())
    sims   = [r['question_similarity'] for r in questions.values()
              if r['question_similarity'] is not None]
    warned = sum(1 for r in questions.values() if r['warnings'])
    retried = sum(1 for r in questions.values() if (r['attempts_used'] or 1) > 1)
    print(f'questions: {len(questions)} rephrasings')
    print(f'  kept            {status["kept"]:3d}')
    print(f'  meaning_changed {status["meaning_changed"]:3d}')
    print(f'  {retried} needed more than one attempt, {warned} carry a warning')
    print(f'  word overlap with the original: min {min(sims):.2f}, '
          f'mean {sum(sims) / len(sims):.2f}, max {max(sims):.2f}')

    print('\nresults:')
    write_results(questions)
    print(f'\nwrote {REPH_DIR}')
    print(f'wrote {RESULTS_DST}')


if __name__ == '__main__':
    main()
