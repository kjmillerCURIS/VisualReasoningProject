#!/usr/bin/env python3
"""
make_generator_exploration_bundle.py

Packages the generator-model exploration -- the questions eight VLMs wrote under three
prompt versions, the human review verdicts applied to them, and the inference results on
them -- into VisualReasoningProjectData, in the same shape as the rest of that bundle.

WHAT IT WRITES  (everything under VisualReasoningProjectData/)

    AIGeneratorModelExploration/
        <a verbatim mirror of the working AIGeneratorModelExploration/ directory:
         models{,_v2,_v1nocap}/<alias>/ with every -output.json, -LLM_raw.txt and
         _model.json, captions/, images/, filter.json, and both review WebUIs>
        generator_exploration_questions.json   DERIVED: all 960 outputs in one file
        generator_exploration_questions.csv    DERIVED: the same, flat
        generator_prompts/<version>.txt        DERIVED: the three generator prompts,
                                               lifted out of the prompt_utils modules

    Only .DS_Store is skipped by the mirror, and a file that has gone from the source is
    removed from the mirror, so the two stay in step. The three derived paths above are
    written on top of it; nothing else in the directory is derived.

    UniversalVLMInferenceResults/AIGenModelExploration/L3/full_results/
        <model>.jsonl                          copied verbatim from the live results
        <model>.csv                            the bundle's standard L3 columns, plus
                                               generator_model and prompt_version

SOURCES
    AIGeneratorModelExploration/{models,models_v2,models_v1nocap}/<alias>/*-output.json
    AIGeneratorModelExploration/filter.json           (human review verdicts)
    AIGeneratorModelExploration/captions/*.txt
    prompt_utils{,_v2,_v1nocap}.py                    (the generator prompts)
    UniversalVLMInferenceResults/AIGenModelExploration/L3/full_results/*.jsonl

STATUS OF A GENERATION OUTPUT
    unsuitable   the generator declined to write a question for the image
    ambiguous    a question was written, but human review flagged it as wrong,
                 unanswerable or underdetermined (filter.json "ambiguous": true)
    malformed    a question that is not a clean two-option question even after repair
    kept         everything else -- these are the ones inference ran on

    `answer_reassigned` is separate from status: human review changed the generator's
    correct_answer on a kept question. `original_generated_answer` holds what the
    generator said. Flipped questions ARE kept and ARE in the results.

Idempotent: rerunning overwrites the same files with the same content.

Run:
    /opt/miniconda3/envs/ai2thor3/bin/python3 make_generator_exploration_bundle.py
"""

import os, re, csv, json, shutil, collections

import data_utils
from data_utils import (AIGEN_EXPLORATION_BASE, AIGEN_EXPLORATION_VERSION_DIRS,
                        load_AIGenModelExploration, _clean_exploration_question)
from generate_examples import PROMPT_VERSIONS, PROMPT_VERSION_USES_CAPTION

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
BUNDLE      = os.path.join(SCRIPT_DIR, 'VisualReasoningProjectData')
EXPL_DIR    = os.path.join(BUNDLE, 'AIGeneratorModelExploration')
RESULTS_SRC = os.path.join(SCRIPT_DIR, 'UniversalVLMInferenceResults',
                           'AIGenModelExploration', 'L3', 'full_results')
RESULTS_DST = os.path.join(BUNDLE, 'UniversalVLMInferenceResults',
                           'AIGenModelExploration', 'L3', 'full_results')

QNUM        = '0'
OUT_PATTERN = re.compile(r'^(\d+)-(\d+)-output\.json$')
MISSING     = 'NaN'          # the bundle never leaves a cell blank; see README §6

# Prompt versions in the order worth reading, not alphabetically: v1 is the production
# AIGen prompt, v2 its stricter rewrite, v1nocap the caption ablation of v1.
VERSION_ORDER = ['v1', 'v2', 'v1nocap']


# ── the questions ──────────────────────────────────────────────────────────────

def collect_questions():
    """{l3_id: record} for every generation output on disk, kept or not."""
    with open(os.path.join(AIGEN_EXPLORATION_BASE, 'filter.json')) as f:
        marks = json.load(f)

    # whatever the loader admits is, by definition, what inference could have seen
    kept_ids = set(load_AIGenModelExploration(verbose=False)[2])

    out = {}
    for version in VERSION_ORDER:
        vdir = os.path.join(AIGEN_EXPLORATION_BASE,
                            AIGEN_EXPLORATION_VERSION_DIRS[version])
        for model in sorted(os.listdir(vdir)):
            mdir = os.path.join(vdir, model)
            if not os.path.isdir(mdir):
                continue
            for fname in sorted(os.listdir(mdir)):
                m = OUT_PATTERN.match(fname)
                if not m or m.group(2) != QNUM:
                    continue
                image_id = m.group(1)
                with open(os.path.join(mdir, fname)) as f:
                    q = json.load(f)

                l3_id = (f'AIGenModelExploration-L3-{image_id}-{model}-{version}'
                         f'-{QNUM}')
                mark  = marks.get(l3_id, {})

                if 'unsuitable' in q:
                    status = 'unsuitable'
                elif q.get('AMBIGUOUS') is True:
                    status = 'ambiguous'
                elif l3_id in kept_ids:
                    status = 'kept'
                else:
                    status = 'malformed'

                cleaned = (_clean_exploration_question(q)
                           if status in ('kept', 'ambiguous') else None)
                body = cleaned if cleaned is not None else q
                orig = q.get('ORIG_GENERATED_ANSWER')

                out[l3_id] = {
                    'dataset':          'AIGenModelExploration',
                    'level':            3,
                    'image_id':         image_id,
                    'generator_model':  model,
                    'prompt_version':   version,
                    'prompt_uses_caption': PROMPT_VERSION_USES_CAPTION[version],
                    'status':           status,
                    'question':         body.get('question'),
                    'options':          body.get('options'),
                    'correct_answer':   body.get('correct_answer'),
                    'reasoning':        body.get('reasoning'),
                    'original_generated_answer': orig,
                    'answer_reassigned': bool(orig is not None
                                              and orig != body.get('correct_answer')),
                    'flagged_ambiguous': bool(mark.get('ambiguous')),
                    'reviewed':         l3_id in marks,
                    'unsuitable_reason': q.get('unsuitable'),
                }
    return out


Q_HEADER = ['L3_id', 'image_filename', 'generator_model', 'prompt_version',
            'prompt_uses_caption', 'status', 'question', 'correct_option',
            'incorrect_option', 'correct_answer_letter', 'original_generated_answer',
            'answer_reassigned', 'flagged_ambiguous', 'generator_reasoning',
            'unsuitable_reason']


def q_row(l3_id, r):
    opts    = r['options'] or {}
    correct = r['correct_answer']
    other   = 'B' if correct == 'A' else 'A'
    def cell(v):
        return MISSING if v is None or v == '' else v
    return [l3_id, r['image_id'] + '.png', r['generator_model'], r['prompt_version'],
            r['prompt_uses_caption'], r['status'], cell(r['question']),
            cell(opts.get(correct)), cell(opts.get(other)), cell(correct),
            cell(r['original_generated_answer']), r['answer_reassigned'],
            r['flagged_ambiguous'], cell(r['reasoning']),
            cell(r['unsuitable_reason'])]


# ── the results ────────────────────────────────────────────────────────────────

def load_jsonl(path):
    """{example_id: row}, last occurrence wins, ERROR rows dropped."""
    rows = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                rows[r['example_id']] = r
    return {k: v for k, v in rows.items() if 'ERROR' not in v}


def r_header(n_trials):
    cols = ['image_filename', 'L3_id', 'generator_model', 'prompt_version', 'question',
            'correct_option', 'incorrect_option', 'generator_reasoning', 'agg_credit']
    for i in range(1, n_trials + 1):
        cols += [f'trial{i}_reasoning', f'trial{i}_credit']
    return cols


def r_row(eid, row, q, n_trials):
    opts    = q['options'] or {}
    correct = q['correct_answer']
    other   = 'B' if correct == 'A' else 'A'
    def cell(v):
        return MISSING if v is None or v == '' else v
    out = [q['image_id'] + '.png', eid, q['generator_model'], q['prompt_version'],
           q['question'], opts.get(correct, ''), opts.get(other, ''),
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
        out_csv = os.path.join(RESULTS_DST, fname[:-6] + '.csv')
        with open(out_csv, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(r_header(n_trial))
            for eid in order:
                w.writerow(r_row(eid, known[eid], questions[eid], n_trial))
        print(f'  {fname[:-6]:48s} {len(order):4d} answered, '
              f'{len(rows) - len(known):2d} unmatched, '
              f'{594 - len(rows):2d} all-ERROR')


# ── prompts and captions ───────────────────────────────────────────────────────

def mirror_source():
    """Copy AIGeneratorModelExploration/ into the bundle verbatim, minus .DS_Store.

    Files deleted from the source are deleted from the mirror, so a rerun cannot leave
    a stale question or result behind. The two derived files this script writes are
    named explicitly so the sweep never removes them.
    """
    derived = {'generator_exploration_questions.json',
               'generator_exploration_questions.csv',
               'generator_prompts'}
    n_copied = 0

    for root, dirs, files in os.walk(AIGEN_EXPLORATION_BASE):
        rel = os.path.relpath(root, AIGEN_EXPLORATION_BASE)
        dst_root = EXPL_DIR if rel == '.' else os.path.join(EXPL_DIR, rel)
        os.makedirs(dst_root, exist_ok=True)
        for fname in files:
            if fname == '.DS_Store':
                continue
            src = os.path.join(root, fname)
            dst = os.path.join(dst_root, fname)
            if not (os.path.exists(dst)
                    and os.path.getsize(src) == os.path.getsize(dst)
                    and os.path.getmtime(src) <= os.path.getmtime(dst)):
                shutil.copy2(src, dst)
                os.chmod(dst, 0o644)      # filter.json is 0600 in the working copy
            n_copied += 1

    # anything in the mirror that is no longer in the source, derived files excepted
    removed = 0
    for root, dirs, files in os.walk(EXPL_DIR, topdown=False):
        rel = os.path.relpath(root, EXPL_DIR)
        if rel.split(os.sep)[0] in derived:
            continue
        src_root = (AIGEN_EXPLORATION_BASE if rel == '.'
                    else os.path.join(AIGEN_EXPLORATION_BASE, rel))
        for fname in files:
            if rel == '.' and fname in derived:
                continue
            if not os.path.exists(os.path.join(src_root, fname)):
                os.remove(os.path.join(root, fname))
                removed += 1
        if rel != '.' and not os.path.isdir(src_root) and not os.listdir(root):
            os.rmdir(root)

    print(f'  mirrored {n_copied} files from AIGeneratorModelExploration/'
          + (f', removed {removed} stale' if removed else ''))


def write_prompts():
    pdir = os.path.join(EXPL_DIR, 'generator_prompts')
    os.makedirs(pdir, exist_ok=True)
    for version in VERSION_ORDER:
        part1, _icl, part2 = PROMPT_VERSIONS[version]
        caption = ('yes' if PROMPT_VERSION_USES_CAPTION[version] else 'no')
        text = (f'# generator prompt {version}\n'
                f'# caption shown to the generator: {caption}\n'
                f'# The in-context examples that sit between the two parts below are\n'
                f'# interleaved text and images and are not reproduced here; they are\n'
                f'# built by codes/generate_examples.py (build_prompt).\n\n'
                f'===== SYSTEM PROMPT, PART 1 =====\n{part1}\n'
                f'===== IN-CONTEXT EXAMPLES (text + images, see build_prompt) =====\n\n'
                f'===== SYSTEM PROMPT, PART 2 =====\n{part2}\n')
        with open(os.path.join(pdir, f'{version}.txt'), 'w') as f:
            f.write(text)
    print(f'  {len(VERSION_ORDER)} generator prompts')


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(EXPL_DIR, exist_ok=True)
    print('mirror:')
    mirror_source()
    print()
    questions = collect_questions()

    with open(os.path.join(EXPL_DIR, 'generator_exploration_questions.json'), 'w') as f:
        json.dump(questions, f, indent=1)
    with open(os.path.join(EXPL_DIR, 'generator_exploration_questions.csv'),
              'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(Q_HEADER)
        for l3_id in sorted(questions,
                            key=lambda k: (questions[k]['prompt_version'],
                                           questions[k]['generator_model'],
                                           questions[k]['image_id'])):
            w.writerow(q_row(l3_id, questions[l3_id]))

    status = collections.Counter(r['status'] for r in questions.values())
    print(f'questions: {len(questions)} generation outputs')
    for s in ('kept', 'ambiguous', 'unsuitable', 'malformed'):
        print(f'  {s:12s} {status[s]:4d}')
    print(f'  {sum(r["answer_reassigned"] for r in questions.values()):4d} '
          f'answers reassigned by review (all of them kept)')

    by_v = collections.Counter((r['prompt_version'], r['status'])
                               for r in questions.values())
    print('\nby prompt version:')
    print(f'  {"version":10} {"outputs":>8} {"kept":>6} {"ambig":>6} '
          f'{"unsuit":>7} {"malf":>5}')
    for v in VERSION_ORDER:
        tot = sum(n for (vv, _), n in by_v.items() if vv == v)
        print(f'  {v:10} {tot:8d} {by_v[(v, "kept")]:6d} {by_v[(v, "ambiguous")]:6d} '
              f'{by_v[(v, "unsuitable")]:7d} {by_v[(v, "malformed")]:5d}')

    print()
    write_prompts()
    print('\nresults:')
    write_results(questions)
    print(f'\nwrote {EXPL_DIR}')
    print(f'wrote {RESULTS_DST}')


if __name__ == '__main__':
    main()
