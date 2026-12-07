#!/usr/bin/env python3
"""
Build CSV spreadsheets from the step annotations (AnnotationWebUIFull) and the
S-probe judgments (evaluate_list_obs_attempts.py output).

Outputs, into OUT_DIR:
  * step_annotations.csv      -- one row per L3 question with a non-empty step annotation.
  * S_attempted__<model>.csv  -- one per VLM the judge runs (excl. moonshot / SKIP_MODELS),
                                 same rows in the same order as step_annotations.csv.

The S-probe only judges "Visual:" steps, so the per-VLM sheets only carry visual-step
attempt counts (total + explicit-level breakdown); knowledge/synthesis have no probe data.
S_attempted values are averaged across the (non-ERROR) trials, like agg_credit.

Run:
    conda run -n ai2thor3 python3 make_annotation_sprobe_spreadsheets.py
"""

import os, sys, json, csv

from universal_vlm_inference_pipeline import MODELS, SKIP_MODELS

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
ANN_PATH     = os.path.join(SCRIPT_DIR, 'AnnotationWebUIFull', 'annotations.json')
RESULTS_BASE = os.path.join(SCRIPT_DIR, 'UniversalVLMInferenceResults')
OUT_DIR      = os.path.join(SCRIPT_DIR, 'annotation_sprobe_spreadsheets')

# Written wherever a value does not exist. Never leave a numeric cell blank: an empty
# cell reads as 0 in several spreadsheet tools, and 0 here means "attempted none of the
# steps", which is a real and very different result. pandas reads 'NaN' as NaN.
MISSING = 'NaN'

VALID_PREFIXES = ('Visual: ', 'Knowledge: ', 'Synthesis: ')
EXPLICIT_LEVELS = [('everything', 'EVERYTHING'),
                   ('some_things', 'SOME_THINGS'),
                   ('nothing', 'NOTHING')]

# step_annotations.csv per-path fields
ANN_FIELDS = ['total_num_steps', 'num_visual_steps', 'num_knowledge_steps', 'num_synthesis_steps',
              'num_everything_explicit_steps', 'num_some_things_explicit_steps', 'num_nothing_explicit_steps']
# S sheet per-path fields (visual-only): total_visual + explicit-level breakdown
S_FIELDS = ['num_total_visual_steps',
            'num_everything_explicit_steps', 'num_some_things_explicit_steps', 'num_nothing_explicit_steps']


# ── Small helpers ───────────────────────────────────────────────────────────────
def dataset_of(l3_id):
    dataset = l3_id.split('-')[0]
    assert(dataset in ['HumanGen', 'AIGen'])
    return dataset

def image_id_of(l3_id):
    return l3_id.split('-')[2]

def path_of(step):
    path_type = step.get('path_type')
    assert(path_type in ['MAIN_PATH', 'AUX_PATH'])
    return path_type

def safe_name(model_id):
    return model_id.split('/')[-1].replace(':', '_')

def validate(l3_id, steps):
    for i, s in enumerate(steps):
        if not s.get('description', '').startswith(VALID_PREFIXES):
            print(f"INVALID ANNOTATION: '{l3_id}' step {i+1} (1-indexed) does not start with "
                  f"'Visual: '/'Knowledge: '/'Synthesis: '.\n  Offending: {s.get('description','')!r}",
                  file=sys.stderr)
            sys.exit(1)


# ── Data loading ─────────────────────────────────────────────────────────────────
def load_rows():
    """Return [(l3_id, steps), ...] for non-empty annotations, in file order; validates + prints."""
    with open(ANN_PATH) as f:
        items = json.load(f).get('items', {})
    rows = [(eid, v['steps']) for eid, v in items.items() if v.get('steps')]
    for eid, steps in rows:
        validate(eid, steps)
    print(f'{len(rows)} annotated examples '
          f'({sum(dataset_of(e)=="HumanGen" for e,_ in rows)} HumanGen, '
          f'{sum(dataset_of(e)=="AIGen" for e,_ in rows)} AIGen)')
    return rows

def load_agg_credit(safe):
    out = {}
    for src in ('HumanGen', 'AIGen'):
        fp = os.path.join(RESULTS_BASE, src, 'L3', 'full_results', f'{safe}.jsonl')
        if not os.path.exists(fp):
            continue
        with open(fp) as f:
            for line in f:
                r = json.loads(line)
                if 'agg_credit' in r and 'ERROR' not in r:
                    out[r['example_id']] = r['agg_credit']
    return out

def load_eval(safe):
    out = {}
    for src in ('HumanGen', 'AIGen'):
        fp = os.path.join(RESULTS_BASE, src, 'L3-list-obs-eval', 'full_results', f'{safe}.jsonl')
        if not os.path.exists(fp):
            continue
        with open(fp) as f:
            for line in f:
                r = json.loads(line)
                out[r['example_id']] = r
    return out


# ── Count computation ─────────────────────────────────────────────────────────────
def ann_path_counts(steps, path):
    sub = [s for s in steps if path_of(s) == path]
    d = {
        'total_num_steps':       len(sub),
        'num_visual_steps':      sum(s['description'].startswith('Visual: ')     for s in sub),
        'num_knowledge_steps':   sum(s['description'].startswith('Knowledge: ')  for s in sub),
        'num_synthesis_steps':   sum(s['description'].startswith('Synthesis: ')  for s in sub),
    }
    for name, lvl in EXPLICIT_LEVELS:
        d[f'num_{name}_explicit_steps'] = sum(s.get('explicit_in_question') == lvl for s in sub)
    return d

def visual_meta(steps):
    """Ordered (path_type, explicit_level) for each Visual step -- aligns with judge's attempted[]."""
    return [(path_of(s), s.get('explicit_in_question'))
            for s in steps if s['description'].startswith('Visual: ')]

def s_attempted_counts(vmeta, eval_row, l3_id):
    """Per-path dict of averaged (over non-ERROR trials) attempted visual-step counts, or None."""
    if not eval_row or 'outputs' not in eval_row:
        return None
    trials = [o for o in eval_row['outputs'] if isinstance(o, dict) and 'attempted' in o]
    if not trials:
        return None
    n_vis = len(vmeta)
    per_path = {p: {fld: 0.0 for fld in S_FIELDS} for p in ('MAIN_PATH', 'AUX_PATH')}
    for o in trials:
        att = o['attempted']
        if len(att) != n_vis:
            print(f"ALIGNMENT ERROR: '{l3_id}' has {n_vis} visual steps but a trial reports "
                  f"{len(att)} verdicts -- eval data is stale, re-run the judge.", file=sys.stderr)
            sys.exit(1)
        for (ptype, lvl), a in zip(vmeta, att):
            if a != 'yes':
                continue
            d = per_path[ptype]
            d['num_total_visual_steps'] += 1
            for name, L in EXPLICIT_LEVELS:
                if lvl == L:
                    d[f'num_{name}_explicit_steps'] += 1
    k = len(trials)
    for p in per_path:
        for fld in per_path[p]:
            per_path[p][fld] = round(per_path[p][fld] / k, 4)
    return per_path


# ── Header + sheet writers ─────────────────────────────────────────────────────────
def ann_header():
    header = ['dataset', 'image_id', 'L3_id']
    for path in ('main_path', 'aux_path'):
        header += [f'{path}_{fld}' for fld in ANN_FIELDS]
    return header

def s_header():
    header = ['dataset', 'image_id', 'L3_id']
    for path in ('main_path', 'aux_path'):
        header += [f'S_attempted_{path}_{fld}' for fld in S_FIELDS]
    header += ['correct']
    return header

def write_annotation_sheet(rows):
    out_fp = os.path.join(OUT_DIR, 'step_annotations.csv')
    with open(out_fp, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(ann_header())
        for eid, steps in rows:
            row = [dataset_of(eid), image_id_of(eid), eid]
            for path in ('MAIN_PATH', 'AUX_PATH'):
                c = ann_path_counts(steps, path)
                row += [c[fld] for fld in ANN_FIELDS]
            w.writerow(row)
    print(f'wrote {out_fp}')

def write_vlm_sheet(model_id, rows):
    safe   = safe_name(model_id)
    credit = load_agg_credit(safe)
    evals  = load_eval(safe)
    out_fp = os.path.join(OUT_DIR, f'S_attempted__{safe}.csv')
    n_with_s = 0
    with open(out_fp, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(s_header())
        for eid, steps in rows:
            row = [dataset_of(eid), image_id_of(eid), eid]
            counts = s_attempted_counts(visual_meta(steps), evals.get(eid), eid)
            if counts is None:
                # no judge record for this (model, question) -- write NaN, never blank,
                # so it can't be read as a zero attempt count
                row += [MISSING] * (len(S_FIELDS) * 2)
            else:
                n_with_s += 1
                for path in ('MAIN_PATH', 'AUX_PATH'):
                    row += [counts[path][fld] for fld in S_FIELDS]
            row.append(credit.get(eid, MISSING))
            w.writerow(row)
    print(f'  {os.path.basename(out_fp)}: {n_with_s}/{len(rows)} rows with S-probe data')

def run_models():
    return [m[0] for m in MODELS if m[0] not in SKIP_MODELS and m[0] != 'moonshotai.kimi-k2.5']


# ── Main ─────────────────────────────────────────────────────────────────────────
def main():
    rows = load_rows()
    os.makedirs(OUT_DIR, exist_ok=True)
    write_annotation_sheet(rows)
    models = run_models()
    print(f'\nBuilding {len(models)} per-VLM sheets...')
    for model_id in models:
        write_vlm_sheet(model_id, rows)
    print(f'\nDone. CSVs in {OUT_DIR}')


if __name__ == '__main__':
    main()
