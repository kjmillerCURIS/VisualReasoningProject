#!/usr/bin/env python3
"""
l12_senate_table.py

Perceptual-probe (L1/L2) accuracy, aggregated the way the L3 senate tables are:

    1. pool every probe hanging off an L3 question and average them   -> one score per L3
    2. average those per-L3 scores within each human-study participant's question list
    3. average the per-participant means uniformly                    -> senate weighting

Step 1 means an L3 with nine probes counts the same as one with four. Step 2/3 reuse the
human study's question lists, so the L1/L2 numbers sit on the same sample as the L3 ones
and can be read side by side.

Run:
    conda run -n ai2thor3 python3 l12_senate_table.py
"""

import json, os

import numpy as np

from analyze_reasoning_paths import DISPLAY, run_models, load_level
from make_paired_accuracy_plots import participant_lists, senate

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
Q_PATH     = os.path.join(SCRIPT_DIR, 'questions_dump.json')
DATASETS   = ['HumanGen', 'AIGen']


def probe_ids(category=None):
    """{l3_id: [l12_id, ...]} for every L3 that has probes.

    With `category`, keep only L1 probes of that taxonomy category; L3s left with no
    probe are dropped entirely rather than scored on an empty set.
    """
    with open(Q_PATH) as f:
        questions = json.load(f)
    out = {}
    for k, e in questions.items():
        if e['level'] != 3:
            continue
        ids = [i for i in e.get('l12_ids', [])
               if i in questions
               and (category is None or questions[i].get('category') == category)]
        if ids:
            out[k] = ids
    return out


def l3_scores(probes, l12_credit):
    """{l3_id: mean agg_credit over that L3's probes} -- step 1."""
    out = {}
    for l3_id, ids in probes.items():
        vals = [l12_credit[i]['agg_credit'] for i in ids if i in l12_credit]
        if vals:
            out[l3_id] = float(np.mean(vals))
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--category', default=None,
                    help='Restrict to one L1 taxonomy category, e.g. orientation.')
    args = ap.parse_args()

    lists  = participant_lists()
    probes = probe_ids(args.category)
    models = run_models()

    rows = []
    for m in models:
        l12 = load_level(m, 'L12')
        l3  = load_level(m, 'L3')
        if not l12:
            continue
        scores = l3_scores(probes, l12)
        cells = {}
        for ds in DATASETS:
            cells[f'L1/L2 {ds}'] = senate(lists, ds, None,
                                          lambda qid, c: scores.get(qid))
            cells[f'L3 {ds}'] = senate(lists, ds, None,
                                       lambda qid, c, cr=l3: (cr[qid]['agg_credit']
                                                              if qid in cr else None))
        rows.append((DISPLAY.get(m, m), cells,
                     {ds: sum(1 for p in lists for q, _ in lists[p][ds]
                              if q not in scores) for ds in DATASETS}))

    cols = ['L1/L2 HumanGen', 'L1/L2 AIGen', 'L3 HumanGen', 'L3 AIGen']
    w = max(len(r[0]) for r in rows) + 2
    tag = f' [{args.category} only]' if args.category else ''
    n_l3 = {ds: sum(1 for q in probes if q.startswith(ds)) for ds in DATASETS}
    print(f'\n=== Perceptual probes{tag}, senate weighted (probes averaged within each L3) ===')
    print('    L3s with >=1 such probe: '
          + ', '.join(f'{ds} {n_l3[ds]}' for ds in DATASETS))
    print(f'{"":{w}}' + ''.join(f'{c:>16}' for c in cols))
    print('-' * (w + 16 * len(cols)))
    for name, cells, _ in rows:
        print(f'{name:{w}}' + ''.join(
            (f'{100 * cells[c][0]:>15.1f}%' if np.isfinite(cells[c][0]) else f'{"--":>16}')
            for c in cols))

    for name, _, gaps in rows:
        if any(gaps.values()):
            print(f'  note: {name:22} no probe score for '
                  + ', '.join(f'{ds}={gaps[ds]} responses' for ds in DATASETS if gaps[ds]))


if __name__ == '__main__':
    main()
