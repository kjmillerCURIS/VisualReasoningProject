#!/usr/bin/env python3
"""
oracle_senate_tables.py

L3 accuracy under the four L1/L2-oracle conditions, senate weighted (each human-study
participant's own question list is scored, then those per-participant means are averaged
uniformly -- see senate_accuracy_table.py).

Conditions, as the inference pipeline defines them:
    QA         ground-truth L1/L2 QA pairs REPLACE the image   (--L1L2-oracle)
    QA+img     QA pairs alongside the image                    (--L1L2-oracle-img)
    QA+cap     QA pairs + PixMo-Cap caption, no image          (--L1L2-oracle-cap)
    QA+img+cap image + caption + QA pairs                      (--L1L2-oracle-img-cap)

The plain L3 (image only, no oracle) column is printed first for reference, along with
the human row, which exists only in that condition.

Run:
    conda run -n ai2thor3 python3 oracle_senate_tables.py
"""

import os

import numpy as np

from analyze_reasoning_paths import (DISPLAY, run_models, load_level, safe_name,
                                     _load_jsonl_dedup, RESULTS_BASE)
from make_paired_accuracy_plots import participant_lists, senate

DATASETS = ['HumanGen', 'AIGen']

# (column header, level directory). The oracle runs name their files
# "<model>-<suffix>.jsonl" rather than plain "<model>.jsonl", so they need their own
# loader; the suffix is the level directory minus the leading "L3-".
CONDITIONS = [('L3',         'L3'),
              ('QA',         'L3-oracle'),
              ('QA+img',     'L3-oracle-img'),
              ('QA+cap',     'L3-oracle-cap'),
              ('QA+img+cap', 'L3-oracle-img-cap')]


def load_condition(model_id, level):
    """{example_id: row} for one model in one condition, both datasets merged."""
    if level == 'L3':
        return load_level(model_id, 'L3')
    suffix = level[len('L3-'):]
    out = {}
    for src in DATASETS:
        out.update(_load_jsonl_dedup(os.path.join(
            RESULTS_BASE, src, level, 'full_results',
            f'{safe_name(model_id)}-{suffix}.jsonl')))
    return out


def model_cell(lists, dataset, credit):
    score = lambda qid, c: (credit[qid]['agg_credit'] if qid in credit else None)
    return senate(lists, dataset, None, score)


def main():
    lists  = participant_lists()
    models = run_models()
    cols   = [c for c, _ in CONDITIONS]

    # {model: {condition: {dataset: (acc, n_participants)}}}
    table = {}
    for m in models:
        loaded = {c: load_condition(m, lvl) for c, lvl in CONDITIONS}
        if not loaded['L3']:
            continue
        table[m] = {c: {ds: model_cell(lists, ds, loaded[c]) for ds in DATASETS}
                    for c in cols}
    human = {ds: senate(lists, ds, None, lambda qid, c: c) for ds in DATASETS}

    w = max(len(DISPLAY.get(m, m)) for m in table) + 2
    for ds in DATASETS:
        print(f'\n=== {ds} (senate weighted, 12 participants) ===')
        print(f'{"":{w}}' + ''.join(f'{c:>12}' for c in cols))
        print('-' * (w + 12 * len(cols)))
        for m in table:
            cells = []
            for c in cols:
                acc, n = table[m][c][ds]
                cells.append(f'{100 * acc:>11.1f}%' if np.isfinite(acc) else f'{"--":>12}')
            print(f'{DISPLAY.get(m, m):{w}}' + ''.join(cells))
        print(f'{"Humans":{w}}' + f'{100 * human[ds][0]:>11.1f}%'
              + ''.join(f'{"--":>12}' for _ in cols[1:]))

    # any question a model is missing in a condition shrinks that cell's sample
    print()
    for m in table:
        for c, lvl in CONDITIONS:
            got = load_condition(m, lvl)
            gaps = {ds: sum(1 for p in lists for q, _ in lists[p][ds] if q not in got)
                    for ds in DATASETS}
            if any(gaps.values()):
                print(f'  note: {DISPLAY.get(m, m):22} {c:11} missing responses '
                      + ', '.join(f'{ds}={gaps[ds]}' for ds in DATASETS if gaps[ds]))


if __name__ == '__main__':
    main()
