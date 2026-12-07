#!/usr/bin/env python3
"""
senate_accuracy_table.py

L3 accuracy under "senate" weighting: every human-study participant counts equally.

    for each participant p:
        score(model, p) = mean agg_credit of `model` over p's own question list
    accuracy(model)     = uniform mean of score(model, p) over participants

The human row uses each participant's own credit on the same list, so the human and
the VLMs are scored on exactly the same per-participant question sets. Duplicated
questions within a participant are kept as independent samples (they appear twice in
that participant's list, for the human and for every VLM alike).

Run:
    conda run -n ai2thor3 python3 senate_accuracy_table.py
"""

import os, csv
from collections import defaultdict

import numpy as np

from analyze_reasoning_paths import (HUMAN_CSV, DISPLAY, run_models, load_level,
                                     dataset_of)

DATASETS = ['HumanGen', 'AIGen']


def participant_lists():
    """{participant: {dataset: [(qid, human_credit), ...]}} -- duplicates kept."""
    out = defaultdict(lambda: defaultdict(list))
    with open(HUMAN_CSV) as f:
        for r in csv.DictReader(f):
            out[r['participant_id']][dataset_of(r['question_id'])].append(
                (r['question_id'], int(r['credit'])))
    return out


def senate(per_participant):
    """Uniform mean over participants of each participant's own mean (None = skip)."""
    vals = [v for v in per_participant if v is not None]
    return float(np.mean(vals)) if vals else float('nan')


def human_scores(lists, dataset):
    return [float(np.mean([c for _, c in lists[p][dataset]])) if lists[p][dataset] else None
            for p in sorted(lists)]


def model_scores(lists, dataset, credit):
    """Per-participant mean of this model's agg_credit over that participant's list."""
    scores, missing = [], 0
    for p in sorted(lists):
        vals = []
        for qid, _ in lists[p][dataset]:
            row = credit.get(qid)
            if row is None:
                missing += 1
            else:
                vals.append(row['agg_credit'])
        scores.append(float(np.mean(vals)) if vals else None)
    return scores, missing


def main():
    lists  = participant_lists()
    models = run_models()

    n_part = len(lists)
    counts = {ds: sum(len(lists[p][ds]) for p in lists) for ds in DATASETS}
    qs     = {ds: len({q for p in lists for q, _ in lists[p][ds]}) for ds in DATASETS}
    print(f'{n_part} participants | '
          + ' | '.join(f'{ds}: {counts[ds]} responses over {qs[ds]} questions'
                       for ds in DATASETS))
    print()

    rows = [('Humans', {ds: senate(human_scores(lists, ds)) for ds in DATASETS}, 0)]
    for m in models:
        credit = load_level(m, 'L3')
        if not credit:
            continue
        cells, miss = {}, 0
        for ds in DATASETS:
            s, n = model_scores(lists, ds, credit)
            cells[ds], miss = senate(s), miss + n
        rows.append((DISPLAY.get(m, m), cells, miss))

    w = max(len(r[0]) for r in rows) + 2
    print(f'{"":{w}}{"HumanGen":>10}{"AIGen":>10}')
    print('-' * (w + 20))
    for name, cells, miss in rows:
        flag = f'   ({miss} missing)' if miss else ''
        print(f'{name:{w}}' + ''.join(f'{100 * cells[ds]:>9.1f}%' for ds in DATASETS) + flag)


if __name__ == '__main__':
    main()
