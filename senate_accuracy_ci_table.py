#!/usr/bin/env python3
"""
senate_accuracy_ci_table.py

Senate-weighted L3 accuracy with bootstrap confidence intervals: one row per inferring
VLM, plus a HUMANS row, and one column per dataset plus their difference.

    rows    the eight VLMs of make_paired_accuracy_plots.BOXED_MODELS, in the paper's
            row order, then the human subjects
    cols    HumanGen, AIGen, AIGen - HumanGen, then three columns comparing that VLM
            with the human subjects: the AIGen gap, the HumanGen gap, and the difference
            of the two gaps
    cell    accuracy (%) with a 95% BCa bootstrap interval

SENATE WEIGHTING
    Every human-study participant counts equally:

        score(subject, p) = mean credit of `subject` over p's own question list
        accuracy(subject) = uniform mean of score(subject, p) over participants

    Written out at the level of a (participant, response) row, that is a weighted mean
    with w = 1 / (n_participants * n_responses_by_that_participant). Rows are then folded
    up to QUESTIONS: a question's weight is the sum of the weights of the rows mentioning
    it, and its value is the weighted mean of those rows' credit:

        w(q) = sum over views of  1 / (n_participants * n_responses_by_that_viewer)

    So a question seen by more people carries more weight, but each view is discounted by
    how many questions that viewer answered -- participants here answered between 10 and
    30 HumanGen questions, so a view from one of the short lists counts up to three times
    a view from a long one. w(q) is therefore NOT proportional to the raw view count.

    The fold is exact -- sum(w_q * y_q) == sum(w_r * y_r) term for term -- so the point
    estimate is identical to make_paired_accuracy_plots.senate(), which this script
    asserts for every cell on every run.

    A VLM's rows all carry the same agg_credit, so y_q is just that. The human row's y_q
    is the weighted mean of the people who answered q. Weights are model-specific where a
    VLM has no prediction: that row drops out, shrinking its participant's n and
    reweighting the rest -- exactly what senate() does by averaging the values it has.

INTERVALS
    scipy.stats.bootstrap, BCa, 10000 resamples. A question is one OBSERVATION with two
    fields, its credit and its weight -- but scipy has no notion of a multivariate
    observation: every element of `data` is a sample of scalars, and handing it an
    (n, 2) array of records makes it treat the second axis as a batch dimension and
    bootstrap each field separately. So the observation is encoded as the thing scipy
    can resample -- its INDEX -- and the statistic looks both fields up:

        bootstrap((idx,),       accuracy)                    one dataset
        bootstrap((idx_a, idx_h), difference, paired=False)   AIGen - HumanGen

    Indices make the credit/weight pairing structural: one drawn index is the lookup for
    both, so a weight can never be resampled away from its question. `paired` is then
    left to mean the only thing it should mean here, a relationship BETWEEN datasets --
    and it is False, because the two are disjoint question sets (0 shared images) with
    nothing to match up. Passing the four value arrays instead would make paired=False
    resample each credit array away from its own weight array (and in fact dies in the
    BCa jackknife with a shape error), while paired=True would force HumanGen question i
    to be drawn with AIGen question i, which is meaningless -- and impossible anyway,
    since the samples are different lengths.

COMPARING A VLM WITH THE HUMANS: THE PAIRED BOOTSTRAP
    The last three columns compare two ANSWERERS rather than two datasets, and the two
    answerers worked the same questions. That calls for the paired bootstrap, the standard
    treatment for one system against another on a shared test set: resample the questions
    ONCE and score both answerers on the same resample, so whatever makes a question hard
    cancels inside the difference instead of being resampled into it. Drawing the VLM's
    questions independently of the humans' would discard the covariance term of
    Var(A - B) = Var(A) + Var(B) - 2Cov(A, B); the two answerers find the same questions
    hard, so that term is large and positive and dropping it inflates the interval.

    Pairing needs one question set and one weight vector for both answerers, so a gap is
    computed on the questions THAT VLM ANSWERED, with the humans rescored on the same set.
    Senate weights depend only on the participants' lists and which questions survive --
    not on who is being scored -- so the two halves share a weight vector exactly, and the
    gap is a weighted mean of per-question differences. Where a VLM answered everything
    its human half is identical to the Humans row; where it did not (groboticser2 is
    missing 17) the human half is that row recomputed on the smaller set. Both identities
    are asserted on every run.

    The difference of the two gaps is both at once: paired WITHIN a dataset, independent
    BETWEEN them. Two index vectors, four values looked up.

        bootstrap((idx,),         gap)                     one dataset's gap
        bootstrap((idx_a, idx_h), did, paired=False)        AIGen gap - HumanGen gap

    A positive entry in that column means the VLM's drop-off from AIGen to HumanGen is
    steeper than the human subjects' drop-off over the same questions.

    The Humans row has no one to be compared with, so all three columns are '-' there.

    Every interval in the table is TWO-SIDED at LEVEL, which is what "confidence
    interval" means and what an ML paper is expected to report. One row's
    difference-of-gaps interval includes zero, so that row alone is re-run at a ladder of
    lower levels and printed underneath the table: an interval at level L excludes zero
    exactly when the two-sided p-value is below 1 - L, so the level at which the lower
    bound crosses zero brackets p. Nothing about the table or the .tex changes.

THE UNIT IS A QUESTION, IN THE HUMAN ROW TOO
    A human-study response is one (participant, question) cell, and those cells are not
    independent: they share participants and they share questions. Rather than model that
    crossed structure, the responses on a question are averaged into one senate-weighted
    value first, and questions are then resampled -- so the sample is 58 or 153 questions,
    never 210 or 420 responses.

    The averaging costs nothing. Were responses iid, averaging m of them divides a point's
    spread by sqrt(m) and divides the number of points by m, leaving the bootstrap width
    -- spread / sqrt(count) -- unchanged: with n questions of m answers each, resampling
    rows gives sigma^2 / (n*m) and resampling question means gives (1/n)(sigma^2 / m), the
    same number. The two part company only when question difficulty is real, and there it
    is the ROW-level bootstrap that is wrong, treating correlated rows as independent. So
    pre-averaging is weakly the better of the two in every case, and it is the one that is
    easy to state.

    What it does not cover is person-to-person ability. The same 12 people answered
    everything, so the question values are tied together through a fixed roster, and
    resampling questions treats them as 58 independent draws. These intervals are
    therefore CONDITIONAL ON THESE PARTICIPANTS and generalize over questions only.
    Under that reading the human row's two columns are independent -- disjoint question
    sets, and the roster is not resampled -- so its difference is computed exactly like a
    VLM's, with the two datasets resampled independently of each other.

Writes rebuttal_assets/senate_accuracy_table.tex

Run:
    /opt/miniconda3/envs/ai2thor3/bin/python3 senate_accuracy_ci_table.py
"""

import os, sys
from collections import defaultdict

import numpy as np
from scipy.stats import bootstrap

import make_paired_accuracy_plots as pap
from analyze_reasoning_paths import (DISPLAY, load_level, run_models, print_grid,
                                     write_latex, fmt_cell)

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
REBUTTAL_DIR = os.path.join(SCRIPT_DIR, 'rebuttal_assets')
OUT_ACC      = os.path.join(REBUTTAL_DIR, 'senate_accuracy_table.tex')
OUT_CMP      = os.path.join(REBUTTAL_DIR, 'senate_comparison_table.tex')

DATASETS  = ['HumanGen', 'AIGen']

# the paired VLM-vs-humans gaps, in column order; drives the headings and the cells
# together, so this list can be reordered freely
GAP_ORDER = ['HumanGen', 'AIGen']

# Cells are built in one order -- the two accuracies, the two paired gaps, the
# within-answerer dropoff, the difference of dropoffs -- and then written out as TWO tex
# files, because six columns of stacked cells do not fit across a page. The console keeps
# all six in one grid. ACC_* is the first table, CMP_* the second; each tex heading is a
# \shortstack so a long name costs height instead of width.
ACC_SLICE = slice(0, 2)
CMP_SLICE = slice(2, 6)
ACC_HEAD  = DATASETS
# The last two headings are bare names, defined in the caption rather than spelled out
# in the header: writing them out costs more width than the table has to give.
CMP_HEAD  = ([f'{ds}\n(VLM - Humans)' for ds in GAP_ORDER]
             + ['Dropoff', 'Dropoff Difference'])
ACC_TEX   = DATASETS
CMP_TEX   = ([r'\shortstack{%s\\(VLM $-$ Humans)}' % ds for ds in GAP_ORDER]
             + ['Dropoff', 'Dropoff Difference'])
RESAMPLES = 10000
LEVEL     = 0.95
SEED      = 20261111          # fixed, so reruns reproduce every interval exactly
PREC      = 1                 # decimals on an accuracy in percent

# The table is two-sided throughout, at LEVEL. One row's difference-of-gaps interval
# includes zero, so that row alone is also run at a ladder of lower levels, reported
# BELOW the table and never in it, to bracket its two-sided p-value.
SCAN_ROW    = 'GPT-6 Astra'
# a ladder fine enough to bracket the crossing: the lower bound moves only about 0.04
# points per 0.002 of level here, so coarser steps all land on one side of zero
SCAN_LEVELS = [0.900, 0.902, 0.904, 0.906, 0.908, 0.910]
SCAN_PREC   = 2               # the crossing happens within a tenth of a point of zero
SCAN_LPREC  = 3               # ... which needs three decimals of level to resolve


def weighted_mean(credit, w):
    return float(np.sum(w * credit) / np.sum(w))


def fold(lists, dataset, keep=None):
    """qid -> [sum of senate weights, sum of weight * human credit] for one dataset.

    keep=None folds every response. Otherwise only responses on a question in `keep` are
    folded, which shrinks that participant's n and reweights what is left -- exactly what
    senate() does when a VLM has no prediction. The weights depend only on the
    participants' lists and on `keep`, never on who is being scored, which is what lets a
    VLM and the humans share one weight vector.
    """
    per_p = {}
    for p in sorted(lists):
        rows = [(qid, float(c)) for qid, c in lists[p][dataset]
                if keep is None or qid in keep]
        if rows:                      # a participant with nothing here drops out
            per_p[p] = rows

    agg = defaultdict(lambda: [0.0, 0.0])
    for rows in per_p.values():
        w_row = 1.0 / (len(per_p) * len(rows))
        for qid, c in rows:
            cell = agg[qid]
            cell[0] += w_row
            cell[1] += w_row * c
    return agg


def question_data(lists, dataset, credit=None):
    """(credit array, weight array) over the questions of one dataset, senate weighted.

    credit=None gives the human row (y = that question's weighted mean human credit);
    otherwise y = the VLM's agg_credit and questions it did not answer are dropped.
    """
    agg  = fold(lists, dataset, None if credit is None else credit)
    qids = list(agg)
    y = np.array([credit[q]['agg_credit'] if credit is not None
                  else agg[q][1] / agg[q][0] for q in qids])
    w = np.array([agg[q][0] for q in qids])
    return y, w


def paired_data(lists, dataset, credit):
    """(VLM credit, human credit, weight) per question, for the paired bootstrap.

    Both answerers on the SAME questions -- the ones this VLM answered -- under the SAME
    weights, so one drawn index carries all three numbers and nothing can be resampled
    away from its partner.
    """
    agg  = fold(lists, dataset, credit)
    qids = list(agg)
    return (np.array([credit[q]['agg_credit'] for q in qids]),
            np.array([agg[q][1] / agg[q][0]   for q in qids]),
            np.array([agg[q][0]               for q in qids]))


def questions(data):
    """The sample scipy resamples: one index per question of that dataset."""
    return np.arange(len(data[0]))


def ci_accuracy(data, n_resamples=RESAMPLES):
    """BCa interval for one dataset's senate-weighted accuracy."""
    y, w = data

    def accuracy(i):
        i = i.astype(int)
        return weighted_mean(y[i], w[i])

    res = bootstrap((questions(data),), accuracy, vectorized=False,
                    n_resamples=n_resamples, confidence_level=LEVEL,
                    method='BCa', random_state=SEED)
    return res.confidence_interval.low, res.confidence_interval.high


def ci_difference(data_h, data_a, n_resamples=RESAMPLES):
    """BCa interval for AIGen minus HumanGen, each dataset resampled independently."""
    (yh, wh), (ya, wa) = data_h, data_a

    def difference(ia, ih):
        ia, ih = ia.astype(int), ih.astype(int)
        return weighted_mean(ya[ia], wa[ia]) - weighted_mean(yh[ih], wh[ih])

    res = bootstrap((questions(data_a), questions(data_h)), difference,
                    paired=False, vectorized=False, n_resamples=n_resamples,
                    confidence_level=LEVEL, method='BCa', random_state=SEED)
    return res.confidence_interval.low, res.confidence_interval.high


def ci_paired(data, n_resamples=RESAMPLES):
    """BCa interval for VLM minus humans on one dataset -- the paired bootstrap.

    One index vector looks up both answerers, so a drawn question contributes its VLM
    credit, its human credit and its weight together.
    """
    y_vlm, y_hum, w = data
    d = y_vlm - y_hum        # weights are shared, so mean(d) == mean(vlm) - mean(hum)

    def gap(i):
        i = i.astype(int)
        return weighted_mean(d[i], w[i])

    res = bootstrap((questions(data),), gap, vectorized=False,
                    n_resamples=n_resamples, confidence_level=LEVEL,
                    method='BCa', random_state=SEED)
    return res.confidence_interval.low, res.confidence_interval.high


def ci_did(data_h, data_a, n_resamples=RESAMPLES, level=LEVEL):
    """Two-sided BCa interval for the AIGen gap minus the HumanGen gap.

    Paired within a dataset (one draw serves both answerers), independent between them
    (the two datasets share no images).

    `level` is here so one row can be re-run at several confidence levels; everything
    else -- statistic, resampling, seed -- is held identical, so two levels differ only in
    which percentiles are read off the same bootstrap distribution.
    """
    dh, wh = data_h[0] - data_h[1], data_h[2]
    da, wa = data_a[0] - data_a[1], data_a[2]

    def did(ia, ih):
        ia, ih = ia.astype(int), ih.astype(int)
        return weighted_mean(da[ia], wa[ia]) - weighted_mean(dh[ih], wh[ih])

    res = bootstrap((questions(data_a), questions(data_h)), did, paired=False,
                    vectorized=False, n_resamples=n_resamples,
                    confidence_level=level, method='BCa', random_state=SEED)
    return res.confidence_interval.low, res.confidence_interval.high


def report_level_scan(lists, subjects, n_resamples):
    """SCAN_ROW's difference of gaps, re-run at a ladder of two-sided levels.

    A two-sided interval at level L excludes zero exactly when the two-sided p-value is
    below 1 - L. So walking L down from LEVEL and watching where the lower bound crosses
    zero brackets p, without computing a p-value directly -- which a bootstrap interval
    does not hand you. The reported bracket is what to quote to a reviewer who asks.

    Every level reuses the same statistic, the same resampling scheme and the same seed,
    so the ladder is one bootstrap distribution read at different percentiles, not several
    different analyses. The table's own cells are untouched and stay at LEVEL.
    """
    hit = [(l, c) for l, c in subjects if l == SCAN_ROW and c is not None]
    if not hit:
        print(f'\nno {SCAN_ROW} row in this run: no level scan')
        return
    label, credit = hit[0]

    g   = {ds: paired_data(lists, ds, credit) for ds in DATASETS}
    did = 100 * (weighted_mean(g['AIGen'][0] - g['AIGen'][1], g['AIGen'][2])
                 - weighted_mean(g['HumanGen'][0] - g['HumanGen'][1], g['HumanGen'][2]))

    print(f'\n=== two-sided level scan, {label} only ===')
    print(f'(AIGen(VLM) - HumanGen(VLM)) - (AIGen(Humans) - HumanGen(Humans)) '
          f'= {did:+.{PREC}f}')
    print(f'{"level":>7}{"alpha":>8}{"two-sided interval":>26}{"0 excluded":>12}')

    excluded = []
    for level in sorted(set(SCAN_LEVELS) | {LEVEL}):
        lo, hi = ci_did(g['HumanGen'], g['AIGen'], n_resamples, level=level)
        ok = lo > 0
        excluded.append((level, ok))
        tag = '  (table)' if level == LEVEL else ''
        print(f'{level:>7.{SCAN_LPREC}f}{1 - level:>8.{SCAN_LPREC}f}'
              f'{f"[{100 * lo:+.{SCAN_PREC}f}, {100 * hi:+.{SCAN_PREC}f}]":>26}'
              f'{"YES" if ok else "no":>12}{tag}')

    yes = [l for l, ok in excluded if ok]
    no  = [l for l, ok in excluded if not ok]
    yes, no = max(yes, default=None), min(no, default=None)
    if yes is not None and no is not None:
        print(f'  zero is excluded at level {yes:.{SCAN_LPREC}f} and not at '
              f'{no:.{SCAN_LPREC}f}, so the two-sided p-value is between '
              f'{1 - no:.{SCAN_LPREC}f} and {1 - yes:.{SCAN_LPREC}f}')
        print(f'  midpoint p ~ {(2 - yes - no) / 2:.{SCAN_LPREC}f}, but the seed-to-seed '
              f'wobble on a BCa endpoint is worth about +/-0.01 of that, so quote one '
              f'decimal')
    elif yes is not None:
        print(f'  zero is excluded at every level scanned, so p < {1 - yes:.{SCAN_LPREC}f}'
              f'; scan higher levels to pin it down')
    else:
        print(f'  zero is inside at every level scanned, so p > {1 - no:.{SCAN_LPREC}f}'
              f'; scan lower levels to pin it down')


def missing_count(lists, dataset, credit):
    return sum(1 for p in lists for qid, _ in lists[p][dataset] if qid not in credit)


def main():
    n_resamples = RESAMPLES
    if '--resamples' in sys.argv:
        n_resamples = int(sys.argv[sys.argv.index('--resamples') + 1])
    ci_on = '--no-ci' not in sys.argv      # point estimates only, for a quick look

    lists  = pap.participant_lists()
    models = [m for m in run_models() if m in pap.BOXED_MODELS]
    print(f'{len(lists)} participants | {len(models)} VLMs'
          + (f' | {n_resamples} resamples, BCa' if ci_on else ''))

    subjects = [(DISPLAY.get(m, m), load_level(m, 'L3')) for m in models]
    subjects.append(('Humans', None))

    # a paired gap rescores the humans on that VLM's answered questions, so where a VLM
    # answered everything the human half must come back as the Humans row itself
    human_point = {ds: weighted_mean(*question_data(lists, ds, None)) for ds in DATASETS}

    rows, missing = [], {}
    for label, credit in subjects:
        data, point, cells = {}, {}, []
        for ds in DATASETS:
            data[ds] = question_data(lists, ds, credit)

            # the fold to questions must reproduce senate() exactly, or the weights are
            # wrong; checked rather than assumed, for every cell of the table
            if credit is None:
                want, _ = pap.senate(lists, ds, None, lambda qid, c: c)
            else:
                score = lambda qid, c, cr=credit: (cr[qid]['agg_credit']
                                                   if qid in cr else None)
                want, _ = pap.senate(lists, ds, None, score)
                missing[label] = missing.get(label, 0) + missing_count(lists, ds, credit)
            got = weighted_mean(*data[ds])
            assert abs(got - want) < 1e-12, f'{label} {ds}: {got} != senate {want}'

            point[ds] = got
            ci = ci_accuracy(data[ds], n_resamples) if ci_on else None
            cells.append((100 * got, None if ci is None else (100 * ci[0], 100 * ci[1])))

        # once a question's human responses are averaged into one value, the human row has
        # the same shape as a VLM's and takes the same two-sample difference
        delta = point['AIGen'] - point['HumanGen']
        ci = (ci_difference(data['HumanGen'], data['AIGen'], n_resamples)
              if ci_on else None)
        # held aside: this column is printed next to last, after the paired gaps
        diff_cell = (100 * delta,
                     None if ci is None else (100 * ci[0], 100 * ci[1]))

        # the paired columns: this VLM against the human subjects on shared questions.
        # The Humans row has no one to compare with, so those cells are blank there.
        if credit is None:
            cells += [None] * len(GAP_ORDER) + [diff_cell, None]
        else:
            gaps = {}
            for ds in GAP_ORDER:
                gaps[ds] = paired_data(lists, ds, credit)
                y_vlm, y_hum, w = gaps[ds]

                # the VLM half of a paired gap is that VLM's own column, exactly, and the
                # human half is the Humans row wherever nothing was dropped
                assert abs(weighted_mean(y_vlm, w) - point[ds]) < 1e-12, \
                    f'{label} {ds}: paired VLM half {weighted_mean(y_vlm, w)} ' \
                    f'!= column {point[ds]}'
                if missing_count(lists, ds, credit) == 0:
                    assert abs(weighted_mean(y_hum, w) - human_point[ds]) < 1e-12, \
                        f'{label} {ds}: paired human half {weighted_mean(y_hum, w)} ' \
                        f'!= Humans row {human_point[ds]}'

                gap = weighted_mean(y_vlm - y_hum, w)
                ci  = ci_paired(gaps[ds], n_resamples) if ci_on else None
                cells.append((100 * gap,
                              None if ci is None else (100 * ci[0], 100 * ci[1])))

            did = (weighted_mean(gaps['AIGen'][0] - gaps['AIGen'][1], gaps['AIGen'][2])
                   - weighted_mean(gaps['HumanGen'][0] - gaps['HumanGen'][1],
                                   gaps['HumanGen'][2]))
            ci = (ci_did(gaps['HumanGen'], gaps['AIGen'], n_resamples)
                  if ci_on else None)
            cells += [diff_cell,
                      (100 * did,
                       None if ci is None else (100 * ci[0], 100 * ci[1]))]
        rows.append((label, cells))

    def render(cells, style):
        out = [fmt_cell(v, ci, PREC, style) for v, ci in cells[:len(DATASETS)]]
        return out + ['-' if c is None else fmt_cell(c[0], c[1], PREC, style, sign=True)
                      for c in cells[len(DATASETS):]]

    print_grid(f'Senate-weighted L3 accuracy (%)'
               + (f' with {100 * LEVEL:.0f}% BCa intervals' if ci_on else ''),
               ['', *ACC_HEAD, *CMP_HEAD],
               [[label] + render(cells, 'console') for label, cells in rows],
               double_before=len(rows) - 1)
    if missing:
        print('questions with no prediction: '
              + ', '.join(f'{k} ({v})' for k, v in missing.items() if v))
    print('a question is one observation: the human row averages its responses into one '
          'senate-weighted value first, so these intervals resample questions and hold '
          f'the roster of {len(lists)} participants fixed')
    print('the four comparison columns are PAIRED -- one draw of questions scores both '
          'the VLM and the humans, on the questions that VLM answered -- so a positive '
          'entry in the last column means a steeper dropoff than the humans\'')
    print(f'written as two tables: {os.path.basename(OUT_ACC)} is the first '
          f'{len(ACC_HEAD)} columns, {os.path.basename(OUT_CMP)} the other '
          f'{len(CMP_HEAD)}, because six columns of stacked cells overrun a page')
    if ci_on:
        report_level_scan(lists, subjects, n_resamples)

    # one body per table: the same rendered cells, sliced. The Humans row is bold in
    # both, and carries '-' wherever it has no counterpart to be compared with.
    tex_cells = [(label, render(cells, 'tex')) for label, cells in rows]

    def tex_body(where):
        body = []
        for i, (label, vals) in enumerate(tex_cells):
            picked = vals[where]
            if i == len(tex_cells) - 1:                  # the human row
                body.append([rf'\textbf{{{label}}}']
                            + [rf'\textbf{{{v}}}' for v in picked])
            else:
                body.append([label] + picked)
        return body

    senate_note = ('Senate-weighted L3 accuracy (\\%): each human-study participant\'s own '
                   'question list is scored, and those scores are averaged uniformly over '
                   'participants, so every participant counts equally. The human row '
                   'scores the participants themselves on the same lists.')
    boot_note = ((f' Brackets are {100 * LEVEL:.0f}\\% BCa bootstrap intervals from '
                  f'{n_resamples} resamples (\\texttt{{scipy.stats.bootstrap}}): questions '
                  f'are drawn uniformly with replacement, each carrying its own weight.')
                 if ci_on else '')
    human_note = (' In the human row a question\'s value is the senate-weighted mean '
                  'credit of the participants who answered it, averaged before '
                  'resampling, so that row is one observation per question like the '
                  'others; its intervals are conditional on this set of participants and '
                  'generalize over questions only.' if ci_on else '')

    write_latex(OUT_ACC, ['Subject', *ACC_TEX], tex_body(ACC_SLICE),
                caption=senate_note + boot_note + human_note,
                label='tab:senate-accuracy',
                col_spec='l' + 'c' * len(ACC_TEX))

    write_latex(OUT_CMP, ['Subject', *CMP_TEX], tex_body(CMP_SLICE),
                caption=('Each VLM against the human subjects, on the same questions, and '
                         'the dropoff from AIGen to HumanGen. Accuracies are senate '
                         'weighted as in Table~\\ref{tab:senate-accuracy}. The first two '
                         'columns are a VLM minus the human subjects on one dataset; '
                         '\\emph{Dropoff} is that answerer\'s own AIGen minus HumanGen; '
                         '\\emph{Dropoff Difference} is the VLM\'s dropoff minus the human '
                         'subjects\', so a positive value means the VLM loses more '
                         'accuracy going from AIGen to HumanGen than the people do.'
                         + ((' The comparison columns use the PAIRED bootstrap: the '
                             'questions are drawn once and both answerers are scored on '
                             'that draw, which cancels each question\'s own difficulty '
                             'inside the difference. A comparison is taken over the '
                             'questions that VLM answered, with the humans rescored on '
                             'the same set and the same weights. Dropoff Difference pairs '
                             'within a dataset and resamples the two datasets -- which '
                             'share no images -- independently.') if ci_on else
                            ' A comparison is taken over the questions that VLM answered.')
                         + ' The Humans row has no counterpart to be compared with, so '
                           'only its own dropoff is shown.'),
                label='tab:senate-comparison',
                col_spec='l' + 'c' * len(CMP_TEX))


if __name__ == '__main__':
    main()
