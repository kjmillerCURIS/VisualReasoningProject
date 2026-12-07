#!/usr/bin/env python3
"""
rephrased_senate_table.py

Does rewording a HumanGen question change what the VLMs get right?

One row per VLM, three columns: senate-weighted L3 accuracy on HumanGen, the same on
HumanGenRephrasedWithAI (Gemini 2.5 Pro's restatement of the same questions, written from
the question/options/answer alone), and the change.

APPLES TO APPLES
    The two question sets are the same questions in different words, so the comparison is
    only meaningful on the questions present in BOTH, for THAT VLM:

      * questions with no rephrasing on disk are out of the rephrased set to begin with
      * questions whose rephrasing changed the meaning are excluded by
        HumanGenRephrasedWithAI/meaning_changed.txt, which data_utils' loader reads -- so
        inference never ran on them and no results file contains them
      * a question either side failed to answer is dropped from both sides of that row

    What survives is mapped back to its HumanGen original (strip the -AIRephrased suffix)
    and the HumanGen column is restricted to exactly that set. So every row's two
    accuracies are over one question set under one weight vector, and the delta is a
    weighted mean of per-question differences -- which is what makes the paired bootstrap
    below legitimate. n is printed per row, because it can differ between rows.

SENATE WEIGHTING
    As everywhere else in the paper: score each human-study participant's own question
    list, then average those scores uniformly over participants. Folded to questions,

        w(q) = sum over views of 1 / (n_participants * n_responses_by_that_viewer)

    restricted to the kept set -- which shrinks a participant's n and reweights the rest,
    exactly as make_paired_accuracy_plots.senate() does when a prediction is missing. The
    fold is asserted against senate() on every row. Note that senate weighting is defined
    by the human study, so a HumanGen question nobody was asked carries no weight and
    drops out; the rephrased set inherits the same restriction, since it is keyed by the
    original ids.

INTERVALS
    The delta is a PAIRED comparison -- the same question in two wordings -- so the
    bootstrap resamples questions ONCE and scores both wordings on the same resample,
    keeping the covariance term of Var(A - B) that an independent resample would throw
    away. Each accuracy column also gets its own BCa interval, for reference. 95%, BCa,
    10000 resamples, fixed seed.

WATCHING A RUN COME IN
    --watch polls the results directory and reprints the table whenever another VLM
    finishes, so partial results are visible while the inference is still going. A row is
    marked (partial) while that VLM has fewer answers than the rephrased set has
    questions. Intervals are skipped on partial rows -- they would be intervals on a
    different question set every poll -- unless --no-ci turns them off everywhere.

Run:
    /opt/miniconda3/envs/ai2thor3/bin/python3 rephrased_senate_table.py
    /opt/miniconda3/envs/ai2thor3/bin/python3 rephrased_senate_table.py --watch
"""

import os, sys, json, time, argparse

import numpy as np
from scipy.stats import bootstrap

import make_paired_accuracy_plots as pap
from analyze_reasoning_paths import (DISPLAY, RESULTS_BASE, load_level, run_models,
                                     safe_name, _load_jsonl_dedup, print_grid,
                                     write_latex, fmt_cell)
from senate_accuracy_ci_table import fold, weighted_mean
import data_utils as du

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
REBUTTAL_DIR = os.path.join(SCRIPT_DIR, 'rebuttal_assets')
OUT_TEX      = os.path.join(REBUTTAL_DIR, 'rephrased_senate_table.tex')

REPHRASED_SOURCE = 'HumanGenRephrasedWithAI'
SUFFIX           = '-' + du.REPHRASED_SUFFIX

# n is not a column: every row's question count is reported in prose instead (one
# sentence when the rows agree, a range when they do not), since a column that reads 54
# eight times down costs width and says nothing.
COL_HEAD  = ['HumanGen', 'Rephrased', 'Rephrased\n- HumanGen']
COL_TEX   = ['HumanGen', 'Rephrased',
             r'\shortstack{Rephrased\\$-$ HumanGen}']

RESAMPLES  = 10000
LEVEL      = 0.95
SEED       = 20261111
PREC       = 1
POLL_SECS  = 20


# ── Loading ────────────────────────────────────────────────────────────────────

def rephrased_dir():
    return os.path.join(RESULTS_BASE, REPHRASED_SOURCE, 'L3', 'full_results')


def load_rephrased(model_id):
    """{rephrased example_id: row} for one VLM; {} before that VLM has run."""
    return _load_jsonl_dedup(os.path.join(rephrased_dir(),
                                          f'{safe_name(model_id)}.jsonl'))


def kept_originals():
    """HumanGen l3 ids whose rephrasing is on disk and not excluded by hand."""
    _, _, l3_to_question, _, _ = du.load_HumanGenRephrasedWithAI_data(verbose=False)
    return {q[:-len(SUFFIX)] for q in l3_to_question}


# ── One row ────────────────────────────────────────────────────────────────────

def row_data(lists, kept, credit_hg, credit_rp):
    """(hg credit, rephrased credit, weight) per question, over the shared question set.

    Both wordings on the SAME questions under the SAME weights, so one drawn index
    carries all three numbers and the delta is a weighted mean of differences.
    """
    both = {q for q in kept
            if q in credit_hg and (q + SUFFIX) in credit_rp}
    agg  = fold(lists, 'HumanGen', both)
    qids = list(agg)
    return (np.array([credit_hg[q]['agg_credit']            for q in qids]),
            np.array([credit_rp[q + SUFFIX]['agg_credit']   for q in qids]),
            np.array([agg[q][0]                             for q in qids]),
            qids)


def questions(n):
    return np.arange(n)


def ci_one(y, w, n_resamples):
    def acc(i):
        i = i.astype(int)
        return weighted_mean(y[i], w[i])
    res = bootstrap((questions(len(y)),), acc, vectorized=False,
                    n_resamples=n_resamples, confidence_level=LEVEL,
                    method='BCa', random_state=SEED)
    return res.confidence_interval.low, res.confidence_interval.high


def ci_delta(y_hg, y_rp, w, n_resamples):
    """Paired bootstrap: one draw of questions scores both wordings."""
    d = y_rp - y_hg          # weights shared, so mean(d) == mean(rp) - mean(hg)

    def delta(i):
        i = i.astype(int)
        return weighted_mean(d[i], w[i])
    res = bootstrap((questions(len(d)),), delta, vectorized=False,
                    n_resamples=n_resamples, confidence_level=LEVEL,
                    method='BCa', random_state=SEED)
    return res.confidence_interval.low, res.confidence_interval.high


def build_rows(lists, kept, models, credits_hg, ci_on, n_resamples, n_total):
    """[(label, cells, n, partial), ...] for the VLMs that have any rephrased results."""
    rows = []
    for m in models:
        credit_rp = load_rephrased(m)
        if not credit_rp:
            continue                       # this VLM has not started yet
        credit_hg = credits_hg[m]
        y_hg, y_rp, w, qids = row_data(lists, kept, credit_hg, credit_rp)
        if len(qids) == 0:
            continue

        # the fold to questions must reproduce senate() exactly, or the weights are wrong
        both  = set(qids)
        score = lambda qid, c, cr=credit_hg: (cr[qid]['agg_credit'] if qid in cr else None)
        want, _ = pap.senate(lists, 'HumanGen', both, score)
        got     = weighted_mean(y_hg, w)
        assert abs(got - want) < 1e-12, f'{m}: {got} != senate {want}'

        acc_hg  = got
        acc_rp  = weighted_mean(y_rp, w)
        # len(credit_rp) counts every answered rephrasing; len(qids) is the senate-weighted
        # subset (a question nobody in the human study saw carries no weight)
        partial = len(credit_rp) < n_total
        with_ci = ci_on and not partial

        cells = [(100 * acc_hg, (tuple(100 * c for c in ci_one(y_hg, w, n_resamples))
                                 if with_ci else None)),
                 (100 * acc_rp, (tuple(100 * c for c in ci_one(y_rp, w, n_resamples))
                                 if with_ci else None)),
                 (100 * (acc_rp - acc_hg),
                  (tuple(100 * c for c in ci_delta(y_hg, y_rp, w, n_resamples))
                   if with_ci else None))]
        rows.append((DISPLAY.get(m, m), cells, len(qids), partial,
                     len(credit_rp)))
    return rows


# ── Rendering ──────────────────────────────────────────────────────────────────

def n_sentence(rows, kept, style):
    """How many questions each row rests on, in prose -- the dropped n column.

    A kept rephrasing leaves a row either because that VLM answered neither wording or
    because no human-study participant was ever asked it (senate weight zero). Those
    losses are usually the same for every VLM, in which case one number says it; when a
    VLM is missing predictions of its own the rows disagree and the range is reported.
    """
    ns = sorted({n for _, _, n, _, _ in rows})
    dash = '--' if style == 'tex' else '-'
    tail = (f'of the {len(kept)} kept rephrasings, a question is dropped from a row if '
            f'that VLM answered neither wording or if no human-study participant was '
            f'asked it')
    if len(ns) == 1:
        return f'Every row rests on {ns[0]} questions {dash} {tail}.'
    return (f'Rows rest on {ns[0]}{dash}{ns[-1]} questions {dash} {tail}.')


def render(cells, style):
    out = [fmt_cell(v, ci, PREC, style) for v, ci in cells[:2]]
    v, ci = cells[2]
    return out + [fmt_cell(v, ci, PREC, style, sign=True)]


def show(rows, lists, kept, n_total, ci_on, n_resamples, done):
    title = (f'Senate-weighted L3 accuracy (%): HumanGen vs. its AI rephrasing '
             f'({len(kept)} questions rephrased and kept')
    title += ')' if done else f', {len(rows)}/{n_total_models} VLMs in)'
    grid = [[label] + render(cells, 'console')
            for label, cells, n, partial, n_ans in rows]
    print_grid(title, ['VLM', *COL_HEAD], grid)
    for label, cells, n, partial, n_ans in rows:
        if partial:
            print(f'  {label}: {n_ans}/{n_total} rephrased questions answered so far '
                  '-- row will change, no intervals until it finishes')
    print(n_sentence(rows, kept, style='console'))
    if ci_on:
        print(f'the delta column is a PAIRED bootstrap -- one draw of questions scores '
              f'both wordings -- at {100 * LEVEL:.0f}% BCa, {n_resamples} resamples')


def write_tex(rows, kept, n_total, ci_on, n_resamples):
    body = [[label] + render(cells, 'tex')
            for label, cells, n, partial, n_ans in rows]
    caption = (
        'Senate-weighted L3 accuracy (\\%) on HumanGen and on an AI rephrasing of the '
        'same questions. Gemini 2.5 Pro restated each HumanGen L3 question from the '
        'question, its two options and the answer key alone -- no image, no caption, no '
        'author\'s reasoning -- and the rephrasings were then read by hand and the ones '
        'that changed the question\'s meaning discarded, leaving '
        f'{len(kept)} questions. Each row is scored on the questions that row answered '
        'in both wordings, under one senate weight vector, so the last column is a '
        'weighted mean of per-question differences. '
        + n_sentence(rows, kept, style='tex') + ' '
        'Accuracies are senate weighted as in Table~\\ref{tab:senate-accuracy}.')
    if ci_on:
        caption += (f' Brackets are {100 * LEVEL:.0f}\\% BCa bootstrap intervals from '
                    f'{n_resamples} resamples. The last column is a PAIRED bootstrap: '
                    'one draw of questions scores both wordings, so what makes a '
                    'question hard cancels inside the difference instead of being '
                    'resampled into it.')
    write_latex(OUT_TEX, ['VLM', *COL_TEX], body, caption=caption,
                label='tab:rephrased-senate', col_spec='l' + 'c' * len(COL_TEX))


# ── Main ───────────────────────────────────────────────────────────────────────

def counts_signature(models):
    """What has landed on disk, so --watch can tell when something changed."""
    return tuple(len(load_rephrased(m)) for m in models)


def main():
    global n_total_models
    ap = argparse.ArgumentParser()
    ap.add_argument('--watch', action='store_true',
                    help='poll and reprint as each VLM finishes')
    ap.add_argument('--no-ci', action='store_true', help='point estimates only')
    ap.add_argument('--resamples', type=int, default=RESAMPLES)
    ap.add_argument('--poll', type=float, default=POLL_SECS)
    ap.add_argument('--no-tex', action='store_true', help='console only')
    ap.add_argument('--tex-partial', action='store_true',
                    help='write the .tex even while VLMs are still running')
    args = ap.parse_args()
    ci_on = not args.no_ci

    lists   = pap.participant_lists()
    kept    = kept_originals()
    models  = [m for m in run_models() if m in pap.BOXED_MODELS]
    n_total_models = len(models)
    n_total = len(kept)

    print(f'{len(lists)} participants | {n_total_models} VLMs | '
          f'{n_total} rephrased questions kept')
    excluded = du.load_HumanGenRephrasedWithAI_exclusions()
    if excluded:
        print(f'excluded by {os.path.basename(du.HUMANGEN_REPHRASED_EXCLUDE_PATH)}: '
              + ', '.join(sorted(q[:-len(SUFFIX)] for q in excluded)))

    credits_hg = {m: load_level(m, 'L3') for m in models}

    last = None
    while True:
        sig = counts_signature(models)
        if sig != last:
            last = sig
            rows = build_rows(lists, kept, models, credits_hg, ci_on,
                              args.resamples, n_total)
            done = len(rows) == n_total_models and all(not r[3] for r in rows)
            if rows:
                print()
                show(rows, lists, kept, n_total, ci_on, args.resamples, done)
                # a partial table is fine to look at but not to \input, so the .tex
                # is only written once every VLM has finished (--tex-partial overrides)
                if not args.no_tex and (done or args.tex_partial):
                    write_tex(rows, kept, n_total, ci_on, args.resamples)
                elif not args.no_tex:
                    print(f'not writing {os.path.basename(OUT_TEX)} yet -- '
                          'partial results (pass --tex-partial to write anyway)')
            else:
                print('no rephrased results on disk yet '
                      f'({rephrased_dir()})')
            if done:
                print('\nall VLMs finished')
                break
        if not args.watch:
            break
        time.sleep(args.poll)


if __name__ == '__main__':
    main()
