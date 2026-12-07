#!/usr/bin/env python3
"""
analyze_reasoning_paths.py

Two analyses of how reasoning-path structure relates to correctness.

TABLE 1 (reasoning_path_correlations.tex)
    Rows: every VLM the universal inference script runs with --no-moonshot.
    Cols: weighted Pearson of each path variable against that VLM's agg_credit.
    Sample: the questions annotated AND answered (non-ERROR) AND S-probe-judged by EVERY
            VLM, so all rows are computed on an identical question set.

TABLE 2 (reasoning_path_slopes.tex)
    Rows: every VLM, plus a HUMAN row.
    Cols: slope of a weighted simple linear regression (with intercept, no regularization)
          predicting correctness from each path variable, one variable at a time.
    Sample: table-1 sample further intersected with questions having >=1 human response.
    Slopes are comparable between humans and VLMs (both y's are P(correct)); correlations
    would not be, since the 1-response human estimate is noisier than a 4-trial VLM estimate.

WEIGHTING (both tables)
    w(q) = 1 / (n_images_in_dataset * n_L3s_on_that_image)
    -> every image counts equally within its dataset, and each dataset totals 1.0.
    For the HUMAN row each response is additionally divided by that question's response
    count, so every L3 carries equal weight no matter how many people answered it.
    Duplicate (participant, question) human responses are treated as independent samples.

CONFIDENCE INTERVALS (on by default; --no-boot for point estimates only)
    Every cell carries a 95% BCa bootstrap interval. Questions are drawn uniformly with
    replacement, each keeping its original weight, and the weighted statistic is
    recomputed on the resample -- the scheme scipy.stats.bootstrap((x, y, w), metric,
    paired=True) implements, evaluated in closed form so that every cell can be done.
    See bootstrap_ci() and the comment block above it.

Run:
    conda run -n ai2thor3 python3 analyze_reasoning_paths.py
"""

import os, sys, json, csv, math, argparse
from collections import defaultdict, namedtuple

import numpy as np
from scipy.stats import rankdata

import ci_utils
from universal_vlm_inference_pipeline import MODELS, SKIP_MODELS

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
RESULTS_BASE = os.path.join(SCRIPT_DIR, 'UniversalVLMInferenceResults')
ANN_PATH     = os.path.join(SCRIPT_DIR, 'AnnotationWebUIFull', 'annotations.json')
HUMAN_CSV    = os.path.join(SCRIPT_DIR, 'HumanStudyResults', 'r1_human_response_records.csv')
# The .tex tables go to rebuttal_assets/, alongside the other tables written for the
# rebuttal. The plots still go to reasoning_path_plots/.
REBUTTAL_DIR = os.path.join(SCRIPT_DIR, 'rebuttal_assets')
OUT_CORR     = os.path.join(REBUTTAL_DIR, 'reasoning_path_correlations.tex')
OUT_SLOPE    = os.path.join(REBUTTAL_DIR, 'reasoning_path_slopes.tex')
OUT_HEADLINE = os.path.join(REBUTTAL_DIR, 'reasoning_path_correlations_headline.tex')

MOONSHOT = 'moonshotai.kimi-k2.5'

# Models deliberately kept out of these tables for now. Remove an entry to include it
# (note: a model with no list-obs / list-obs-eval results will shrink the common sample).
EXCLUDE_MODELS = set()
EXPLICIT_WEIGHT = {'EVERYTHING': 1/3, 'SOME_THINGS': 2/3, 'NOTHING': 3/3}

# An AUX path shortens the effective reasoning path the way a parallel resistor lowers
# resistance: eff = (M * A') / (M + A'), i.e. half the harmonic mean of the main length M
# and the *discounted* aux length A' = A / ALPHA. ALPHA < 1 lengthens the aux path, making
# it count for less than the main path (asymmetric roles). No aux path => A = infinity =>
# eff = M exactly.
ALPHA = 0.3

DISPLAY = {
    'gemini-2.5-pro':                                'Gemini 2.5 Pro',
    'gemini-3.1-pro-preview':                        'Gemini 3.1 Pro',
    'gemini-3.7-flash':                              'Gemini 3.7 Flash',
    'gemini-robotics-er-2-preview':                  'Gemini Robotics ER2',
    'claude-opus-4-8':                               'Claude Opus 4.8',
    'us.anthropic.claude-sonnet-4-5-20250929-v1:0':  'Claude Sonnet 4.5',
    'us.anthropic.claude-haiku-4-5-20251001-v1:0':   'Claude Haiku 4.5',
    'qwen.qwen3-vl-235b-a22b':                       'Qwen3-VL 235B',
    'google.gemma-3-4b-it':                          'Gemma-3 4B',
    'google.gemma-3-12b-it':                         'Gemma-3 12B',
    'google.gemma-3-27b-it':                         'Gemma-3 27B',
    'us.meta.llama3-2-11b-instruct-v1:0':            'Llama3.2 11B',
    'us.meta.llama4-scout-17b-instruct-v1:0':        'Llama4 Scout',
    'us.meta.llama4-maverick-17b-instruct-v1:0':     'Llama4 Maverick',
    'gpt-6-astra':                                   'GPT-6 Astra',
}

# Table row order: Gemma, Llama, Qwen, Claude, Gemini.
ROW_ORDER = [
    'google.gemma-3-4b-it',
    'google.gemma-3-12b-it',
    'google.gemma-3-27b-it',
    'us.meta.llama3-2-11b-instruct-v1:0',
    'us.meta.llama4-scout-17b-instruct-v1:0',
    'us.meta.llama4-maverick-17b-instruct-v1:0',
    'qwen.qwen3-vl-235b-a22b',
    'us.anthropic.claude-haiku-4-5-20251001-v1:0',
    'us.anthropic.claude-sonnet-4-5-20250929-v1:0',
    'claude-opus-4-8',
    'gemini-2.5-pro',
    'gemini-3.1-pro-preview',
    'gemini-robotics-er-2-preview',
    'gemini-3.7-flash',
    'gpt-6-astra',
]

# A compact headline version of table 1: Pearson only, the stronger models only, and
# without the aux-path column. Drawn from the same sample as the full tables, so every
# cell matches the corresponding cell there exactly.
HEADLINE_MODELS = [
    'qwen.qwen3-vl-235b-a22b',
    'us.anthropic.claude-sonnet-4-5-20250929-v1:0',
    'claude-opus-4-8',
    'gemini-2.5-pro',
    'gemini-3.1-pro-preview',
    'gemini-robotics-er-2-preview',
    'gemini-3.7-flash',
    'gpt-6-astra',
]

Sample = namedtuple('Sample', 'x y w')

# Table 1 is emitted once per correlation statistic



# ── Weighted metrics — all have signature fn(x, y, w) -> float ───────────────────

def effective_length(main, aux, alpha=None):
    """Parallel-resistor combination of a main and an (ALPHA-discounted) aux path length.

    aux=None (or 0, or inf) means there is no usable alternative route, so `main` is
    returned unchanged. Properties: eff -> main as aux -> inf; eff < min(main, aux/alpha)
    whenever both are finite and positive.
    """
    alpha = ALPHA if alpha is None else alpha
    main = float(main)
    # aux length 0 means there is no usable alternative route under this metric, i.e.
    # INFINITE resistance -- the same as having no aux path -- not a zero-resistance short.
    if aux is None or math.isinf(aux) or float(aux) == 0.0:
        return main
    a_disc = float(aux) / alpha
    return main * a_disc / (main + a_disc) if (main + a_disc) > 0 else 0.0


# These are ci_utils' statistics in this module's (x, y, w) calling convention. There is
# deliberately ONE implementation of each: a bootstrap interval is centred on the point
# estimate, and computing the two by different summation orders left them a float apart,
# which was enough to move a BCa endpoint by 0.001 through the bias correction.

def _pairs(x, y):
    return np.column_stack([np.asarray(x, float), np.asarray(y, float)])

def weighted_pearson(x, y, w):
    return ci_utils.weighted_pearson(_pairs(x, y), w)

def weighted_spearman(x, y, w):
    """Weighted Pearson on the rank-transformed variables. Cannot be bootstrapped."""
    return weighted_pearson(rankdata(x), rankdata(y), w)

def weighted_slope(x, y, w):
    """Slope of weighted OLS y ~ a + b*x (intercept fitted, no regularization)."""
    return ci_utils.weighted_slope(_pairs(x, y), w)


# Table 1 is emitted once per correlation statistic. Spearman has been dropped: it was
# not being used, and its rank transform is the one statistic here that cannot be
# bootstrapped under the scheme above (the ranks change on every resample). Add it back
# here to get the point-estimate table again -- but --no-boot would then be required.
CORR_STATS = [('pearson', weighted_pearson)]


# ── Bootstrap confidence intervals ──────────────────────────────────────────────
#
# The machinery lives in ci_utils; this module only says what a Sample means in its
# terms. An item is one question, carrying (x, y) and its design weight, and the
# resampling scheme is the one the tables are built on:
#
#     draw QUESTIONS uniformly with replacement, each keeping its original weight,
#     then recompute the weighted statistic on the resample
#
# --boot-cluster image resamples IMAGES instead, keeping the several L3 questions
# written on one image together. That is the wider, more conservative interval, since
# those questions share a scene (and, for the human row, the people who answered them).
#
# ONLY weighted_pearson and weighted_slope can be bootstrapped. weighted_spearman
# cannot -- its rank transform is recomputed on each resample, which no weight
# multiplier can express -- which is one reason the Spearman tables were dropped.

BOOT_RESAMPLES = ci_utils.N_RESAMPLES
BOOT_LEVEL     = ci_utils.LEVEL
BOOT_CLUSTER   = 'question'       # 'question' or 'image'
BOOT_METHOD    = ci_utils.METHOD  # 'bca' or 'percentile'
BOOT_SEED      = ci_utils.SEED    # fixed, so reruns reproduce every interval exactly

Boot = namedtuple('Boot', 'resamples level cluster method seed')

# this module's metrics, in ci_utils' terms: an item is one question's (x, y)
_CI_METRIC = {weighted_pearson: ci_utils.weighted_pearson,
              weighted_slope:   ci_utils.weighted_slope}


def cluster_groups(qids, unit):
    """Resampling unit for a sample built in `qids` order (one row per question)."""
    return np.array([q if unit == 'question' else image_of(q) for q in qids])


def human_groups(qids, responses, unit):
    """Resampling unit for build_human_sample's rows: one row per human RESPONSE.

    Built in the same order build_human_sample uses, so the two line up; responses on
    one question always share a cluster, whichever unit is chosen.
    """
    by_q = defaultdict(list)
    for qid, credit in responses:
        if qid in qids:
            by_q[qid].append(credit)
    return np.array([q if unit == 'question' else image_of(q)
                     for q, cs in by_q.items() for _ in cs])


def bootstrap_ci(sample, metric, groups=None, n_resamples=BOOT_RESAMPLES,
                 confidence_level=BOOT_LEVEL, method=BOOT_METHOD, seed=BOOT_SEED):
    """(lo, hi) for `metric` on a Sample, via ci_utils."""
    if metric not in _CI_METRIC:
        raise ValueError(f'cannot bootstrap {getattr(metric, "__name__", metric)}')
    data = list(zip(zip(sample.x, sample.y), sample.w))
    return ci_utils.bootstrap_ci(data, _CI_METRIC[metric], groups=groups,
                                 n_resamples=n_resamples, method=method,
                                 confidence_level=confidence_level, seed=seed)


def cell_ci(sample, metric, groups, boot):
    return (None if boot is None else
            bootstrap_ci(sample, metric, groups=groups, n_resamples=boot.resamples,
                         confidence_level=boot.level, method=boot.method, seed=boot.seed))


def boot_note(boot):
    """The sentence appended to a caption when intervals are present."""
    if boot is None:
        return ''
    return ci_utils.note(level=boot.level, n_resamples=boot.resamples,
                         method=boot.method, unit=boot.cluster)


# ── Loading ──────────────────────────────────────────────────────────────────────

def run_models():
    """VLMs the inference script runs with --no-moonshot, in ROW_ORDER (table row order)."""
    models = [m[0] for m in MODELS
              if m[0] not in SKIP_MODELS and m[0] != MOONSHOT and m[0] not in EXCLUDE_MODELS]
    rank = {m: i for i, m in enumerate(ROW_ORDER)}
    return sorted(models, key=lambda m: (rank.get(m, len(ROW_ORDER)), m))

def safe_name(model_id):
    return model_id.split('/')[-1].replace(':', '_')

def _load_jsonl_dedup(path):
    """{example_id: row}, last occurrence wins, ERROR rows dropped."""
    if not os.path.exists(path):
        return {}
    rows = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                rows[r['example_id']] = r
    return {k: v for k, v in rows.items() if 'ERROR' not in v}

def load_level(model_id, level):
    out = {}
    for src in ('HumanGen', 'AIGen'):
        out.update(_load_jsonl_dedup(os.path.join(
            RESULTS_BASE, src, level, 'full_results', f'{safe_name(model_id)}.jsonl')))
    return out

def load_annotations():
    with open(ANN_PATH) as f:
        items = json.load(f).get('items', {})
    return {k: v['steps'] for k, v in items.items() if v.get('steps')}

def load_human_responses():
    """[(question_id, credit), ...] — duplicates kept as independent samples."""
    with open(HUMAN_CSV) as f:
        return [(r['question_id'], int(r['credit'])) for r in csv.DictReader(f)]


# ── Path variables from the annotation ───────────────────────────────────────────

def main_steps(steps):
    return [s for s in steps if (s.get('path_type') or 'MAIN_PATH') == 'MAIN_PATH']


def aux_steps(steps):
    return [s for s in steps if s.get('path_type') == 'AUX_PATH']

def annotation_vars(steps):
    m, x = main_steps(steps), aux_steps(steps)
    wt = lambda ss: float(sum(EXPLICIT_WEIGHT[s['explicit_in_question']] for s in ss))
    n_main, n_main_w = float(len(m)), wt(m)
    n_aux_w = wt(x) if x else None      # None => no aux path => effective == main
    return {
        'n_main':      n_main,
        'n_main_w':    n_main_w,
        'n_visual':    float(sum(s['description'].startswith('Visual: ')    for s in m)),
        'n_knowledge': float(sum(s['description'].startswith('Knowledge: ') for s in m)),
        'n_eff_w':     effective_length(n_main_w, n_aux_w),
    }

def visual_meta(steps):
    """(path_type, explicit) per Visual step, in the order the S-probe judged them."""
    return [((s.get('path_type') or 'MAIN_PATH'), s.get('explicit_in_question'))
            for s in steps if s['description'].startswith('Visual: ')]

def unattempted_vars(steps, eval_row):
    """Mean over non-ERROR trials of unattempted MAIN_PATH visual steps (count and
    explicitness-weighted).

    Deliberately MAIN-only: there is no sensible reading of an AUX path whose visual steps
    were all attempted, so AUX is used only by the annotation-based effective variables.
    """
    vmeta = visual_meta(steps)
    trials = [o for o in (eval_row or {}).get('outputs', [])
              if isinstance(o, dict) and 'attempted' in o]
    trials = [o for o in trials if len(o['attempted']) == len(vmeta)]
    if not trials:
        return None
    counts, wcounts = [], []
    for o in trials:
        c = wc = 0.0
        for (ptype, lvl), a in zip(vmeta, o['attempted']):
            if ptype == 'MAIN_PATH' and a == 'no':
                c += 1.0
                wc += EXPLICIT_WEIGHT.get(lvl, 0.0)
        counts.append(c); wcounts.append(wc)
    return {'n_unatt': float(np.mean(counts)), 'n_unatt_w': float(np.mean(wcounts))}


# ── Sample weights ───────────────────────────────────────────────────────────────

def dataset_of(qid):
    return qid.split('-')[0]

def image_of(qid):
    return qid.split('-')[2]

def question_weights(qids):
    """w(q) = 1/(n_images_in_dataset * n_L3s_on_image); each dataset totals 1.0."""
    per_image = defaultdict(int)
    images = defaultdict(set)
    for q in qids:
        ds, img = dataset_of(q), image_of(q)
        per_image[(ds, img)] += 1
        images[ds].add(img)
    return {q: 1.0 / (len(images[dataset_of(q)]) * per_image[(dataset_of(q), image_of(q))])
            for q in qids}


# ── Sample construction ──────────────────────────────────────────────────────────

VAR_ORDER   = ['n_main', 'n_main_w', 'n_eff_w', 'n_visual', 'n_knowledge',
               'n_unatt', 'n_unatt_w']
VAR_LABELS  = {           # LaTeX math, used in the .tex tables
    'n_main':      r'$L$',
    'n_main_w':    r'$L_w$',
    'n_visual':    r'$L_V$',
    'n_knowledge': r'$L_K$',
    'n_unatt':     r'$L^U$',
    'n_unatt_w':   r'$L_w^U$',
    'n_eff_w':     r'$L_w^{\mathrm{aux}}$',
}
CONSOLE_LABELS = {        # ASCII echoes of the same names, for terminal output
    'n_main':      'L',
    'n_main_w':    'L_w',
    'n_visual':    'L_V',
    'n_knowledge': 'L_K',
    'n_unatt':     'L^U',
    'n_unatt_w':   'L_w^U',
    'n_eff_w':     'L_w^aux',
}
# annotation-only vars (no S-probe), so they also apply to the human row
SLOPE_VARS = ['n_main', 'n_main_w', 'n_eff_w', 'n_visual', 'n_knowledge']

# Leading accuracy columns of table 1 (computed over ALL questions each VLM answered)
ACC_DATASETS = ['HumanGen', 'AIGen']
ACC_LABELS   = {'HumanGen': 'HumanGen acc.', 'AIGen': 'AIGen acc.'}

# Variables whose x is VLM-dependent (S-probe): no human line, x differs per model.
SPROBE_VARS = {'n_unatt', 'n_unatt_w'}

# The headline table drops the aux-path column.
HEADLINE_VARS = [v for v in VAR_ORDER if v != 'n_eff_w']

# Plotting
BANDWIDTH     = 0.6    # Gaussian kernel bandwidth used for every plot
ESS_THRESHOLD = 15.0   # reference line on the effective-N panel

# Variables that get a plot, and the value each one's x axis is clamped to.
# Clamping is x -> min(x, clamp): the long sparse tail collapses onto the last value
# instead of trailing off into a region carried by two or three questions.
#
# THIS IS PURELY COSMETIC -- it is applied inside plot_series() only, to a copy of the
# sample. Correlations, slopes and every .tex table use the unclamped x.
PLOT_VARS  = ['n_main_w', 'n_visual', 'n_knowledge']
PLOT_CLAMP = {'n_main_w': 4.0, 'n_visual': 3.0, 'n_knowledge': 2.0}
PLOT_DIR     = os.path.join(SCRIPT_DIR, 'reasoning_path_plots')
# plot titles / axis labels use the same notation as the table columns
PLAIN_LABELS = dict(VAR_LABELS)

def VLM_COLORS(i):
    import matplotlib.pyplot as plt
    return plt.get_cmap('tab20')(i % 20)

def build_vlm_sample(qids, weights, varname, per_q_vars, credit):
    x = [per_q_vars[q][varname] for q in qids]
    y = [credit[q]['agg_credit'] for q in qids]
    w = [weights[q] for q in qids]
    return Sample(np.array(x), np.array(y), np.array(w))

def build_human_question_sample(qids, weights, varname, per_q_vars, responses):
    """Question-level view of the human data: one row per L3, y = mean human accuracy,
    w = that question's full weight.

    Used only for ESS, so the human curve's effective N is counted in QUESTIONS (like the
    VLMs) rather than in responses. The kernel-weighted curve itself is unchanged: every
    response on a question shares the same x, so they collapse to W_q * ybar_q exactly.
    """
    by_q = defaultdict(list)
    for qid, credit in responses:
        if qid in qids:
            by_q[qid].append(credit)
    x = [per_q_vars[q][varname] for q in by_q]
    y = [float(np.mean(c))      for c in by_q.values()]
    w = [weights[q]             for q in by_q]
    return Sample(np.array(x), np.array(y), np.array(w))


def build_human_sample(qids, weights, varname, per_q_vars, responses):
    """One row per human response; responses on a question share that question's weight."""
    by_q = defaultdict(list)
    for qid, credit in responses:
        if qid in qids:
            by_q[qid].append(credit)
    x, y, w = [], [], []
    for q, credits in by_q.items():
        share = weights[q] / len(credits)
        for c in credits:
            x.append(per_q_vars[q][varname]); y.append(float(c)); w.append(share)
    return Sample(np.array(x), np.array(y), np.array(w))


# ── LaTeX ────────────────────────────────────────────────────────────────────────

def stat_path(base, stat_name):
    """reasoning_path_correlations.tex -> reasoning_path_correlations_pearson.tex"""
    root, ext = os.path.splitext(base)
    return f'{root}_{stat_name}{ext}'


def variant_path(base, dataset):
    """reasoning_path_x.tex -> reasoning_path_x_HumanGen.tex for a per-dataset variant."""
    if dataset is None:
        return base
    root, ext = os.path.splitext(base)
    return f'{root}_{dataset}{ext}'


def variant_label(dataset):
    return '' if dataset is None else '-' + dataset.lower()


def subset_note(dataset):
    return '' if dataset is None else f', restricted to {dataset}'


def weighting_note(dataset):
    return ('Weighting equalizes images within a dataset and the two datasets.'
            if dataset is None else
            f'Weighting equalizes images within {dataset}.')


def write_latex(path, header_cells, rows, caption, label, col_spec):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # named from the script that is actually running: write_latex is shared
    lines = [f'% generated by {os.path.basename(sys.argv[0]) or __file__}',
             r'\begin{table}[htbp]', r'\centering', r'\small',
             r'\begin{tabular}{' + col_spec + '}', r'\hline',
             ' & '.join(header_cells) + r' \\', r'\hline']
    lines += [' & '.join(r) + r' \\' for r in rows]
    lines += [r'\hline', r'\end{tabular}',
              rf'\caption{{{caption}}}', rf'\label{{{label}}}', r'\end{table}', '']
    with open(path, 'w') as f:
        f.write('\n'.join(lines))
    print(f'wrote {path}')


# ── Main ─────────────────────────────────────────────────────────────────────────

def load_all(models):
    """Load annotations and every VLM's L3 / list-obs / list-obs-eval results."""
    ann = load_annotations()
    data = {
        'ann':    ann,
        'credit': {m: load_level(m, 'L3')               for m in models},
        'evals':  {m: load_level(m, 'L3-list-obs-eval') for m in models},
        'lobs':   {m: load_level(m, 'L3-list-obs')      for m in models},
    }
    print(f'{len(models)} VLMs | {len(ann)} annotated L3s')
    return data


def common_sample(models, data):
    """Questions annotated AND covered by EVERY VLM (credit, list-obs, judgements)."""
    qids = set(data['ann'])
    for m in models:
        qids &= set(data['credit'][m]) & set(data['lobs'][m]) & set(data['evals'][m])
    return sorted(qids)


def describe(label, qids):
    print(f'{label}: {len(qids)} questions '
          f'({sum(dataset_of(q)=="HumanGen" for q in qids)} HumanGen, '
          f'{sum(dataset_of(q)=="AIGen" for q in qids)} AIGen)')


def print_grid(title, header, rows, double_before=None):
    """The LaTeX table in the terminal, gridlines and all.

    A cell may hold several lines separated by newlines -- which is how a point estimate
    sits above its interval, exactly as \\shortstack stacks them in the .tex -- so the
    table stays about as wide as it was before the intervals were added.
    `double_before` is a row index -- or several -- to set off with a double rule (the
    human row, the column-average row).
    """
    marks = set() if double_before is None else (
        {double_before} if isinstance(double_before, int) else set(double_before))
    cells  = [[[l for l in c.split('\n')] for c in r] for r in rows]
    heads  = [h.split('\n') for h in header]
    widths = [max([len(l) for l in heads[i]]
                  + [len(l) for r in cells for l in r[i]])
              for i in range(len(heads))]

    def rule(left, mid, right, fill='─'):
        return left + mid.join(fill * (w + 2) for w in widths) + right

    def line(parts, header_row):
        out = [f' {c:^{w}} ' if header_row else
               (f' {c:<{w}} ' if i == 0 else f' {c:>{w}} ')
               for i, (c, w) in enumerate(zip(parts, widths))]
        return '│' + '│'.join(out) + '│'

    thick = lambda: rule('╞', '╪', '╡', '═')

    print(f'\n=== {title} ===')
    print(rule('┌', '┬', '┐'))
    n_head = max(len(h) for h in heads)
    for d in range(n_head):          # a short header sits at the BOTTOM of its cell
        print(line([h[d - n_head + len(h)] if d >= n_head - len(h) else ''
                    for h in heads], True))
    print(thick())
    for k, row in enumerate(cells):
        if k:
            print(thick() if k in marks else rule('├', '┼', '┤'))
        for d in range(max(len(c) for c in row)):
            print(line([c[d] if d < len(c) else '' for c in row], False))
    print(rule('└', '┴', '┘'))


# ── Table 1: correlations ────────────────────────────────────────────────────────

def dataset_accuracy(credit, dataset):
    """Weighted accuracy on one dataset over ALL questions that VLM answered.

    Weighting gives every image equal total weight (L3s on an image split it).
    """
    qids = [q for q in credit if dataset_of(q) == dataset]
    if not qids:
        return float('nan')
    per_image = defaultdict(int)
    for q in qids:
        per_image[image_of(q)] += 1
    n_images = len(per_image)
    w = np.array([1.0 / (n_images * per_image[image_of(q)]) for q in qids])
    y = np.array([credit[q]['agg_credit'] for q in qids])
    return float(np.sum(w * y) / np.sum(w))


def fmt_cell(value, ci, prec, style, sign=False):
    """'0.432', or the point estimate over its interval when one was computed.

    sign=True keeps an explicit '+' on positives, for a column of differences.
    """
    v = f'{value:+.{prec}f}' if sign else f'{value:.{prec}f}'
    if ci is None or not np.isfinite(ci[0]) or not np.isfinite(ci[1]):
        return v
    lo, hi = ((f'{c:+.{prec}f}' if sign else f'{c:.{prec}f}') for c in ci)
    if style == 'tex':
        return r'\shortstack{%s\\{\scriptsize[%s, %s]}}' % (v, lo, hi)
    return f'{v}\n[{lo}, {hi}]'


def render_row(label, acc, cells, prec, style, bold=False):
    """One table row as strings, for 'tex' or for the terminal."""
    pct  = r'\%' if style == 'tex' else '%'
    out  = [f'{a:.1f}{pct}' for a in acc] + \
           [fmt_cell(v, ci, prec, style) for v, ci in cells]
    if bold and style == 'tex':
        return [rf'\textbf{{{label}}}'] + [rf'\textbf{{{c}}}' for c in out]
    return [label] + out


def mean_row(data_rows, prec, label='Mean[VLMs]'):
    """Console-only row: every column averaged down the VLM rows, uniformly.

    Printed without an interval, because it is a reading aid for the terminal and not an
    estimate of anything -- the cells it averages are not independent (one sample, one
    set of weights, overlapping questions), so a bootstrap of this number would not mean
    what the brackets above it mean. Deliberately NOT written to the .tex files: the
    paper's tables are unchanged by it.
    """
    acc   = [float(np.mean(col)) for col in zip(*[r[1] for r in data_rows])]
    cells = [(float(np.nanmean([v for v, _ in col])), None)
             for col in zip(*[r[2] for r in data_rows])]
    return render_row(label, acc, cells, prec, 'console')


def correlation_row_data(model, qids, weights, ann, evals, credit, metric,
                         with_accuracy=False, variables=None, boot=None):
    """(row label, accuracy values, [(point, ci), ...]) for one VLM.

    The cells are computed once and rendered twice (tex and terminal), so the two
    always agree and the bootstrap is not paid for twice.
    """
    variables = VAR_ORDER if variables is None else variables
    base = {q: annotation_vars(ann[q]) for q in qids}
    per_q = {}
    for q in qids:
        u = unattempted_vars(ann[q], evals.get(q))
        per_q[q] = None if u is None else {**base[q], **u}
    ok = [q for q in qids if per_q[q] is not None]
    groups = None if boot is None else cluster_groups(ok, boot.cluster)

    # accuracy columns are computed over every question the VLM answered, not just `qids`
    acc = ([100 * dataset_accuracy(credit, ds) for ds in ACC_DATASETS]
           if with_accuracy else [])

    cells = []
    for var in variables:
        s = build_vlm_sample(ok, weights, var, per_q, credit)
        cells.append((metric(*s), cell_ci(s, metric, groups, boot)))
    return DISPLAY.get(model, model), acc, cells


def correlation_header(with_accuracy=False, labels=None, variables=None):
    labels = VAR_LABELS if labels is None else labels
    variables = VAR_ORDER if variables is None else variables
    acc = [ACC_LABELS[d] for d in ACC_DATASETS] if with_accuracy else []
    return ['VLM'] + acc + [labels[v] for v in variables]


def build_correlation_table(models, data, qids, with_accuracy=False, dataset=None,
                            boot=None):
    """Table 1: path variables vs each VLM's agg_credit, written as TWO tables -- one
    Pearson, one Spearman. Returns {stat_name: console rows}.

    dataset=None writes the pooled tables; 'HumanGen'/'AIGen' write restricted variants to
    suffixed files, so you can check whether the pattern holds within each dataset.
    with_accuracy=True prepends per-dataset accuracy columns (computed over ALL questions
    each VLM answered, not just `qids`).
    """
    weights = question_weights(qids)
    n_acc = len(ACC_DATASETS) if with_accuracy else 0
    acc_note = ('Per-dataset accuracy (over all questions each VLM answered, weighting every '
                'image equally), followed by weighted ' if with_accuracy else 'Weighted ')
    out = {}
    for stat_name, metric in CORR_STATS:
        data_rows = [correlation_row_data(m, qids, weights, data['ann'], data['evals'][m],
                                          data['credit'][m], metric,
                                          with_accuracy=with_accuracy, boot=boot)
                     for m in models]
        out[stat_name] = ([render_row(*r, 3, 'console') for r in data_rows]
                          + [mean_row(data_rows, 3)])
        write_latex(variant_path(stat_path(OUT_CORR, stat_name), dataset),
                    correlation_header(with_accuracy),
                    [render_row(*r, 3, 'tex') for r in data_rows],
                    caption=(f'{acc_note}{stat_name.capitalize()} correlation of reasoning-path '
                             f"variables against each VLM's \\texttt{{agg\\_credit}}"
                             f'{subset_note(dataset)} (N={len(qids)} L3 questions). '
                             f'{weighting_note(dataset)}{boot_note(boot)}'),
                    label=f'tab:reasoning-path-{stat_name}' + variant_label(dataset),
                    col_spec='l' + 'c' * (n_acc + len(VAR_ORDER)))
    return out


def build_headline_correlation_table(models, data, qids, boot=None, dataset=None):
    """A cut-down table 1: weighted Pearson only, HEADLINE_MODELS only, no aux column.

    Uses the same sample and weights as the full tables, so each cell is identical to the
    corresponding cell of reasoning_path_correlations_pearson.tex -- this is a view of
    that table, not a separate analysis.

    dataset=None writes the pooled table; 'HumanGen'/'AIGen' write restricted variants to
    suffixed files. The restricted tables are each other's control: a pattern that holds
    on both datasets separately is not an artifact of pooling two different question
    sources, and the two samples are less than half the size of the pooled one, so the
    intervals widen accordingly.
    """
    weights = question_weights(qids)
    models  = [m for m in models if m in HEADLINE_MODELS]
    data_rows = [correlation_row_data(m, qids, weights, data['ann'], data['evals'][m],
                                      data['credit'][m], weighted_pearson,
                                      variables=HEADLINE_VARS, boot=boot)
                 for m in models]
    write_latex(variant_path(OUT_HEADLINE, dataset),
                correlation_header(variables=HEADLINE_VARS),
                [render_row(*r, 3, 'tex') for r in data_rows],
                caption=('Weighted Pearson correlation of reasoning-path variables against '
                         "each VLM's \\texttt{agg\\_credit}"
                         f'{subset_note(dataset)} (N={len(qids)} L3 questions). '
                         f'{weighting_note(dataset)}{boot_note(boot)}'),
                label='tab:reasoning-path-headline' + variant_label(dataset),
                col_spec='l' + 'c' * len(HEADLINE_VARS))
    return ([render_row(*r, 3, 'console') for r in data_rows]
            + [mean_row(data_rows, 3)])


# ── Table 2: regression slopes ───────────────────────────────────────────────────

def slope_sample_ids(qids, responses):
    """Table-1 sample further restricted to questions with >=1 human response."""
    human_qs = {q for q, _ in responses}
    return sorted(set(qids) & human_qs)


def build_slope_table(models, data, qids, responses, dataset=None,
                      boot=None):
    """Table 2: per-variable weighted OLS slope for each VLM plus humans.

    dataset=None writes the pooled table; 'HumanGen'/'AIGen' write a restricted variant.
    """
    weights = question_weights(qids)
    path_vars = {q: annotation_vars(data['ann'][q]) for q in qids}
    vlm_g   = None if boot is None else cluster_groups(qids, boot.cluster)
    human_g = None if boot is None else human_groups(set(qids), responses, boot.cluster)

    data_rows = []
    for m in models:
        cells = []
        for v in SLOPE_VARS:
            s = build_vlm_sample(qids, weights, v, path_vars, data['credit'][m])
            cells.append((weighted_slope(*s), cell_ci(s, weighted_slope, vlm_g, boot)))
        data_rows.append((DISPLAY.get(m, m), [], cells, False))

    human_cells = []
    for v in SLOPE_VARS:
        s = build_human_sample(set(qids), weights, v, path_vars, responses)
        human_cells.append((weighted_slope(*s), cell_ci(s, weighted_slope, human_g, boot)))
    data_rows.append(('Humans', [], human_cells, True))

    write_latex(variant_path(OUT_SLOPE, dataset),
                ['Subject'] + [VAR_LABELS[v] for v in SLOPE_VARS],
                [render_row(lbl, acc, cells, 4, 'tex', bold=b)
                 for lbl, acc, cells, b in data_rows],
                caption=(f'Slope of a weighted simple linear regression (intercept fitted, no '
                         f'regularization) predicting correctness from each reasoning-path variable, '
                         f'one variable at a time{subset_note(dataset)} (N={len(qids)} L3 questions). '
                         f'VLM rows predict \\texttt{{agg\\_credit}}; the human row predicts '
                         f'per-response correctness. {weighting_note(dataset)}{boot_note(boot)}'),
                label='tab:reasoning-path-slopes' + variant_label(dataset),
                col_spec='l' + 'c' * len(SLOPE_VARS))
    return ([render_row(lbl, acc, cells, 4, 'console') for lbl, acc, cells, _ in data_rows]
            + [mean_row([r for r in data_rows if not r[3]], 4)])


# ── Kernel-smoothed plots ────────────────────────────────────────────────────────

def kernel_weighted_mean(x, y, w, xq, bandwidth):
    """Nadaraya-Watson local average of y at each query point xq.

    Each datapoint's Gaussian kernel weight (by |x_i - x_q|) is multiplied by its
    sample weight w_i, so no single question/image/dataset dominates.
    """
    x, y, w = np.asarray(x, float), np.asarray(y, float), np.asarray(w, float)
    xq = np.asarray(xq, float)
    k = np.exp(-0.5 * ((xq[:, None] - x[None, :]) / bandwidth) ** 2)   # (n_query, n_points)
    tw = k * w[None, :]
    denom = tw.sum(axis=1)
    out = np.full(len(xq), np.nan)
    # Guard against negligible kernel mass (treat as "no data") rather than dividing by
    # a near-zero denominator. The row sum below is deliberately elementwise rather than a
    # matmul: BLAS's matmul raises spurious FPU flags here even for finite, well-scaled
    # inputs, and these arrays are small enough that it makes no measurable difference.
    good = denom > w.sum() * 1e-12
    out[good] = (tw[good] * y[None, :]).sum(axis=1) / denom[good]
    return out


def effective_sample_size(x, w, xq, bandwidth):
    """Kish effective N at each query point, using the same kernel x sample weights.

    ESS = (sum tw)^2 / sum(tw^2), in units of "effective number of datapoints".
    Scale-invariant, and defined per line -- which matters because for the S-probe
    variables each VLM has its own x values and therefore its own local density.
    """
    x, w, xq = np.asarray(x, float), np.asarray(w, float), np.asarray(xq, float)
    tw = np.exp(-0.5 * ((xq[:, None] - x[None, :]) / bandwidth) ** 2) * w[None, :]
    num, den = tw.sum(axis=1) ** 2, (tw ** 2).sum(axis=1)
    out = np.zeros(len(xq))
    good = den > (w.sum() ** 2) * 1e-24      # same underflow guard as kernel_weighted_mean
    out[good] = num[good] / den[good]
    return out



def plot_series(var, qids, weights, data, models, responses):
    """[(label, color, linewidth, Sample, ess_Sample), ...] for one independent variable.

    ess_Sample is what the effective-N / dashing is computed from. It equals Sample for the
    VLMs, but for Humans it is the question-level aggregate, so effective N is counted in
    questions for every line rather than in responses for the human one.
    """
    ann = data['ann']
    series = []
    if var in SPROBE_VARS:
        # x is VLM-dependent: each model gets its own unattempted-step counts, no human line
        for i, m in enumerate(models):
            per_q, ok = {}, []
            for q in qids:
                u = unattempted_vars(ann[q], data['evals'][m].get(q))
                if u is not None:
                    per_q[q] = u
                    ok.append(q)
            s = build_vlm_sample(ok, weights, var, per_q, data['credit'][m])
            series.append((DISPLAY.get(m, m), VLM_COLORS(i), 1.4, s, s))
    else:
        path_vars = {q: annotation_vars(ann[q]) for q in qids}
        for i, m in enumerate(models):
            s = build_vlm_sample(qids, weights, var, path_vars, data['credit'][m])
            series.append((DISPLAY.get(m, m), VLM_COLORS(i), 1.4, s, s))
        series.append(('Humans', 'black', 3.0,
                       build_human_sample(set(qids), weights, var, path_vars, responses),
                       build_human_question_sample(set(qids), weights, var, path_vars, responses)))

    clamp = PLOT_CLAMP.get(var)
    if clamp is not None:
        series = [(lab, col, lw, _clamped(s, clamp), _clamped(es, clamp))
                  for lab, col, lw, s, es in series]
    return series


def _clamped(s, clamp):
    """Copy of a Sample with x -> min(x, clamp). Plots only; never touches the tables."""
    return Sample(np.minimum(s.x, clamp), s.y, s.w)



def make_plot(var, series, out_path, bandwidth=BANDWIDTH, ess_threshold=ESS_THRESHOLD):
    import matplotlib.pyplot as plt
    lo = min(float(np.min(s.x)) for _, _, _, s, _ in series)
    hi = max(float(np.max(s.x)) for _, _, _, s, _ in series)
    # A clamped variable ends its axis exactly at the clamp, whether or not any question
    # actually reaches it.
    clamp_val = PLOT_CLAMP.get(var)
    if clamp_val is not None:
        hi = float(clamp_val)
    if hi <= lo:
        hi = lo + 1.0
    xq = np.linspace(lo, hi, 200)

    fig, (ax, axd) = plt.subplots(
        2, 1, figsize=(7.4, 7.6), dpi=110, sharex=True,
        gridspec_kw={'height_ratios': [3, 1], 'hspace': 0.08})

    for label, color, lw, s, es in series:
        yq  = kernel_weighted_mean(s.x, s.y, s.w, xq, bandwidth)
        ess = effective_sample_size(es.x, es.w, xq, bandwidth)   # question-level for Humans
        z = 3 if label == 'Humans' else 2
        ax.plot(xq, yq, color=color, linewidth=lw, zorder=z, label=label)
        axd.plot(xq, ess, color=color, linewidth=lw, zorder=z)   # no second legend

    ax.set_ylabel('correctness', fontsize=13)
    # metric name large; the bandwidth / clamp note is a smaller line beneath it
    ax.set_title(PLAIN_LABELS[var], fontsize=23, pad=26)
    note = f'bandwidth = {bandwidth}' + (f'   (clamped at {clamp_val:g})' if clamp_val else '')
    ax.text(0.5, 1.012, note,
            transform=ax.transAxes, ha='center', va='bottom', fontsize=13.5, color='0.25')
    ax.set_ylim(0.4, 1.0)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, ncol=2, loc='lower left', framealpha=0.85)
    ax.tick_params(axis='y', labelsize=11)

    # ESS panel: local effective N behind each curve above, as a caution reference.
    # (Even on shared-x vars the human curve differs, since it carries one row per
    # response rather than per question.)
    axd.axhline(ess_threshold, color='0.4', linewidth=0.8, linestyle=':', zorder=1)
    axd.set_ylabel('effective N', fontsize=12)
    axd.set_xlabel(PLAIN_LABELS[var], fontsize=20)
    axd.tick_params(axis='y', labelsize=10)
    axd.tick_params(axis='x', labelsize=11)
    axd.set_ylim(bottom=0)
    axd.grid(alpha=0.25)
    ax.set_xlim(lo, hi)

    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)



def build_plots(models, data, qids, responses, bandwidth=BANDWIDTH, ess_threshold=ESS_THRESHOLD):
    """One kernel-smoothed plot per independent variable, at a fixed bandwidth."""
    os.makedirs(PLOT_DIR, exist_ok=True)
    weights = question_weights(qids)
    paths = []
    for var in PLOT_VARS:
        series = plot_series(var, qids, weights, data, models, responses)
        path = os.path.join(PLOT_DIR, f'{var}.png')
        make_plot(var, series, path, bandwidth=bandwidth, ess_threshold=ess_threshold)
        paths.append(path)
    print(f'wrote {len(PLOT_VARS)} plots (bandwidth={bandwidth}) to {PLOT_DIR}')
    stitch_row(paths, os.path.join(PLOT_DIR, 'n_grid.png'))


def stitch_row(paths, out_path):
    """Lay the panels out side by side in one row, top-aligned on a white canvas."""
    from PIL import Image
    ims = [Image.open(p).convert('RGB') for p in paths]
    h = max(im.height for im in ims)
    sheet = Image.new('RGB', (sum(im.width for im in ims), h), 'white')
    x = 0
    for im in ims:
        sheet.paste(im, (x, 0))
        x += im.width
    sheet.save(out_path)
    print(f'wrote {out_path}')


# ── Main ─────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--with-accuracy', action='store_true',
                        help='Prepend per-dataset accuracy columns to table 1 (default: off).')
    parser.add_argument('--no-plots', action='store_true',
                        help='Skip generating the kernel-smoothed plots.')
    parser.add_argument('--no-slopes', action='store_true',
                        help='Skip table 2 (the regression slopes) entirely: neither '
                             'printed nor written to .tex.')
    parser.add_argument('--headline-only', action='store_true',
                        help=f'Only the {len(HEADLINE_MODELS)}-VLM headline tables. Skips '
                             f'the full-model correlation tables and the slope tables '
                             f'(whose rows are the full model set plus humans), writing '
                             f'neither; implies --no-slopes.')
    parser.add_argument('--ess-threshold', type=float, default=ESS_THRESHOLD,
                        help=f'Effective-N reference line on the effective-N panel '
                             f'(default: {ESS_THRESHOLD:g}).')
    parser.add_argument('--no-boot', action='store_true',
                        help='Point estimates only, no bootstrap intervals.')
    parser.add_argument('--boot-resamples', type=int, default=BOOT_RESAMPLES,
                        help=f'Bootstrap resamples per cell (default: {BOOT_RESAMPLES}).')
    parser.add_argument('--boot-level', type=float, default=BOOT_LEVEL,
                        help=f'Interval coverage (default: {BOOT_LEVEL}).')
    parser.add_argument('--boot-cluster', choices=('question', 'image'),
                        default=BOOT_CLUSTER,
                        help=f'Unit resampled by the bootstrap (default: {BOOT_CLUSTER}). '
                             f'`image` keeps the questions written on one image together, '
                             f'giving a wider, more conservative interval.')
    parser.add_argument('--boot-method', choices=('bca', 'percentile'),
                        default=BOOT_METHOD,
                        help=f'Interval type (default: {BOOT_METHOD}).')
    args = parser.parse_args()
    boot = (None if args.no_boot else
            Boot(args.boot_resamples, args.boot_level, args.boot_cluster,
                 args.boot_method, BOOT_SEED))

    models = run_models()
    data   = load_all(models)

    corr_ids  = common_sample(models, data)
    responses = load_human_responses()
    slope_ids = slope_sample_ids(corr_ids, responses)
    describe('table 1 sample', corr_ids)
    describe('table 2 sample', slope_ids)

    # every table is built pooled and then on each dataset alone; the per-dataset runs
    # are the ones that show whether a pattern survives outside the pooled sample
    full   = not args.headline_only          # tables over every VLM
    slopes = full and not args.no_slopes     # table 2 is a full-model table too
    skipped = ([] if full else ['the full-model correlation tables']) + \
              ([] if slopes else ['the slope tables'])
    if skipped:
        print('skipping ' + ' and '.join(skipped) + ': not written, not printed')

    rows1, rows2, rows_h, n_q = {}, {}, {}, {}
    for dataset in (None, 'HumanGen', 'AIGen'):
        c_ids = corr_ids  if dataset is None else [q for q in corr_ids  if dataset_of(q) == dataset]
        s_ids = slope_ids if dataset is None else [q for q in slope_ids if dataset_of(q) == dataset]
        n_q[dataset] = (len(c_ids), len(s_ids))
        if full:
            rows1[dataset] = build_correlation_table(models, data, c_ids, boot=boot,
                                                     with_accuracy=args.with_accuracy,
                                                     dataset=dataset)
        if slopes:
            rows2[dataset] = build_slope_table(models, data, s_ids, responses,
                                               dataset=dataset, boot=boot)
        rows_h[dataset] = build_headline_correlation_table(models, data, c_ids, boot=boot,
                                                          dataset=dataset)

    if boot:
        print(f'\nintervals: {100 * boot.level:.0f}% {boot.method} bootstrap, '
              f'{boot.resamples} resamples of {boot.cluster}s (seed {boot.seed})')
    for dataset in (None, 'HumanGen', 'AIGen'):
        where = 'pooled' if dataset is None else f'{dataset} only'
        n_c, n_s = n_q[dataset]
        if full:
            for stat_name, _ in CORR_STATS:
                print_grid(f'TABLE 1 ({stat_name}) vs agg_credit -- {where}, N={n_c}',
                           correlation_header(args.with_accuracy, CONSOLE_LABELS),
                           rows1[dataset][stat_name],
                           double_before=len(rows1[dataset][stat_name]) - 1)
        print_grid(f'TABLE 1 headline (pearson, selected VLMs, no aux) -- {where}, N={n_c}',
                   correlation_header(labels=CONSOLE_LABELS, variables=HEADLINE_VARS),
                   rows_h[dataset], double_before=len(rows_h[dataset]) - 1)
        if slopes:
            # neither the human row nor the average is a VLM row, so both are cut
            # off with a double rule
            print_grid(f'TABLE 2: regression slopes -- {where}, N={n_s}',
                       ['Subject'] + [CONSOLE_LABELS[v] for v in SLOPE_VARS],
                       rows2[dataset],
                       double_before=(len(rows2[dataset]) - 2, len(rows2[dataset]) - 1))

    if not args.no_plots:
        # plots use the table-2 sample so VLM and human curves share identical questions
        build_plots(models, data, slope_ids, responses, ess_threshold=args.ess_threshold)


if __name__ == '__main__':
    main()
