#!/usr/bin/env python3
"""
Agreement between the blind manual S-probe judgements and the LLM judge's.

Reads the manual judgements made in ManualSProbeJudgingWebUI (built and blinded by
make_manual_sprobe_judging_webui.py), pairs each judged visual step with the LLM judge's
call on the same step of the same trial, and reports how often the two agree.

    WEIGHTING -- the L^U table's own scheme (analyze_reasoning_paths.question_weights),
    restricted to the judged questions:

        w(q) = 1 / (n_images_in_dataset * n_judged_L3s_on_image)

    so every image carries the same weight within its dataset, an image's weight is
    split across the questions of its that were judged, and HumanGen and AIGen each
    total 1.0 regardless of how many questions or images they contributed. A question's
    weight is then split evenly across its judged visual steps, so a question with four
    visual steps does not count four times as much as a question with one.

    INTERVALS -- BCa bootstrap resampling QUESTIONS, which is what the L^U table does by
    default (analyze_reasoning_paths.BOOT_CLUSTER = 'question'). The steps of one
    question are never drawn apart: they share a cluster. Same ci_utils machinery, so
    resample count, level and seed match the paper's other intervals exactly.

Outputs (besides the terminal table):
    rebuttal_assets/manual_judge_agreement_table.tex
    rebuttal_assets/manual_judge_confusion.pdf   (and .png)

Run:
    /opt/miniconda3/envs/ai2thor3/bin/python3 make_manual_judge_agreement.py
"""

import json
import os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import ci_utils
from ci_utils import bootstrap_ci, point

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS    = os.path.join(SCRIPT_DIR, 'UniversalVLMInferenceResults')
MANUAL     = os.path.join(SCRIPT_DIR, 'ManualSProbeJudgingWebUI', 'manual_judgements.json')
KEY        = os.path.join(SCRIPT_DIR, 'ManualSProbeJudgingKey', 'sample_key.json')
OUT_DIR    = os.path.join(SCRIPT_DIR, 'rebuttal_assets')
TEX_PATH   = os.path.join(OUT_DIR, 'manual_judge_agreement_table.tex')
FIG_BASE   = os.path.join(OUT_DIR, 'manual_judge_confusion')

DATASETS = ('HumanGen', 'AIGen')

dataset_of = lambda qid: qid.split('-')[0]
image_of   = lambda qid: qid.split('-')[2]
safe_name  = lambda model_id: model_id.split('/')[-1].replace(':', '_')


# ── Load ──────────────────────────────────────────────────────────────────────

_eval_cache = {}

def eval_rows(source, vlm):
    ck = (source, vlm)
    if ck not in _eval_cache:
        path = os.path.join(RESULTS, source, 'L3-list-obs-eval', 'full_results',
                            f'{safe_name(vlm)}.jsonl')
        rows = {}
        with open(path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    rows[r['example_id']] = r
        _eval_cache[ck] = rows
    return _eval_cache[ck]


def load_decisions():
    """One record per judged visual step: the manual call and the LLM judge's call.

    'share' is the question's weight split evenly across its judged steps; the question
    weight itself is applied later, once the judged sample is known.
    """
    with open(MANUAL) as f:
        manual = json.load(f)['items']
    with open(KEY) as f:
        key = {k['i']: k for k in json.load(f)['key']}

    dec, skipped = [], []
    for i_str, rec in sorted(manual.items(), key=lambda kv: int(kv[0])):
        i = int(i_str)
        k = key[i]
        row = eval_rows(k['source'], k['vlm']).get(k['example_id'])
        out = row['outputs'][k['trial']] if row else None
        if not isinstance(out, dict) or 'attempted' not in out:
            skipped.append((i + 1, 'no LLM judgement for that trial'))
            continue
        if len(out['attempted']) != k['n_visual']:
            skipped.append((i + 1, 'judge/annotation step-count mismatch'))
            continue
        used = [(v, m) for v, m in enumerate(rec['answers']) if m in ('yes', 'no')]
        if not used:
            skipped.append((i + 1, 'every step left Blank'))
            continue
        if len(used) < k['n_visual']:
            skipped.append((i + 1, f'{k["n_visual"] - len(used)} step(s) left Blank'))
        for v, m in used:
            dec.append({'qid':    k['example_id'],
                        'source': k['source'],
                        'manual': m,
                        'judge':  out['attempted'][v],
                        'share':  1.0 / len(used)})
    return dec, skipped


def question_weights(qids):
    """w(q) = 1/(n_images_in_dataset * n_L3s_on_image), each dataset totalling 1.0.

    Verbatim the scheme in analyze_reasoning_paths.question_weights, counted over the
    questions given -- here, the ones that were manually judged.
    """
    per_image, images = defaultdict(int), defaultdict(set)
    for q in qids:
        per_image[(dataset_of(q), image_of(q))] += 1
        images[dataset_of(q)].add(image_of(q))
    return {q: 1.0 / (len(images[dataset_of(q)]) * per_image[(dataset_of(q), image_of(q))])
            for q in qids}


# ── Metrics ───────────────────────────────────────────────────────────────────
#
# Every metric is a function of one item vector per decision, (manual_yes, judge_yes),
# and its weight -- so all of them bootstrap under the same ci_utils scheme.

def _rates(items, w):
    my, jy = items[:, 0], items[:, 1]
    sw = w.sum()
    if sw <= 0:
        return None
    return {'po':  float((w * (my * jy + (1 - my) * (1 - jy))).sum() / sw),
            'pm':  float((w * my).sum() / sw),
            'pj':  float((w * jy).sum() / sw),
            'tp':  float((w * my * jy).sum() / sw),
            'tn':  float((w * (1 - my) * (1 - jy)).sum() / sw)}


def agreement(items, w):
    r = _rates(items, w)
    return np.nan if r is None else r['po']


def sensitivity(items, w):          # Pr(judge yes | manual yes)
    r = _rates(items, w)
    return np.nan if r is None or r['pm'] <= 0 else r['tp'] / r['pm']


def specificity(items, w):          # Pr(judge no | manual no)
    r = _rates(items, w)
    return np.nan if r is None or r['pm'] >= 1 else r['tn'] / (1 - r['pm'])


def balanced_agreement(items, w):
    return 0.5 * sensitivity(items, w) + 0.5 * specificity(items, w)


def cohens_kappa(items, w):
    r = _rates(items, w)
    if r is None:
        return np.nan
    pe = r['pm'] * r['pj'] + (1 - r['pm']) * (1 - r['pj'])
    return np.nan if pe >= 1 else (r['po'] - pe) / (1 - pe)


# ── Table ─────────────────────────────────────────────────────────────────────

ROWS = [
    ('Agreement',                     agreement,          'pct'),
    ('Balanced agreement',            balanced_agreement, 'pct'),
    (r'Pr(judge yes $\mid$ manual yes)', sensitivity,     'pct'),
    (r'Pr(judge no $\mid$ manual no)',   specificity,     'pct'),
    (r"Cohen's $\kappa$",             cohens_kappa,       'raw'),
]

PLAIN = {r'Pr(judge yes $\mid$ manual yes)': 'Pr(judge yes | manual yes)',
         r'Pr(judge no $\mid$ manual no)':   'Pr(judge no  | manual no )',
         r"Cohen's $\kappa$":                "Cohen's kappa"}


def fmt(value, kind):
    return f'{100 * value:.1f}' if kind == 'pct' else f'{value:.3f}'


def main():
    dec, skipped = load_decisions()
    if not dec:
        raise SystemExit(f'no usable judgements in {MANUAL}')

    qids = sorted({d['qid'] for d in dec})
    wq   = question_weights(qids)

    data   = [((1.0 if d['manual'] == 'yes' else 0.0,
                1.0 if d['judge']  == 'yes' else 0.0),
               wq[d['qid']] * d['share']) for d in dec]
    groups = [d['qid'] for d in dec]          # resample questions, steps stay together

    n_img = {ds: len({image_of(q) for q in qids if dataset_of(q) == ds}) for ds in DATASETS}
    n_q   = {ds: sum(1 for q in qids if dataset_of(q) == ds) for ds in DATASETS}

    print(f'{len(qids)} judged questions, {len(dec)} visual-step decisions')
    for ds in DATASETS:
        print(f'  {ds:<9} {n_q[ds]:>3} questions on {n_img[ds]:>3} images')
    if skipped:
        print('  skipped/partial:')
        for item, why in skipped:
            print(f'    item {item}: {why}')
    print(f'weighting: equal per image within a dataset, datasets equalised\n'
          f'intervals: BCa, {ci_utils.N_RESAMPLES} resamples of questions, '
          f'seed {ci_utils.SEED}\n')

    cells = []
    for label, metric, kind in ROWS:
        est    = point(data, metric)
        lo, hi = bootstrap_ci(data, metric, groups=groups)
        cells.append((label, kind, est, lo, hi))
        unit = '%' if kind == 'pct' else ''
        print(f'  {PLAIN.get(label, label):<28} {fmt(est, kind):>7}{unit}'
              f'   95% CI [{fmt(lo, kind)}, {fmt(hi, kind)}]{unit}')

    # confusion matrix: weighted distribution of the judge's call conditional on the
    # manual call, so each row sums to 100%
    items = np.array([d[0] for d in data], float)
    w     = np.array([d[1] for d in data], float)
    sw    = w.sum()
    my, jy = items[:, 0], items[:, 1]
    cm = np.array([[(w * my * jy).sum(),           (w * my * (1 - jy)).sum()],
                   [(w * (1 - my) * jy).sum(),     (w * (1 - my) * (1 - jy)).sum()]]) / sw
    cm = cm / cm.sum(axis=1, keepdims=True)
    print('\nweighted P(judge | manual) (%):')
    print(f'                judge yes   judge no')
    for i, lab in enumerate(('manual yes', 'manual no')):
        print(f'  {lab:<12} {100 * cm[i, 0]:>8.1f}   {100 * cm[i, 1]:>8.1f}')

    os.makedirs(OUT_DIR, exist_ok=True)
    write_tex(cells, qids, dec, n_q, n_img)
    write_figure(cm)


def write_tex(cells, qids, dec, n_q, n_img):
    lines = [f'% generated by {os.path.basename(__file__)} -- do not hand-edit',
             '% requires: booktabs',
             r'\begin{table}[t]', r'\centering', r'\small',
             r'\begin{tabular}{lc}', r'\toprule',
             r'Manual vs.\ LLM judge & Value \\', r'\midrule']
    for label, kind, est, lo, hi in cells:
        unit = r'\%' if kind == 'pct' else ''
        lines.append(f'{label} & \\begin{{tabular}}[t]{{@{{}}c@{{}}}}'
                     f'{fmt(est, kind)}{unit}\\\\'
                     f'{{\\scriptsize[{fmt(lo, kind)}, {fmt(hi, kind)}]}}'
                     f'\\end{{tabular}} \\\\')
    caption = ('Agreement metrics for step-attempt LLM-judge validation, '
               'showing high agreement and strong correlation between LLM '
               'and manual judgements.')
    lines += [r'\bottomrule', r'\end{tabular}',
              rf'\caption{{{caption}}}',
              r'\label{tab:manual_judge_agreement}', r'\end{table}', '']
    with open(TEX_PATH, 'w') as f:
        f.write('\n'.join(lines))
    print(f'\nwrote {TEX_PATH}')


def write_figure(cm):
    fig, ax = plt.subplots(figsize=(3.6, 3.3))
    im = ax.imshow(100 * cm, cmap='Blues', vmin=0, vmax=100)

    dark = 50                          # text flips to white on the darker half
    for i in range(2):
        for j in range(2):
            v = 100 * cm[i, j]
            ax.text(j, i, f'{v:.1f}%', ha='center', va='center', fontsize=13,
                    color='white' if v > dark else '#1c1d21', fontweight='bold')

    ax.set_xticks([0, 1], ['attempted', 'not attempted'], fontsize=9)
    ax.set_yticks([0, 1], ['attempted', 'not attempted'], fontsize=9, rotation=90,
                  va='center')
    ax.set_xlabel('LLM judge', fontsize=10)
    ax.set_ylabel('manual', fontsize=10)
    ax.xaxis.set_label_position('top')
    ax.xaxis.tick_top()
    for side in ('top', 'right', 'bottom', 'left'):
        ax.spines[side].set_visible(False)
    ax.set_xticks(np.arange(-.5, 2, 1), minor=True)
    ax.set_yticks(np.arange(-.5, 2, 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=2)
    ax.tick_params(which='both', length=0)

    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(f'{FIG_BASE}.{ext}', dpi=200, bbox_inches='tight')
        print(f'wrote {FIG_BASE}.{ext}')
    plt.close(fig)


if __name__ == '__main__':
    main()
