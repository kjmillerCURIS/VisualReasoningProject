#!/usr/bin/env python3
"""
make_fig2_demands.py

Builds the "reasoning demands" figure from AnnotationWebUIFull/annotations.json:

  a  Reference-path distribution  -- dot plot of MAIN_PATH step counts per question,
                                     with an IMAGE-WEIGHTED mean line.
  b  Reference step types         -- stacked bar of IMAGE-WEIGHTED mean MAIN_PATH steps
                                     split into Visual / Knowledge / Synthesis.
  c  Human rewrite of AIGen       -- static table (numbers hardcoded below).

IMAGE WEIGHTING
    Every image counts equally within its dataset: an image's questions are averaged
    first, then those per-image values are averaged. This matters for HumanGen (61
    questions over 40 images); AIGen is one question per image, so it is unaffected.

    DOT_UNIT controls panel a's dots only:
      'question' -- one dot per question (raw distribution, integer values). The mean
                    line is still image-weighted, so it need not sit at the visual
                    centre of mass.
      'image'    -- one dot per image, at that image's mean step count. Fully
                    self-consistent with equal image weighting, but y becomes
                    fractional for multi-question images.

Run:
    conda run -n ai2thor3 python3 make_fig2_demands.py
"""

import os, json, math
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ANN_PATH   = os.path.join(SCRIPT_DIR, 'AnnotationWebUIFull', 'annotations.json')
OUT_BASE   = os.path.join(SCRIPT_DIR, 'fig2_demands')

DOT_UNIT   = 'question'          # 'question' or 'image'  (see docstring)
DATASETS   = ['AIGen', 'HumanGen']
STEP_TYPES = [('Visual',    'Visual: '),
              ('Knowledge', 'Knowledge: '),
              ('Synthesis', 'Synthesis: ')]

DOT_COLOR  = {'AIGen': '#4A7BA7', 'HumanGen': '#D98B52'}
TYPE_COLOR = {'Visual': '#4A7BA7', 'Knowledge': '#A8C3A8', 'Synthesis': '#E8C476'}
MEAN_COLOR = '#2B3A4A'
GRID_COLOR = '#D8D8D8'

# Panel c -- hardcoded (separate experiment, not derived from the annotations)
TABLE_COLS = ['Gemini model', '2.5 Pro', '3.1 Pro', 'Robotics ER2', '3.7 Flash']
TABLE_ROWS = [
    ['Original (%)', '94.3', '94.3', '92.7', '94.6'],
    ['Rewrite (%)',  '93.5', '96.1', '94.6', '93.5'],
    ['Change (pp)',  '−0.8', '+1.8', '+1.9', '−1.1'],
]


# ── Data ─────────────────────────────────────────────────────────────────────────

def load_annotated():
    with open(ANN_PATH) as f:
        items = json.load(f).get('items', {})
    return {k: v['steps'] for k, v in items.items() if v.get('steps')}


def main_steps(steps):
    return [s for s in steps if (s.get('path_type') or 'MAIN_PATH') == 'MAIN_PATH']


def by_image(annotated, dataset):
    """{image_id: [question_id, ...]} for one dataset."""
    out = defaultdict(list)
    for q in annotated:
        if q.startswith(dataset):
            out[q.split('-')[2]].append(q)
    return out


def image_weighted_mean(images, value_of):
    """Average within each image, then across images -> every image counts equally."""
    return float(np.mean([np.mean([value_of(q) for q in qs]) for qs in images.values()]))


def collect(annotated):
    stats = {}
    for ds in DATASETS:
        images = by_image(annotated, ds)
        n_main = lambda q: len(main_steps(annotated[q]))
        counts = ([n_main(q) for qs in images.values() for q in qs] if DOT_UNIT == 'question'
                  else [float(np.mean([n_main(q) for q in qs])) for qs in images.values()])
        types = {name: image_weighted_mean(
                     images,
                     lambda q, p=prefix: sum(s['description'].startswith(p)
                                             for s in main_steps(annotated[q])))
                 for name, prefix in STEP_TYPES}
        stats[ds] = {
            'counts':    counts,
            'mean':      image_weighted_mean(images, n_main),
            'types':     types,
            'n_qs':      sum(len(v) for v in images.values()),
            'n_images':  len(images),
        }
    return stats


# ── Panel a ──────────────────────────────────────────────────────────────────────

def dot_offsets(n, max_per_row=12, dx=0.052, dy=0.16):
    """Centred, row-wrapped offsets so a tall column (e.g. 48 dots) stays readable."""
    rows = max(1, math.ceil(n / max_per_row))
    per_row = [n // rows + (1 if i < n % rows else 0) for i in range(rows)]
    out = []
    for r, cnt in enumerate(per_row):
        y_off = (r - (rows - 1) / 2) * dy
        for i in range(cnt):
            out.append(((i - (cnt - 1) / 2) * dx, y_off))
    return out


def panel_a(ax, stats):
    for xi, ds in enumerate(DATASETS):
        st = stats[ds]
        buckets = defaultdict(list)
        for v in st['counts']:
            buckets[round(v, 3)].append(v)
        for value, vals in buckets.items():
            for (dxo, dyo) in dot_offsets(len(vals)):
                ax.plot(xi + dxo, value + dyo, 'o', color=DOT_COLOR[ds],
                        markersize=5.5, markeredgewidth=0, zorder=3)
        ax.hlines(st['mean'], xi - 0.42, xi + 0.42, color=MEAN_COLOR, linewidth=3, zorder=4)
        ax.text(xi + 0.46, st['mean'], f"{st['mean']:.2f}", va='center', ha='left',
                fontsize=15, color=MEAN_COLOR)

    hi = max(max(st['counts']) for st in stats.values())
    ax.set_xticks(range(len(DATASETS)))
    ax.set_xticklabels(
        [f"{ds}\n({stats[ds]['n_qs']} q, {stats[ds]['n_images']} img)"
         if DOT_UNIT == 'question' else f"{ds}\n({stats[ds]['n_images']} img)"
         for ds in DATASETS], fontsize=13)
    ax.set_ylabel('Reasoning-path steps', fontsize=14)
    ax.set_yticks(range(1, int(hi) + 1))
    ax.tick_params(axis='y', labelsize=14)
    ax.set_xlim(-0.62, len(DATASETS) - 1 + 0.95)
    ax.set_ylim(0.3, hi + 0.7)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID_COLOR, linewidth=1)
    ax.xaxis.grid(False)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)


# ── Panel b ──────────────────────────────────────────────────────────────────────

def panel_b(ax, stats):
    for xi, ds in enumerate(DATASETS):
        bottom = 0.0
        for name, _ in STEP_TYPES:
            h = stats[ds]['types'][name]
            ax.bar(xi, h, bottom=bottom, width=0.62, color=TYPE_COLOR[name],
                   edgecolor='none', zorder=3)
            if h > 0.12:                      # only label segments with room
                ax.text(xi, bottom + h / 2, f'{h:.2f}', ha='center', va='center',
                        fontsize=15, color='#1A1A1A', zorder=4)
            bottom += h

    top = max(sum(stats[ds]['types'].values()) for ds in DATASETS)
    ax.set_xticks(range(len(DATASETS)))
    ax.set_xticklabels(DATASETS, fontsize=15)
    ax.set_ylabel('Mean reasoning-path steps', fontsize=14)
    ax.set_ylim(0, top * 1.28)
    ax.tick_params(axis='y', labelsize=14)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID_COLOR, linewidth=1)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)

    handles = [plt.Rectangle((0, 0), 1, 1, color=TYPE_COLOR[n]) for n, _ in STEP_TYPES]
    ax.legend(handles, [n for n, _ in STEP_TYPES], loc='upper center',
              bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False,
              fontsize=13.5, handlelength=1.1, columnspacing=1.2, handletextpad=0.5)


# ── Panel c ──────────────────────────────────────────────────────────────────────

def panel_c(ax):
    ax.axis('off')
    xs = [0.0, 0.40, 0.58, 0.80, 1.0]          # label col left-aligned, numbers right-aligned
    y = 0.80
    for i, col in enumerate(TABLE_COLS):
        ax.text(xs[i], y, col, fontsize=15, fontweight='bold',
                ha='left' if i == 0 else 'right', va='center')
    ax.plot([0.0, 1.0], [y - 0.13, y - 0.13], color='#9A9A9A', linewidth=1.2)
    for r, row in enumerate(TABLE_ROWS):
        yy = y - 0.30 - r * 0.22
        for i, cell in enumerate(row):
            ax.text(xs[i], yy, cell, fontsize=15,
                    ha='left' if i == 0 else 'right', va='center')
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0, 1)


# ── Figure ───────────────────────────────────────────────────────────────────────

def panel_title(fig, ax, letter, text):
    ax.set_title(f'  {text}', loc='left', fontsize=16, fontweight='bold', pad=14)
    ax.annotate(letter, xy=(0, 1), xycoords='axes fraction',
                xytext=(-52, 16), textcoords='offset points',
                fontsize=17, fontweight='bold', va='bottom', ha='left')


def main():
    annotated = load_annotated()
    stats = collect(annotated)
    for ds in DATASETS:
        st = stats[ds]
        print(f"{ds}: {st['n_qs']} questions over {st['n_images']} images | "
              f"image-weighted mean MAIN steps = {st['mean']:.2f} | "
              + ', '.join(f"{n}={st['types'][n]:.2f}" for n, _ in STEP_TYPES))

    fig = plt.figure(figsize=(11, 6.6), dpi=200)
    gs = fig.add_gridspec(2, 2, height_ratios=[2.05, 1.0],
                          hspace=0.55, wspace=0.30,
                          left=0.085, right=0.965, top=0.90, bottom=0.05)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    panel_a(ax_a, stats)
    panel_b(ax_b, stats)
    panel_c(ax_c)
    panel_title(fig, ax_a, 'a', 'Reasoning-path distribution')
    panel_title(fig, ax_b, 'b', 'Reasoning step types')
    panel_title(fig, ax_c, 'c', 'Human rewrite of AIGen')

    for ext in ('pdf', 'png'):
        path = f'{OUT_BASE}.{ext}'
        fig.savefig(path)
        print(f'wrote {path}')
    plt.close(fig)


if __name__ == '__main__':
    main()
