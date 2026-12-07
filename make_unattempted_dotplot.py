#!/usr/bin/env python3
"""
make_unattempted_dotplot.py

The dot plot from fig2_demands panel (a), with the y axis swapped from MAIN_PATH step
count to L^U -- the S-probe's count of MAIN_PATH visual steps the model did not attempt,
averaged over its four trials. One dot per annotated question, exactly as in fig2; no
mean line.

Only GPT-6 Astra, since L^U is a per-model quantity (it comes from that model's own
ListVisualObservations output, not from the annotation).

L^U is a 4-trial mean, so values land on quarters rather than integers, and the
distribution is heavily zero-inflated -- 82 of 88 AIGen questions sit at exactly 0. The
dot packing below is therefore tighter than fig2's, or the stack at zero would swallow
the neighbouring values.

Run:
    conda run -n ai2thor3 python3 make_unattempted_dotplot.py
"""

import os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from analyze_reasoning_paths import (load_annotations, unattempted_vars, dataset_of,
                                     load_level, DISPLAY)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_BASE   = os.path.join(SCRIPT_DIR, 'unattempted_dotplot')

MODEL    = 'gpt-6-astra'
DATASETS = ['AIGen', 'HumanGen']          # same order as fig2_demands

DOT_COLOR  = {'AIGen': '#4A7BA7', 'HumanGen': '#C2651B'}
GRID_COLOR = '#D8D8D8'

# dot packing -- see the module docstring
MAX_PER_ROW = 18
DX, DY      = 0.038, 0.040
MARKERSIZE  = 4.0


def collect():
    """{dataset: {'vals': [L^U per question], 'n_images': int}}"""
    ann = load_annotations()
    ev  = load_level(MODEL, 'L3-list-obs-eval')
    out = {}
    for ds in DATASETS:
        vals, images = [], set()
        for q, steps in ann.items():
            if dataset_of(q) != ds:
                continue
            u = unattempted_vars(steps, ev.get(q))
            if u is None:                  # no S-probe judgement for this question
                continue
            vals.append(u['n_unatt'])
            images.add(q.split('-')[2])
        out[ds] = {'vals': vals, 'n_images': len(images)}
    return out


def dot_offsets(n, max_per_row=MAX_PER_ROW, dx=DX, dy=DY):
    """Centred, row-wrapped offsets (fig2_demands' layout, retuned for this y range)."""
    rows = max(1, int(np.ceil(n / max_per_row)))
    per_row = [n // rows + (1 if i < n % rows else 0) for i in range(rows)]
    out = []
    for r, cnt in enumerate(per_row):
        y_off = (r - (rows - 1) / 2) * dy
        for i in range(cnt):
            out.append(((i - (cnt - 1) / 2) * dx, y_off))
    return out


def main():
    stats = collect()
    for ds in DATASETS:
        v = np.array(stats[ds]['vals'])
        print(f'{ds}: {len(v)} questions over {stats[ds]["n_images"]} images | '
              f'mean={v.mean():.3f} median={np.median(v):.2f} max={v.max():.2f} '
              f'zeros={int((v == 0).sum())}')

    fig, ax = plt.subplots(figsize=(5.4, 5.2), dpi=200)

    for xi, ds in enumerate(DATASETS):
        buckets = defaultdict(list)
        for v in stats[ds]['vals']:
            buckets[round(v, 4)].append(v)
        for value, vals in buckets.items():
            for dxo, dyo in dot_offsets(len(vals)):
                ax.plot(xi + dxo, value + dyo, 'o', color=DOT_COLOR[ds],
                        markersize=MARKERSIZE, markeredgewidth=0, zorder=3)

    hi = max(max(stats[ds]['vals']) for ds in DATASETS)
    ax.set_xticks(range(len(DATASETS)))
    ax.set_xticklabels([f'{ds}\n({len(stats[ds]["vals"])} q, {stats[ds]["n_images"]} img)'
                        for ds in DATASETS], fontsize=13)
    ax.set_ylabel(r'$L^U$', fontsize=16)
    ax.set_yticks(np.arange(0, hi + 0.5, 0.5))
    ax.tick_params(axis='y', labelsize=13)
    ax.set_xlim(-0.62, len(DATASETS) - 1 + 0.62)
    ax.set_ylim(-0.18, hi + 0.22)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID_COLOR, linewidth=1)
    ax.xaxis.grid(False)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.set_title(DISPLAY.get(MODEL, MODEL), fontsize=15, pad=12)

    fig.tight_layout()
    for ext in ('pdf', 'png'):
        path = f'{OUT_BASE}.{ext}'
        fig.savefig(path)
        print(f'wrote {path}')
    plt.close(fig)


if __name__ == '__main__':
    main()
