#!/usr/bin/env python3
"""
make_l3_vs_support_plots.py

Two paired plots, HumanGen only, in the boxed format used by boxed_grid.png:

    left   native-question accuracy  vs  component-probe accuracy
    right  native-question accuracy  vs  component-oracle accuracy, i.e. the image plus
           the ground-truth component answers handed to the model

Everything is SENATE weighted: score each human-study participant's own question list,
then average those per-participant means uniformly. Probes are pooled within their
native question first, so a question with nine probes counts the same as one with four.

Eight VLMs, no human row -- humans answered only the native questions, so neither the
probe nor the oracle series has a human counterpart.

Run:
    conda run -n ai2thor3 python3 make_l3_vs_support_plots.py
"""

import os, math

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from analyze_reasoning_paths import DISPLAY, run_models, load_level
from make_paired_accuracy_plots import (participant_lists, senate, BOXED_MODELS,
                                        BOXED_FIGSIZE, BOXED_FONTS, BOXED_VALUE_FS,
                                        ROW_COLOR, GRID_COLOR, LINE_COLOR, stitch_row)
from l12_senate_table import probe_ids, l3_scores
from oracle_senate_tables import load_condition

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR    = os.path.join(SCRIPT_DIR, 'paired_accuracy_plots')
DATASET    = 'HumanGen'

# Display names deliberately avoid the level numbering.
SERIES = {
    'L3':        dict(marker='D', color='#C2651B', label='Native question'),
    'L1L2':      dict(marker='s', color='#1F4E79', label='Component probe'),
    'oracleimg': dict(marker='o', color='#2E6B34', label='Component oracle'),
}

# (file stem, unused title, second series, draw the human point)
PANELS = [('native_vs_probes', 'Native question vs. component probe',  'L1L2',      False),
          ('native_vs_oracle', 'Native question vs. component oracle', 'oracleimg', True)]

PAD = 9.0   # accuracy points of slack each side, so the value labels fit

# Both panels get the same axes box, sized in INCHES rather than as a figure fraction.
# Each figure is then only as wide as its own margins need, so the panel without model
# names is a narrower image -- otherwise its blank name margin shows up as a wide gutter
# between the two plots once they are stitched together.
BOX_W_IN     = 2.75   # axes width, identical in both panels
NAME_MARGIN  = 1.00   # left margin on the panel that carries the model names
PLAIN_MARGIN = 0.07   # left margin on the panel that does not
RIGHT_MARGIN = 0.05
BOX_TOP, BOX_BOTTOM = 0.875, 0.145   # figure fractions; both figures share a height
TITLE = '(HumanGen only)'            # sits above the corner series labels


def figure_for(show_names):
    """(figure, axes) whose axes box is BOX_W_IN wide whichever panel this is."""
    left_in = NAME_MARGIN if show_names else PLAIN_MARGIN
    fig_w   = left_in + BOX_W_IN + RIGHT_MARGIN
    fig, ax = plt.subplots(figsize=(fig_w, BOXED_FIGSIZE[1]), dpi=300)
    fig.subplots_adjust(left=left_in / fig_w,
                        right=(left_in + BOX_W_IN) / fig_w,
                        top=BOX_TOP, bottom=BOX_BOTTOM)
    return fig, ax


# ── Data ─────────────────────────────────────────────────────────────────────────

def model_series(lists, models):
    """{model: {'L3': (acc, n_q), 'L1L2': ..., 'oracleimg': ...}} for HumanGen."""
    probes = probe_ids()
    out = {}
    for m in models:
        l3  = load_level(m, 'L3')
        l12 = load_level(m, 'L12')
        orc = load_condition(m, 'L3-oracle-img')

        probe_score = l3_scores(probes, l12)     # probes pooled within their question
        scorers = {
            'L3':        lambda q, c, d=l3:  (d[q]['agg_credit'] if q in d else None),
            'L1L2':      lambda q, c, d=probe_score: d.get(q),
            'oracleimg': lambda q, c, d=orc: (d[q]['agg_credit'] if q in d else None),
        }
        cells = {}
        for key, fn in scorers.items():
            acc, _ = senate(lists, DATASET, None, fn)
            n = len({q for p in lists for q, _ in lists[p][DATASET] if fn(q, 0) is not None})
            cells[key] = (acc, n)
        out[DISPLAY.get(m, m)] = cells
    return out


# ── Plot ─────────────────────────────────────────────────────────────────────────

def draw_panel(ax, data, other, xlim, show_names, human_native=None,
               show_human_point=True):
    names = list(data)
    # the Humans row is always present, so the two panels stay row-aligned, even where
    # its point is suppressed
    labels = names + (['Humans'] if human_native is not None else [])
    ys = list(range(len(labels)))[::-1]
    f = BOXED_FONTS

    for y in ys:
        ax.axhline(y, color=ROW_COLOR, linewidth=0.8, zorder=0)

    # Humans answered only the native questions, so their row carries that single point,
    # with a dashed vertical so every model's native marker can be read against it.
    if human_native is not None and show_human_point:
        hx = 100 * human_native
        st = SERIES['L3']
        ax.axvline(hx, color=st['color'], linewidth=1.1, linestyle='--',
                   alpha=0.55, zorder=1)
        ax.plot(hx, ys[-1], marker=st['marker'], color=st['color'], markersize=9 * 0.7,
                markeredgecolor='white', markeredgewidth=0.7, zorder=3)
        ax.annotate(f'{hx:.1f}', (hx, ys[-1]), textcoords='offset points',
                    xytext=(7, 0), ha='left', va='center',
                    fontsize=BOXED_VALUE_FS, fontweight='bold',
                    color=st['color'], zorder=4, clip_on=False)

    for y, name in zip(ys, names):
        pair = [('L3', 100 * data[name]['L3'][0]),
                (other, 100 * data[name][other][0])]
        if not all(np.isfinite(x) for _, x in pair):
            continue
        xs = [x for _, x in pair]
        ax.plot(xs, [y, y], color=LINE_COLOR, linewidth=1.6,
                solid_capstyle='round', zorder=2)
        left_key = pair[int(np.argmin(xs))][0]
        for key, x in pair:
            st = SERIES[key]
            ax.plot(x, y, marker=st['marker'], color=st['color'], markersize=7.5 * 0.7,
                    markeredgecolor='white', markeredgewidth=0.7, zorder=3)
            outward = -1 if key == left_key else 1
            ax.annotate(f'{x:.1f}', (x, y), textcoords='offset points',
                        xytext=(7 * outward, 0),
                        ha='right' if outward < 0 else 'left', va='center',
                        fontsize=BOXED_VALUE_FS, color=st['color'], zorder=4,
                        clip_on=False)

    ax.set_yticks(ys)
    ax.set_yticklabels(labels if show_names else [''] * len(labels), fontsize=f['name'])
    if show_names and human_native is not None:
        ax.get_yticklabels()[-1].set_fontweight('bold')

    # Series names in the corners; the native question is always the lower of the two.
    # No "(n = ...)" here -- every series covers the same 58 questions for every model,
    # so the count goes in the caption rather than being repeated four times.
    for x, ha, key in ((0.015, 'left', 'L3'), (0.985, 'right', other)):
        ax.text(x, 1.004, SERIES[key]['label'], transform=ax.transAxes,
                ha=ha, va='bottom', fontsize=f['corner'], color=SERIES[key]['color'])

    ax.set_xlim(*xlim)
    ax.set_ylim(-0.8, len(labels) - 0.2)
    ax.set_xlabel('Accuracy (%)', fontsize=f['xlabel'])
    ax.xaxis.labelpad = 2
    ax.set_xticks([t for t in range(0, 101, 10) if t >= xlim[0]])
    ax.tick_params(axis='x', labelsize=f['xtick'], pad=1.5)
    ax.tick_params(axis='y', length=0, pad=1.5)
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, color=GRID_COLOR, linewidth=0.8)
    ax.yaxis.grid(False)
    for side in ('top', 'right', 'left', 'bottom'):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(0.8)
        ax.spines[side].set_color('0.35')

    # pad clears the corner series labels, which sit just above the axes
    ax.set_title(TITLE, fontsize=f['title'], color='black', pad=14)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    lists  = participant_lists()
    models = [m for m in run_models() if m in BOXED_MODELS and load_level(m, 'L3')]
    data   = model_series(lists, models)
    human_native, _ = senate(lists, DATASET, None, lambda q, c: c)
    print(f'human native accuracy (HumanGen, senate): {100 * human_native:.1f}%')

    vals = [100 * cells[k][0] for cells in data.values() for k in SERIES
            if np.isfinite(cells[k][0])]
    xlim = (math.floor((min(vals) - PAD) / 2) * 2, min(100 + PAD, 108))
    print(f'{len(models)} models, HumanGen only, shared x range {xlim}\n')

    w = max(len(n) for n in data) + 2
    print(f'{"":{w}}' + ''.join(f'{SERIES[k]["label"]:>22}' for k in SERIES))
    for name, cells in data.items():
        print(f'{name:{w}}' + ''.join(
            f'{100 * cells[k][0]:>16.1f}% (n={cells[k][1]})' for k in SERIES))

    paths = []
    for key, _, other, show_human in PANELS:
        show_names = (key == PANELS[0][0])
        fig, ax = figure_for(show_names)
        draw_panel(ax, data, other, xlim, show_names=show_names,
                   human_native=human_native, show_human_point=show_human)
        path = os.path.join(OUT_DIR, f'{key}.png')
        fig.savefig(path); plt.close(fig)
        print(f'wrote {path}')
        paths.append(path)

    stitch_row(paths, os.path.join(OUT_DIR, 'native_vs_support_grid.png'))


if __name__ == '__main__':
    main()
