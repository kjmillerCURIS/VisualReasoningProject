#!/usr/bin/env python3
"""
make_exploration_overlay_plot.py

The paired-accuracy plot, with the generator-model exploration overlaid on it.

Each VLM gets one row:

    orange diamond   its HumanGen accuracy, senate weighted over the 12 human
                     participants -- computed exactly as in make_paired_accuracy_plots
    blue circle      its AIGen accuracy, same weighting
    grey line        joins the two, so the HumanGen -> AIGen move reads at a glance
    green donuts     one per (generating model, prompt version) in the exploration,
                     i.e. its accuracy on each of those question sets

The donuts are drawn unfilled so that twenty-odd of them per row do not bury the two
markers that carry the original comparison. They are not labelled, for the same reason.

Exploration rows with fewer than MIN_N questions are dropped: a 3-question cell moves
by 33 points per question and would stretch the axis for no information.

The human row has no donuts -- the participants never saw the exploration questions.

A second panel "unskews the polls": for each VLM, the gap between its AIGen marker and
its (g2.5pro, v1) donut is treated as a calibration offset and added to ALL of that
VLM's donuts. The anchor donut then sits exactly on the AIGen marker, and the rest move
with it. The point is that AIGen is a different image set that was additionally filtered
for question rigour, not just for ambiguity and correctness, so its level is not
directly comparable to the exploration sets; pinning one exploration set to it makes the
remaining spread readable against a familiar reference.

The offset is per model and purely additive, so a shifted donut can land above 100 --
that is a real consequence of the recalibration rather than an accuracy, and the axis
runs past 100 to show it honestly.

Writes paired_accuracy_plots/exploration_overlay.png        (raw)
       paired_accuracy_plots/exploration_overlay_unskewed.png
       paired_accuracy_plots/exploration_overlay_grid.png   (the two stitched)

Run:
    /opt/miniconda3/envs/ai2thor3/bin/python3 make_exploration_overlay_plot.py
"""

import os, sys, glob, collections

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import make_paired_accuracy_plots as pap
import exploration_accuracy_table as eat
from analyze_reasoning_paths import DISPLAY
from data_utils import load_AIGenModelExploration

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR    = os.path.join(SCRIPT_DIR, 'paired_accuracy_plots')
OUT_PATH   = os.path.join(OUT_DIR, 'exploration_overlay.png')

MIN_N        = 10
GREEN        = '#2E8B57'
HARD_COLORS   = ['#B57EDC', '#000000', '#FF0000']      # the N_HARD hardest exploration sets: light violet, black, red
HARD_EXTRA_W = 0.8            # how much thicker the hard donuts are drawn
N_HARD       = 3
DONUT_SIZE   = 6.0
DONUT_WIDTH  = 1.3
# Axes sized in INCHES so only the left panel reserves room for the model names; the
# right one is simply a narrower image. Both share the axes height, so stitch_row lines
# the rows up exactly.
BOX_W_IN     = 5.15
NAME_LEFT    = 1.70
PLAIN_LEFT   = 0.10
RIGHT_MARGIN = 0.16
PANEL_H      = 5.40
TOP, BOTTOM  = 0.915, 0.112

ANCHOR = ('g2.5pro', 'v1')      # the exploration set pinned to the AIGen marker

# Donuts land exactly on 100.0 often enough that the default (40, 100) limit cuts them
# in half against the right spine, and the AIGen value labels then have nowhere to go.
# The axis runs a little past 100 for clearance; the ticks still stop at 100 so the
# scale never implies an accuracy above it.
XLIM_OVERRIDE = (40, 104)


def safe_name(model_id):
    """The jsonl stem the inference pipeline writes for this model id."""
    return model_id.split('/')[-1].replace(':', '_')


def exploration_accuracies():
    """{model_id: [(label, accuracy, n), ...]} over the kept exploration question sets."""
    *_, l3_to_generator = load_AIGenModelExploration(verbose=False)
    groups = collections.defaultdict(set)
    for l3_id, gen in l3_to_generator.items():
        groups[gen].add(l3_id)

    kept    = {g: ids for g, ids in groups.items() if len(ids) >= MIN_N}
    sizes = [len(kept[g]) for g in kept]
    print(f'mean size: {np.mean(sizes)}')
    print(f'median size: {np.median(sizes)}')
    print(f'min size: {np.amin(sizes)}')
    print(f'max size: {np.amax(sizes)}')
    print(f'upper quartile size: {np.percentile(sizes, 75)}')
    print(f'lower quartile size: {np.percentile(sizes, 25)}')
    print(f'upper decile size: {np.percentile(sizes, 90)}')
    print(f'lower decile size: {np.percentile(sizes, 10)}')
    dropped = {g: ids for g, ids in groups.items() if len(ids) < MIN_N}

    per_file = {os.path.splitext(os.path.basename(f))[0]: eat.load(f)
                for f in glob.glob(os.path.join(eat.RESULTS, '*.jsonl'))}

    out = {}
    for model_id in pap.BOXED_MODELS:
        stem = safe_name(model_id)
        if stem not in per_file:
            continue
        scored = per_file[stem]
        vals = []
        for gen in sorted(kept, key=lambda g: (g[0], eat.version_key(g[1]))):
            got = [scored[i] for i in kept[gen] if i in scored]
            if got:
                vals.append((f'{gen[0]} {gen[1]}', 100 * sum(got) / len(got), len(got)))
        out[model_id] = vals
    return out, kept, dropped


def panel_figure(show_names):
    """(fig, ax) whose axes box is BOX_W_IN wide whichever panel this is."""
    left_in = NAME_LEFT if show_names else PLAIN_LEFT
    fig_w   = left_in + BOX_W_IN + RIGHT_MARGIN
    fig, ax = plt.subplots(figsize=(fig_w, PANEL_H), dpi=300)
    fig.subplots_adjust(left=left_in / fig_w,
                        right=(left_in + BOX_W_IN) / fig_w,
                        top=TOP, bottom=BOTTOM)
    return fig, ax


def draw(ax, rows, donuts_by_label, title, show_names, legend, hard):
    saved = pap.XLIM
    pap.XLIM = XLIM_OVERRIDE
    try:
        pap.draw_panel(ax, rows, '')
    finally:
        pap.XLIM = saved
    ax.set_xticks(list(range(XLIM_OVERRIDE[0], 101, 10)))

    # The dashed verticals are the human-subject accuracies, one per dataset, and they
    # are the reference every row is read against -- so they get more weight here than
    # draw_panel's default. Done after the fact rather than in make_paired_accuracy_plots
    # so the figures that share that module keep their own styling.
    for ln in ax.lines:
        if ln.get_linestyle() in ('--', (0, (6.4, 1.6))):
            ln.set_linewidth(2.2)
            ln.set_alpha(0.75)

    # the donuts cluster where the AIGen labels sit, so the numbers need a backing
    for t in ax.texts:
        t.set_bbox(dict(facecolor='white', edgecolor='none', alpha=0.85,
                        boxstyle='square,pad=0.12'))
        t.set_zorder(6)

    ys = list(range(len(rows)))[::-1]
    for y, (label, _, is_human) in zip(ys, rows):
        if is_human:
            continue
        for name, acc in donuts_by_label.get(label, []):
            is_hard = name in hard
            ax.plot(acc, y, marker='o', markerfacecolor='none',
                    markeredgecolor=HARD_COLORS[hard[name]] if is_hard else GREEN,
                    markeredgewidth=DONUT_WIDTH + (HARD_EXTRA_W if is_hard else 0),
                    markersize=DONUT_SIZE, linestyle='none',
                    zorder=2.6 if is_hard else 2.5)

    if not show_names:
        ax.set_yticklabels([''] * len(rows))
    if legend:
        handles = [Line2D([], [], linestyle='none', marker=pap.STYLE['HumanGen']['marker'],
                          color=pap.STYLE['HumanGen']['color'], markersize=7,
                          markeredgecolor='white', label='HumanGen'),
                   Line2D([], [], linestyle='none', marker=pap.STYLE['AIGen']['marker'],
                          color=pap.STYLE['AIGen']['color'], markersize=7,
                          markeredgecolor='white', label='AIGen'),
                   Line2D([], [], linestyle='none', marker='o', markerfacecolor='none',
                          markeredgecolor=GREEN, markeredgewidth=DONUT_WIDTH,
                          markersize=DONUT_SIZE, label='one exploration set')
                   ]

        for name in hard:
            handles.append(Line2D([], [], linestyle='none', marker='o', markerfacecolor='none',
                                    markeredgecolor=HARD_COLORS[hard[name]],
                                    markeredgewidth=DONUT_WIDTH + HARD_EXTRA_W,
                                    markersize=DONUT_SIZE,
                                    label=f'{name} (one of the {N_HARD} hardest sets)'))

        ax.legend(handles=handles, loc='lower left', fontsize=8, frameon=True,
                  framealpha=0.95, borderpad=0.5, handletextpad=0.5)
    ax.set_title(title, fontsize=13, pad=8)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    lists   = pap.participant_lists()
    models  = list(pap.BOXED_MODELS)
    from analyze_reasoning_paths import load_level
    credits = {m: load_level(m, 'L3') for m in models}
    rows    = pap.panel_rows(lists, None, models, credits)

    donuts, kept, dropped = exploration_accuracies()
    print(f'{len(kept)} exploration question sets with n >= {MIN_N}')
    if dropped:
        print('dropped as too small: ' + ', '.join(
            f'{g[0]} {g[1]} (n={len(ids)})' for g, ids in sorted(dropped.items())))

    label_to_id = {DISPLAY.get(m, m): m for m in models}
    anchor_name = f'{ANCHOR[0]} {ANCHOR[1]}'

    raw, shifted, offsets = {}, {}, {}
    for label, cells, is_human in rows:
        if is_human:
            continue
        vals = donuts.get(label_to_id[label], [])
        raw[label] = [(n, a) for n, a, _ in vals]
        anchor = next((a for n, a, _ in vals if n == anchor_name), None)
        assert(anchor is not None)
        #if anchor is None:
        #    shifted[label] = raw[label]
        #    continue
        off = 100 * cells['AIGen'][0] - anchor
        offsets[label] = off
        shifted[label] = [(n, a + off) for n, a in raw[label]]

    print(f'\nunskew anchor: {anchor_name} pinned to each VLM\'s AIGen marker')
    print(f'{"model":22}{"AIGen":>8}{"anchor":>9}{"offset":>9}')
    for label in raw:
        if label in offsets:
            ag = 100 * dict((l, c) for l, c, _ in rows)[label]['AIGen'][0]
            print(f'{label:22}{ag:>8.1f}{ag - offsets[label]:>9.1f}{offsets[label]:>+9.1f}')

    # "hardest" is the lowest mean accuracy across the eight answerers -- a property of
    # the question set, not of any one model
    by_set = collections.defaultdict(list)
    for vals in raw.values():
        for name, acc in vals:
            by_set[name].append(acc)
    ranked = sorted(by_set, key=lambda k: sum(by_set[k]) / len(by_set[k]))
    hard = set(ranked[:N_HARD])
    hard = {name : i for i, name in enumerate(list(hard))}
    print(f'\n{N_HARD} hardest sets, by mean accuracy over the {len(raw)} VLMs:')
    for name in ranked[:N_HARD]:
        accs = by_set[name]
        print(f'   {name:22} mean {sum(accs) / len(accs):5.1f}   '
              f'range {min(accs):.1f}-{max(accs):.1f}')

    paths = []
    for stem, data, title, names, legend in (
            ('exploration_overlay',          raw,     'Raw accuracies', True,  True),
            ('exploration_overlay_unskewed', shifted, '"Unskew the polls"', False, False)):
        fig, ax = panel_figure(names)
        draw(ax, rows, data, title, names, legend, hard)
        path = os.path.join(OUT_DIR, f'{stem}.png')
        fig.savefig(path)
        plt.close(fig)
        print(f'wrote {path}')
        paths.append(path)

    grid = os.path.join(OUT_DIR, 'exploration_overlay_grid.png')
    pap.stitch_row(paths, grid)
    print(f'wrote {grid}')

    over = [a for v in shifted.values() for n, a in v if a > 100]
    if over:
        print(f'\n{len(over)} shifted donuts land above 100 '
              f'(max {max(over):.1f}) -- an artifact of the additive offset')


if __name__ == '__main__':
    main()
