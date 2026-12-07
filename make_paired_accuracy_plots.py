#!/usr/bin/env python3
"""
make_paired_accuracy_plots.py

Paired-accuracy plots: one row per VLM (humans last, at the bottom), with that row's
AIGen and HumanGen accuracy drawn as two markers joined by a horizontal line.

Accuracy is always SENATE weighted -- score each human-study participant's own question
list, then average those per-participant scores uniformly. A filter is applied by simply
restricting every participant's list; a participant left with nothing on one dataset
drops out of that dataset's average (and is reported as a reduced n).

Four panels are produced, each also written on its own:

    all         every question a participant answered
    L_w <= 2    annotated questions with explicitness-weighted main path length <= 2
    L_w > 2     annotated questions with L_w > 2
    4/3..7/3    annotated questions with 4/3 <= L_w <= 7/3 (inclusive)

Run:
    conda run -n ai2thor3 python3 make_paired_accuracy_plots.py
"""

import os, csv, math
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from analyze_reasoning_paths import (HUMAN_CSV, DISPLAY, run_models, load_level,
                                     load_annotations, annotation_vars, dataset_of,
                                     unattempted_vars)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR    = os.path.join(SCRIPT_DIR, 'paired_accuracy_plots')

DATASETS = ['HumanGen', 'AIGen']
XLIM     = (40, 100)

STYLE = {'AIGen':    dict(marker='o', color='#4A7BA7', label='AIGen'),
         'HumanGen': dict(marker='D', color='#C2651B', label='HumanGen')}
LINE_COLOR  = '#9AA5B1'
HUMAN_COLOR = '#111111'
GRID_COLOR  = '#DCDCDC'
ROW_COLOR   = '#ECECEC'   # faint per-row rule, for tracing a row back to its label
VALUE_FS    = 7           # printed accuracy next to each marker

# Predicates take k = 3 * L_w as an EXACT integer. L_w is a float sum of thirds, so
# comparing it directly is unsafe: 2/3 + 2/3 + 2/3 evaluates to 2.0000000000000004 and
# would fall on the wrong side of an "L_w <= 2" test.
PANELS = [('all',          '',                                None),
          ('Lw_le_2',      r'$L_w \leq 2$',                   lambda k: k <= 6),
          ('Lw_gt_2',      r'$L_w > 2$',                      lambda k: k > 6),
          ('Lw_4_3_to_7_3', r'$4/3 \leq L_w \leq 7/3$',       lambda k: 4 <= k <= 7)]


# ── Data ─────────────────────────────────────────────────────────────────────────

def participant_lists():
    """{participant: {dataset: [(qid, human_credit), ...]}} -- duplicates kept."""
    out = defaultdict(lambda: defaultdict(list))
    with open(HUMAN_CSV) as f:
        for r in csv.DictReader(f):
            out[r['participant_id']][dataset_of(r['question_id'])].append(
                (r['question_id'], int(r['credit'])))
    return out


def lw_thirds_by_question():
    """{question_id: k} where k = 3 * L_w, an exact integer (every step weight is a third)."""
    return {q: round(annotation_vars(steps)['n_main_w'] * 3)
            for q, steps in load_annotations().items()}


def keep_set(lw_thirds, predicate):
    """Question ids surviving the filter; None means 'no filter, keep everything'."""
    return None if predicate is None else {q for q, k in lw_thirds.items() if predicate(k)}


def senate(lists, dataset, keep, score_of):
    """Uniform mean over participants of each participant's own mean score.

    score_of(qid, human_credit) -> float or None (None = this model has no prediction).
    Returns (accuracy, n_participants_contributing).
    """
    per_participant = []
    for p in sorted(lists):
        vals = [s for qid, c in lists[p][dataset]
                if keep is None or qid in keep
                for s in [score_of(qid, c)] if s is not None]
        if vals:
            per_participant.append(float(np.mean(vals)))
    if not per_participant:
        return float('nan'), 0
    return float(np.mean(per_participant)), len(per_participant)


def panel_rows(lists, keep, models, credits):
    """[(label, {dataset: (acc, n)}, is_human), ...] -- VLMs in order, humans last."""
    rows = []
    for m in models:
        credit = credits[m]
        score = lambda qid, c, cr=credit: (cr[qid]['agg_credit'] if qid in cr else None)
        rows.append((DISPLAY.get(m, m),
                     {ds: senate(lists, ds, keep, score) for ds in DATASETS}, False))
    rows.append(('Humans',
                 {ds: senate(lists, ds, keep, lambda qid, c: c) for ds in DATASETS}, True))
    return rows


# ── Plot ─────────────────────────────────────────────────────────────────────────

EDGE_PAD = 5.0   # accuracy points from an axis limit at which a label is moved inward


def label_anchor(x, y):
    """Keep an off-scale value's label at the axis edge instead of out in the margin."""
    return (min(max(x, XLIM[0]), XLIM[1]), y)


def label_offset(x, outward):
    """Normally the label sits beside the marker, away from the connecting line. Near an
    axis limit there is no room, so it goes above the marker instead -- which also keeps
    it clear of the y tick labels."""
    if x < XLIM[0] + EDGE_PAD:
        return dict(xytext=(2, 8), ha='left', va='center')
    if x > XLIM[1] - EDGE_PAD:
        return dict(xytext=(-2, 8), ha='right', va='center')
    return dict(xytext=(7 * outward, 0),
                ha='right' if outward < 0 else 'left', va='center')


def draw_panel(ax, rows, title, value_label=None):
    ys = list(range(len(rows)))[::-1]        # first row at the top, humans at the bottom

    # one faint rule per row, and a dashed vertical through each human value so every
    # VLM marker can be read as "left of" or "right of" the humans at a glance
    for y in ys:
        ax.axhline(y, color=ROW_COLOR, linewidth=0.8, zorder=0)
    human = next((c for _, c, is_h in rows if is_h), None)
    if human:
        for ds in DATASETS:
            hx = 100 * human[ds][0]
            if np.isfinite(hx):
                ax.axvline(hx, color=STYLE[ds]['color'], linewidth=1.1,
                           linestyle='--', alpha=0.55, zorder=1)

    for y, (label, cells, is_human) in zip(ys, rows):
        xs = [100 * cells[ds][0] for ds in DATASETS]
        if not all(np.isfinite(xs)):
            continue
        ax.plot(xs, [y, y],
                color=HUMAN_COLOR if is_human else LINE_COLOR,
                linewidth=3.2 if is_human else 1.6,
                solid_capstyle='round', zorder=2)
        # the lower value is labelled to its left, the higher to its right, so the
        # numbers never sit on top of the connecting line
        left_ds = DATASETS[int(np.argmin(xs))]
        for ds, x in zip(DATASETS, xs):
            st = STYLE[ds]
            ax.plot(x, y, marker=st['marker'], color=st['color'],
                    markersize=9 if is_human else 7.5,
                    markeredgecolor='white', markeredgewidth=1.0, zorder=3)
            outward = -1 if ds == left_ds else 1
            txt = f'{x:.1f}' if value_label is None else value_label(label, ds, x)
            ax.annotate(txt, label_anchor(x, y), textcoords='offset points',
                        **label_offset(x, outward),
                        fontsize=VALUE_FS,
                        fontweight='bold' if is_human else 'normal',
                        color=st['color'], zorder=4, clip_on=False)

    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows],
                       fontsize=11,
                       fontweight=['normal', 'bold'][0])
    for tick, (_, _, is_human) in zip(ax.get_yticklabels(), rows):
        if is_human:
            tick.set_fontweight('bold')

    ax.set_xlim(*XLIM)
    ax.set_ylim(-0.8, len(rows) - 0.2)
    ax.set_xlabel('Accuracy (\\%)' if matplotlib.rcParams['text.usetex'] else 'Accuracy (%)',
                  fontsize=12)
    ax.set_title(title, fontsize=14, pad=10)
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, color=GRID_COLOR, linewidth=0.8)
    ax.yaxis.grid(False)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)


# ── Boxed variant (the format used by figure_crossover's panel c) ────────────────

# The crossing configurations. figure_crossover/make_panels.py shares this list.
BOXED_MODELS = [
    'qwen.qwen3-vl-235b-a22b',
    'us.anthropic.claude-sonnet-4-5-20250929-v1:0',
    'claude-opus-4-8',
    'gemini-2.5-pro',
    'gemini-3.1-pro-preview',
    'gemini-robotics-er-2-preview',
    'gemini-3.7-flash',
    'gpt-6-astra',
]

# Panel 1 is restricted to annotated questions so all three panels draw on the same pool.
BOXED_PANELS = [('all_annotated', 'All annotated questions', lambda k: True),
                ('Lw_le_2',       r'$L_w \leq 2$',           lambda k: k <= 6)]

BOXED_FIGSIZE = (3.3, 2.70)     # retained for figure_crossover, which imports it

# The boxed grid sizes its axes in INCHES so that only the leftmost panel reserves room
# for the model names; the others are simply narrower images, rather than carrying a
# blank gutter where their names would have gone.
BOXED_BOX_W_IN   = 3.05
BOXED_NAME_LEFT  = 1.45          # room for the longest model name
BOXED_PLAIN_LEFT = 0.07
BOXED_RIGHT      = 0.05
BOXED_HEIGHT     = 4.10          # taller than a crossover panel, to spread the rows
BOXED_TOP, BOXED_BOTTOM = 0.870, 0.125

# Type for the standalone grid, which is viewed much larger than figure_crossover's
# panel (c). Kept separate from BOXED_FONTS so the paper figure and the native-vs
# plots, which share those, are unaffected.
BOXED_GRID_FONTS = dict(name=9.5, xlabel=10.5, xtick=9.0, corner=10.5, title=12.0,
                        marker_scale=1.0)
BOXED_GRID_VALUE_FS = 8.5
BOXED_FONTS   = dict(name=6.5, xlabel=7.5, xtick=6.5, corner=7.5, title=8.5,
                     marker_scale=0.7)
BOXED_VALUE_FS = 6.0
BOXED_PAD      = 17.0  # accuracy points of left-hand slack, to fit the value labels
BOXED_HI       = 114.0 # right limit; ticks still stop at 100 (see boxed_xlim)


def boxed_figure(show_names, height=None):
    """(figure, axes) whose axes box is BOXED_BOX_W_IN wide whichever panel this is."""
    left_in = BOXED_NAME_LEFT if show_names else BOXED_PLAIN_LEFT
    fig_w   = left_in + BOXED_BOX_W_IN + BOXED_RIGHT
    fig, ax = plt.subplots(figsize=(fig_w, height or BOXED_HEIGHT), dpi=300)
    fig.subplots_adjust(left=left_in / fig_w,
                        right=(left_in + BOXED_BOX_W_IN) / fig_w,
                        top=BOXED_TOP, bottom=BOXED_BOTTOM)
    return fig, ax


def draw_boxed_panel(ax, rows, counts=None, title=None, fonts=None,
                     value_label=None, divider_after=None):
    """draw_panel plus the crossover figure's styling: a full box instead of open
    spines, the dataset names in the top corners rather than a legend, and smaller
    markers and type. `counts` adds "(n = N)" to each corner label.
    """
    f = {**BOXED_FONTS, **(fonts or {})}
    draw_panel(ax, rows, '', value_label=value_label)

    for side in ('top', 'right', 'left', 'bottom'):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(0.8)
        ax.spines[side].set_color('0.35')

    for x, ha, ds in ((0.015, 'left', 'HumanGen'), (0.985, 'right', 'AIGen')):
        label = ds if counts is None else f'{ds} (n = {counts[ds]})'
        ax.text(x, 1.004, label, transform=ax.transAxes, ha=ha, va='bottom',
                fontsize=f['corner'], color=STYLE[ds]['color'])

    for ln in ax.lines:                       # markers only, not the connectors
        if ln.get_marker() not in ('', ' ', 'None', None):
            ln.set_markersize(ln.get_markersize() * f['marker_scale'])
            ln.set_markeredgewidth(0.7)

    # A rule between two blocks of rows, e.g. non-crossing vs crossing models. Rows run
    # top-down from y = len-1, so the gap below row index i sits at y = len-i-1.5.
    # Drawn in FIGURE coordinates so it spans the model-name margin too, not just the
    # axes; the panels share a height and axes rectangle, so the segments line up into
    # one continuous rule once stitch_row puts them side by side.
    if divider_after is not None:
        y_data = len(rows) - divider_after - 1.5
        lo, hi = ax.get_ylim()
        box = ax.get_position()
        y_fig = box.y0 + (y_data - lo) / (hi - lo) * box.height
        fig = ax.get_figure()
        fig.add_artist(plt.Line2D([0, 1], [y_fig, y_fig], transform=fig.transFigure,
                                  color='black', linewidth=1.0, zorder=5))

    for t in ax.get_yticklabels():
        t.set_fontsize(f['name'])
    ax.xaxis.label.set_fontsize(f['xlabel'])
    ax.xaxis.labelpad = 2
    ax.set_xticks([t for t in range(0, 101, 10) if t >= XLIM[0]])
    ax.tick_params(axis='x', labelsize=f['xtick'], pad=1.5)
    ax.tick_params(axis='y', length=0, pad=1.5)
    if title:
        # clear the corner labels, which sit just above the axes and scale with the
        # font set -- a fixed pad collides with them once the type gets bigger
        ax.set_title(title, fontsize=f['title'], pad=f['corner'] + 9)


def boxed_xlim(all_rows):
    """One x range wide enough for every panel, with room on both sides for the labels.

    The right limit runs past 100 purely as label headroom -- the L^U panel's AIGen
    values sit in the mid nineties and their "(n = ...)" line needs somewhere to go. The
    ticks stop at 100 so the axis never suggests an accuracy above it.
    """
    vals = [100 * cells[ds][0] for rows in all_rows for _, cells, _ in rows
            for ds in DATASETS if np.isfinite(cells[ds][0])]
    lo = math.floor((min(vals) - BOXED_PAD) / 2) * 2
    return (lo, BOXED_HI)


def covered_counts(lists, keep):
    """Distinct questions per dataset that survive `keep` AND that someone answered."""
    return {ds: len({q for p in lists for q, _ in lists[p][ds]
                     if keep is None or q in keep}) for ds in DATASETS}


def lu_zero_panel(lists, models, credits):
    """L^U = 0 panel: keep, per model, the questions where the S-probe found that model
    attempted every MAIN-path visual step.

    The filter is model-specific, so there is no shared question set to put in the corner
    labels and no defensible filter for humans. Each row therefore carries its own counts
    in the value labels, and the human row is omitted.
    """
    ann  = load_annotations()
    rows, counts = [], {}
    for m in models:
        ev   = load_level(m, 'L3-list-obs-eval')
        keep = {q for q, steps in ann.items()
                for u in [unattempted_vars(steps, ev.get(q))]
                if u is not None and u['n_unatt'] == 0}
        credit = credits[m]
        score  = lambda qid, c, cr=credit: (cr[qid]['agg_credit'] if qid in cr else None)
        name   = DISPLAY.get(m, m)
        rows.append((name, {ds: senate(lists, ds, keep, score) for ds in DATASETS}, False))
        counts[name] = covered_counts(lists, keep)
    # Blank placeholder so this panel has the same rows, and so the same row spacing and
    # alignment, as the others. L^U is model-specific and has no human analogue, and
    # draw_panel skips non-finite rows, so this contributes nothing but its empty slot.
    rows.append(('', {ds: (float('nan'), 0) for ds in DATASETS}, True))
    return rows, counts


def build_boxed_plots(lists, lw, credits):
    """The crossover-figure format, over all annotated questions / L_w <= 2 / L^U = 0."""
    models = [m for m in run_models() if m in BOXED_MODELS and m in credits]
    panels = []
    for key, title, predicate in BOXED_PANELS:
        keep = keep_set(lw, predicate)
        rows = panel_rows(lists, keep, models, credits)
        panels.append((key, title, rows, covered_counts(lists, keep), None))

    # L^U is per model, so this panel labels each row instead of the corners
    lu_rows, lu_counts = lu_zero_panel(lists, models, credits)
    lu_label = lambda name, ds, x: f'{x:.1f}\n(n = {lu_counts[name][ds]})'
    panels.append(('LU_eq_0', r'$L^U = 0$', lu_rows, None, lu_label))

    # every panel shares one axis, so a marker's position means the same thing throughout
    global XLIM, VALUE_FS, EDGE_PAD
    saved = (XLIM, VALUE_FS, EDGE_PAD)
    XLIM = boxed_xlim([p[2] for p in panels])
    VALUE_FS, EDGE_PAD = BOXED_GRID_VALUE_FS, 0.0
    print(f'\nboxed panels: {len(models)} models, shared x range {XLIM}')

    paths = []
    try:
        for i, (key, title, rows, counts, value_label) in enumerate(panels):
            show_names = (i == 0)          # the other panels share the leftmost's names
            fig, ax = boxed_figure(show_names)
            draw_boxed_panel(ax, rows, counts=counts, title=title,
                             fonts=BOXED_GRID_FONTS, value_label=value_label)
            if not show_names:
                ax.set_yticklabels([''] * len(rows))
            path = os.path.join(OUT_DIR, f'boxed_{key}.png')
            fig.savefig(path); plt.close(fig)
            note = ('per-row n' if counts is None
                    else ', '.join(f'{ds} n={counts[ds]}' for ds in DATASETS))
            print(f'wrote {path}   {note}')
            paths.append(path)
    finally:
        XLIM, VALUE_FS, EDGE_PAD = saved

    stitch_row(paths, os.path.join(OUT_DIR, 'boxed_grid.png'))


def build_reasoning_first_grid(lists, credits, subset=None,
                               stem='boxed_reasoningfirst'):
    """Baseline vs --reasoningFirst, side by side, over ALL questions.

    Same boxed format and same senate weighting as the other grids; the only difference
    between the panels is which inference condition the VLM rows are read from. The
    human row is identical in both -- participants answered each question once, and
    there is no human analogue of the prompt change -- so it serves as a fixed reference
    rather than a second measurement.
    """
    subset = BOXED_MODELS if subset is None else subset
    # Non-crossing models first, then the BOXED_MODELS set, each in run_models() order.
    # That way the crossing models occupy the same relative order, and the same bottom
    # block, as in the 8-model version of this figure.
    ordered = [m for m in run_models() if m not in BOXED_MODELS] + \
              [m for m in run_models() if m in BOXED_MODELS]
    models = [m for m in ordered if m in subset and m in credits]
    rf = {m: load_level(m, 'L3reasoningFirst') for m in models}
    missing = [m for m in models if not rf[m]]
    if missing:
        print(f'  skipping {stem}, no reasoningFirst results for: '
              + ', '.join(DISPLAY.get(m, m) for m in missing))
        return
    # keep the row pitch constant as the model count changes
    height = BOXED_HEIGHT * (len(models) + 1) / (len(BOXED_MODELS) + 1)
    panels = [('baseline', 'Answer first', credits),
              ('reasoningfirst', 'Reasoning first', rf)]

    rows_by_key = {k: panel_rows(lists, None, models, c) for k, _, c in panels}
    # index of the last non-crossing model, when this figure mixes the two groups
    n_other = sum(1 for m in models if m not in BOXED_MODELS)
    divider = n_other - 1 if 0 < n_other < len(models) else None
    counts = {k: covered_counts(lists, None) for k, _, _ in panels}

    global XLIM, VALUE_FS, EDGE_PAD
    saved = (XLIM, VALUE_FS, EDGE_PAD)
    vals = [100 * cells[ds][0] for rows in rows_by_key.values() for _, cells, _ in rows
            for ds in DATASETS if np.isfinite(cells[ds][0])]
    XLIM = (math.floor((min(vals) - BOXED_PAD) / 2) * 2, BOXED_HI)
    VALUE_FS, EDGE_PAD = BOXED_GRID_VALUE_FS, 0.0
    print(f'\n{stem}: {len(models)} models, shared x range {XLIM}')

    paths = []
    try:
        for i, (key, title, _) in enumerate(panels):
            show_names = (i == 0)
            fig, ax = boxed_figure(show_names, height=height)
            draw_boxed_panel(ax, rows_by_key[key], counts=counts[key], title=title,
                             fonts=BOXED_GRID_FONTS, divider_after=divider)
            if not show_names:
                ax.set_yticklabels([''] * len(rows_by_key[key]))
            path = os.path.join(OUT_DIR, f'{stem}_{key}.png')
            fig.savefig(path); plt.close(fig)
            print(f'wrote {path}')
            paths.append(path)
    finally:
        XLIM, VALUE_FS, EDGE_PAD = saved

    stitch_row(paths, os.path.join(OUT_DIR, f'{stem}_grid.png'))

    w = max(len(r[0]) for r in rows_by_key['baseline']) + 2
    print(f'\n{"":{w}}' + ''.join(f'{ds + " base":>16}{ds + " RF":>14}' for ds in DATASETS))
    for (name, cb, _), (_, cr, _) in zip(rows_by_key['baseline'], rows_by_key['reasoningfirst']):
        line = f'{name:{w}}'
        for ds in DATASETS:
            line += f'{100 * cb[ds][0]:>15.1f}%{100 * cr[ds][0]:>13.1f}%'
        print(line)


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


def legend_handles():
    h = [plt.Line2D([], [], linestyle='none', markeredgecolor='white', markeredgewidth=1.0,
                    marker=STYLE[ds]['marker'], color=STYLE[ds]['color'],
                    markersize=8, label=ds) for ds in DATASETS]
    h.append(plt.Line2D([], [], color=HUMAN_COLOR, linewidth=3.2, label='Humans'))
    return h


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    lists  = participant_lists()
    lw     = lw_thirds_by_question()
    models = [m for m in run_models() if load_level(m, 'L3')]
    credits = {m: load_level(m, 'L3') for m in models}

    panels = []
    for key, title, predicate in PANELS:
        keep = keep_set(lw, predicate)
        rows = panel_rows(lists, keep, models, credits)
        panels.append((key, title, rows))

        n_q = {ds: len({q for p in lists for q, _ in lists[p][ds]
                        if keep is None or q in keep}) for ds in DATASETS}
        print(f'\n=== {title} === '
              + ' | '.join(f'{ds}: {n_q[ds]} questions' for ds in DATASETS))
        w = max(len(r[0]) for r in rows) + 2
        print(f'{"":{w}}' + ''.join(f'{ds:>20}' for ds in DATASETS))
        for label, cells, _ in rows:
            print(f'{label:{w}}' + ''.join(
                f'{100 * cells[ds][0]:>14.1f}%  (n={cells[ds][1]:>2})' for ds in DATASETS))

        fig, ax = plt.subplots(figsize=(7.2, 6.4), dpi=200)
        draw_panel(ax, rows, title)
        fig.legend(handles=legend_handles(), loc='lower center', ncol=3,
                   frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.0))
        fig.tight_layout(rect=(0, 0.055, 1, 1))
        path = os.path.join(OUT_DIR, f'paired_accuracy_{key}.png')
        fig.savefig(path); plt.close(fig)
        print(f'wrote {path}')

    fig, axes = plt.subplots(1, len(panels), figsize=(6.2 * len(panels), 6.6),
                             dpi=200, sharey=True)
    for ax, (_, title, rows) in zip(axes, panels):
        draw_panel(ax, rows, title)
    for ax in axes[1:]:
        ax.tick_params(axis='y', length=0)
    fig.legend(handles=legend_handles(), loc='lower center', ncol=3,
               frameon=False, fontsize=11, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.055, 1, 1))
    path = os.path.join(OUT_DIR, 'paired_accuracy_grid.png')
    fig.savefig(path); plt.close(fig)
    print(f'\nwrote {path}')

    build_boxed_plots(lists, lw, credits)
    build_reasoning_first_grid(lists, credits)            # the 8 crossing models
    build_reasoning_first_grid(lists, credits,            # all 15
                               subset=set(run_models()),
                               stem='boxed_reasoningfirst_all')


if __name__ == '__main__':
    main()
