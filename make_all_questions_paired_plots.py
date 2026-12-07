#!/usr/bin/env python3
"""
make_all_questions_paired_plots.py

A pair of boxed paired-accuracy panels, in the format of figure_crossover's panel (c),
showing all 15 VLMs:

    left    the human-study sample: only questions a participant answered, senate
            weighted (each of the 12 participants contributes one average). The human
            row is the baseline this comparison is built on.
    right   EVERY question in each dataset, weighted so that each image contributes
            equally (the L3s on an image split its weight). Humans never saw most of
            these questions, so that row is left blank -- it is kept only so the two
            panels stay row-aligned.

Only the left panel carries the model names; the right shares them.

Writes paired_accuracy_plots/all_questions_{human_sample,all_images,grid}.png

Run:
    conda run -n ai2thor3 python3 make_all_questions_paired_plots.py
"""

import os, math

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import make_paired_accuracy_plots as pap
from analyze_reasoning_paths import DISPLAY, run_models, load_level, dataset_accuracy

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR    = os.path.join(SCRIPT_DIR, 'paired_accuracy_plots')
DATASETS   = ['HumanGen', 'AIGen']

# axes box in inches, so the panel without model names is simply a narrower image
# rather than one with a wide blank gutter
BOX_W_IN     = 2.85
NAME_MARGIN  = 1.05
PLAIN_MARGIN = 0.07
RIGHT_MARGIN = 0.05
FIG_H        = 4.9
BOX_TOP, BOX_BOTTOM = 0.925, 0.105

PAD      = 11.0    # accuracy points of left-hand slack for the value labels
HI       = 108.0   # right limit: headroom for the AIGen labels in the mid nineties.
                   # draw_boxed_panel still stops the ticks at 100, so the axis never
                   # suggests an accuracy above it.
VALUE_FS = 6.0

TITLES = ('Questions seen by humans', 'All questions, image-weighted')


def figure_for(show_names):
    left_in = NAME_MARGIN if show_names else PLAIN_MARGIN
    fig_w   = left_in + BOX_W_IN + RIGHT_MARGIN
    fig, ax = plt.subplots(figsize=(fig_w, FIG_H), dpi=300)
    fig.subplots_adjust(left=left_in / fig_w,
                        right=(left_in + BOX_W_IN) / fig_w,
                        top=BOX_TOP, bottom=BOX_BOTTOM)
    return fig, ax


def all_image_rows(models, credits):
    """Right panel: every answered question, each image weighted equally."""
    rows = []
    for m in models:
        cells = {ds: (dataset_accuracy(credits[m], ds), 0) for ds in DATASETS}
        rows.append((DISPLAY.get(m, m), cells, False))
    # blank row so the panels line up; humans have no all-question accuracy
    rows.append(('Humans', {ds: (float('nan'), 0) for ds in DATASETS}, True))
    return rows


def question_counts(credits, models):
    """Distinct questions and images behind the right panel, for the corner labels."""
    out = {}
    for ds in DATASETS:
        qs = {q for m in models for q in credits[m] if q.startswith(ds)}
        out[ds] = (len(qs), len({q.split('-')[2] for q in qs}))
    return out


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    models  = [m for m in run_models() if load_level(m, 'L3')]
    credits = {m: load_level(m, 'L3') for m in models}
    lists   = pap.participant_lists()

    left  = pap.panel_rows(lists, None, models, credits)
    right = all_image_rows(models, credits)

    counts_l = pap.covered_counts(lists, None)
    counts_r = question_counts(credits, models)
    print(f'{len(models)} VLMs')
    print('  human sample : ' + ', '.join(f'{ds} {counts_l[ds]} questions' for ds in DATASETS))
    print('  all questions: ' + ', '.join(
        f'{ds} {counts_r[ds][0]} questions over {counts_r[ds][1]} images' for ds in DATASETS))

    vals = [100 * cells[ds][0] for rows in (left, right) for _, cells, _ in rows
            for ds in DATASETS if np.isfinite(cells[ds][0])]
    xlim = (math.floor((min(vals) - PAD) / 2) * 2, HI)
    print(f'  shared x range {xlim}\n')

    saved = (pap.XLIM, pap.VALUE_FS, pap.EDGE_PAD)
    pap.XLIM, pap.VALUE_FS, pap.EDGE_PAD = xlim, VALUE_FS, 0.0
    paths = []
    try:
        for stem, rows, title, counts, names in (
                ('human_sample', left,  TITLES[0], counts_l, True),
                ('all_images',   right, TITLES[1],
                 {ds: counts_r[ds][0] for ds in DATASETS}, False)):
            fig, ax = figure_for(names)
            pap.draw_boxed_panel(ax, rows, counts=counts, title=title)
            if not names:
                ax.set_yticklabels([''] * len(rows))
            path = os.path.join(OUT_DIR, f'all_questions_{stem}.png')
            fig.savefig(path)
            plt.close(fig)
            print(f'wrote {path}')
            paths.append(path)
    finally:
        pap.XLIM, pap.VALUE_FS, pap.EDGE_PAD = saved

    pap.stitch_row(paths, os.path.join(OUT_DIR, 'all_questions_grid.png'))

    w = max(len(r[0]) for r in left) + 2
    print(f'\n{"":{w}}{"human sample":>26}{"all questions":>26}')
    print(f'{"":{w}}' + ''.join(f'{ds:>13}' for ds in DATASETS) * 2)
    for (name, lc, _), (_, rc, _) in zip(left, right):
        line = f'{name:{w}}'
        for cells in (lc, rc):
            for ds in DATASETS:
                v = 100 * cells[ds][0]
                line += f'{v:>13.1f}' if np.isfinite(v) else f'{"--":>13}'
        print(line)


if __name__ == '__main__':
    main()
