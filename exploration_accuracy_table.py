#!/usr/bin/env python3
"""
exploration_accuracy_table.py

Accuracy on the generator-model exploration questions, broken down by WHICH GENERATOR
wrote the question: one row per (generating model, prompt version), one column per
inferring model.

The two axes are the point of the table. A column is a VLM answering; a row is a VLM
(and prompt) having asked. The eight inferring models are the same eight that generated,
so the diagonal is each model answering its own questions -- which is not an independent
comparison and should be read as such.

Every (generating model, prompt version) is reported on its own. Nothing is pooled: no
all-generators average, and v1 and v2 are never combined, because a generator's two
prompt versions produce different questions on different subsets of the images and an
average over them would not describe either.

Reads UniversalVLMInferenceResults/AIGenModelExploration/L3/full_results/*.jsonl under
the usual conventions: duplicate example_ids deduped keeping the LAST, ERROR rows
dropped. Accuracy is the mean of agg_credit, i.e. the mean over trials of whether the
model picked the correct option, so it already accounts for the A/B flip.

Partial sweeps are fine: only the models with a file present are shown, and the row's
n is per generator, so a column that is still filling in reports fewer answered.

Run:
    /opt/miniconda3/envs/ai2thor3/bin/python3 exploration_accuracy_table.py
"""

import os, sys, json, glob, textwrap, collections

from data_utils import load_AIGenModelExploration

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS    = os.path.join(SCRIPT_DIR, 'UniversalVLMInferenceResults',
                          'AIGenModelExploration', 'L3', 'full_results')

# short column headings, in the order the sweep runs them
DISPLAY = {
    'gpt-6-astra':                                  'astra',
    'qwen.qwen3-vl-235b-a22b':                      'qwen',
    'us.anthropic.claude-sonnet-4-5-20250929-v1_0': 'sonnet4.5',
    'claude-opus-4-8':                              'opus4.8',
    'gemini-2.5-pro':                               'g2.5pro',
    'gemini-3.1-pro-preview':                       'g3.1pro',
    'gemini-robotics-er-2-preview':                 'groboticser2',
    'gemini-3.7-flash':                             'g3.7flash',
}
COL_ORDER = list(DISPLAY)

# Prompt versions in the order they are worth reading, not alphabetically: v1 is the
# baseline, v2 its rewrite, and v1nocap is v1 with the caption removed -- so v1nocap
# belongs beside v1 conceptually but last, as the ablation.
VERSION_ORDER = ['v1', 'v2', 'v1nocap']


BOLD, RESET = '\033[1m', '\033[0m'


# ── The rebuttal table ──────────────────────────────────────────────────────────
#
# A second, differently shaped table, written for the rebuttal: one row per INFERRING
# VLM (the generators are summarised away), so that the new question sets can be read
# against the two datasets in the paper.
#
#   HumanGen / AIGen           senate weighted exactly as in make_paired_accuracy_plots,
#                              i.e. score each human participant's own question list and
#                              average those scores uniformly over participants
#   Mean[generators] / SD      over the eight generating models, UNIFORMLY -- a set of 11
#                              questions counts as much as one of 40, because the unit of
#                              interest is the generator, not the question
#   Gemini 2.5 Pro             that one generator's current-prompt set on its own. It is
#                              the closest thing to AIGen among the new sets (same
#                              generator, same prompt), so the gap between this column
#                              and the AIGen column is whatever the change of image set
#                              and filtering did, with generator and prompt held fixed.
#
# Humans are blank after the first two columns: the participants never saw any of the
# new questions.

REBUTTAL_DIR = os.path.join(SCRIPT_DIR, 'rebuttal_assets')
REBUTTAL_TEX = os.path.join(REBUTTAL_DIR, 'generator_comparison_table.tex')
GENPROMPT_TEX = os.path.join(REBUTTAL_DIR, 'generator_prompt_table.tex')

# A cell computed on a handful of questions moves by ten points per question, so it is
# left out of its row's mean and SD rather than reported.
MIN_N_REBUTTAL = 10

# (prompt version, how the rebuttal names it)
REB_VERSIONS = [('v1',      'current prompt'),
                ('v1nocap', 'current prompt w/o caption'),
                ('v2',      'enhanced prompt')]

# the single (generator, version) set broken out in the last column
ANCHOR       = ('g2.5pro', 'v1')
ANCHOR_LABEL = 'Gemini 2.5 Pro'

REB_COLS = ['HumanGen', 'AIGen']
for _v, _name in REB_VERSIONS:
    REB_COLS += [f'Mean[generators] ({_name})', f'SD[generators] ({_name})']
REB_COLS += [f'{ANCHOR_LABEL} ({dict(REB_VERSIONS)[ANCHOR[1]]})']

# The terminal table prints the tex table's column names verbatim, so the two can be
# read against each other. The names are far wider than their numbers, so they are
# word-wrapped over as many header lines as they need -- never breaking a word, which
# makes 'Mean[generators]' the narrowest a column can be.
REB_WRAP = 16


def safe_name(model_id):
    """The jsonl stem the inference pipeline writes for this model id."""
    return model_id.split('/')[-1].replace(':', '_')


def inferring_vlms():
    """The VLMs run on the new question sets, in the paper's row order."""
    import make_paired_accuracy_plots as pap
    from analyze_reasoning_paths import run_models
    return [m for m in run_models() if m in pap.BOXED_MODELS]


def group_acc(scored, ids):
    """One VLM's accuracy on one (generator, version) set, or None if too thin."""
    got = [scored[i] for i in ids if i in scored]
    if len(got) < MIN_N_REBUTTAL:
        return None
    return 100 * sum(got) / len(got)


# ── Rendering, shared by the rebuttal tables ────────────────────────────────────
#
# Both tables are drawn twice, once for the terminal and once for LaTeX, from the same
# list of rows -- so the column names, the row order and the dashes cannot drift apart
# between what is read on screen and what goes into the rebuttal.

def fmt(v):
    return '-' if v is None else f'{v:.1f}'


def wrap_header(name, width=REB_WRAP):
    """A column name as its header lines, wrapped on spaces only."""
    return textwrap.wrap(name, width=width, break_long_words=False) or ['']


def print_grid(intro, col_names, body, double_before=None):
    """The LaTeX table in the terminal: same column names, same numbers, gridlines.

    body is [(row label, [cell strings]), ...]; double_before is the index of a row to
    set off with a double rule instead of a single one.
    """
    heads  = [['']] + [wrap_header(h) for h in col_names]
    cells  = [[label] + list(vals) for label, vals in body]
    widths = [max([len(l) for l in heads[i]] + [len(r[i]) for r in cells])
              for i in range(len(heads))]
    depth  = max(len(h) for h in heads)

    def rule(left, mid, right, fill='─'):
        return left + mid.join(fill * (w + 2) for w in widths) + right

    def line(row, header):
        out = [f' {c:^{w}} ' if header else
               (f' {c:<{w}} ' if i == 0 else f' {c:>{w}} ')
               for i, (c, w) in enumerate(zip(row, widths))]
        return '│' + '│'.join(out) + '│'

    thick = lambda: rule('╞', '╪', '╡', '═')

    print(f'\n\n{intro}')
    print(rule('┌', '┬', '┐'))
    # header lines sit at the bottom of the header block, so the last line of every
    # column name is against the rule whether that name took one line or three
    for d in range(depth):
        print(line([h[d - depth + len(h)] if d >= depth - len(h) else ''
                    for h in heads], True))
    print(thick())
    for k, row in enumerate(cells):
        if k:
            print(thick() if k == double_before else rule('├', '┼', '┤'))
        print(line(row, False))
    print(rule('└', '┴', '┘'))


def tex_header(name):
    """'Mean[generators] (current prompt)' -> a two-line heading.

    \\shortstack, not \\makecell: shortstack is plain LaTeX and needs no package, while
    makecell must be loaded in the preamble. When it is not, LaTeX reports an undefined
    control sequence, carries on, and the \\\\ inside the argument then breaks the table
    ROW instead of the line -- every second line cascades down the left of the table and
    the header is destroyed. Not worth the dependency for a two-line heading.
    """
    if ' (' in name:
        head, tail = name.split(' (', 1)
        return r'\shortstack{%s\\(%s}' % (head, tail)
    return name


def write_tex(path, col_names, body, caption, label, midrule_before=None):
    """The same rows as a booktabs table, sized to the text width."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    lines = [
        '% generated by exploration_accuracy_table.py -- do not hand-edit',
        '% requires: booktabs, graphicx',
        r'\begin{table}[t]',
        r'\centering',
        r'\setlength{\tabcolsep}{4pt}',
        r'\resizebox{\textwidth}{!}{%',
        r'\begin{tabular}{l' + 'c' * len(col_names) + '}',
        r'\toprule',
        ' & '.join([''] + [tex_header(h) for h in col_names]) + r' \\',
        r'\midrule',
    ]
    for k, (row_label, vals) in enumerate(body):
        if k == midrule_before:
            lines.append(r'\midrule')
        lines.append(' & '.join([row_label] + list(vals)) + r' \\')
    lines += [
        r'\bottomrule',
        r'\end{tabular}}',
        r'\caption{%s}' % caption,
        r'\label{%s}' % label,
        r'\end{table}',
    ]
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'\nwrote {path}')


# ── Table 1: one row per inferring VLM ──────────────────────────────────────────

def rebuttal_rows(per_model, group_ids):
    """([(row label, [9 values or None]), ...], {version: [n generators]}, ...)."""
    import numpy as np
    import make_paired_accuracy_plots as pap
    from analyze_reasoning_paths import DISPLAY as FULL_DISPLAY, load_level

    models  = inferring_vlms()
    lists   = pap.participant_lists()
    credits = {m: load_level(m, 'L3') for m in models}
    senate  = {label: cells
               for label, cells, _ in pap.panel_rows(lists, None, models, credits)}

    generators = sorted({g for g, _ in group_ids})

    rows, used, seen = [], collections.defaultdict(list), collections.defaultdict(set)
    for m in models:
        label  = FULL_DISPLAY.get(m, m)
        scored = per_model.get(safe_name(m), {})
        cells  = [100 * senate[label]['HumanGen'][0], 100 * senate[label]['AIGen'][0]]
        for version, _ in REB_VERSIONS:
            accs = []
            for g in generators:
                a = group_acc(scored, group_ids.get((g, version), set()))
                if a is not None:
                    accs.append(a)
                    seen[version].add(g)
            used[version].append(len(accs))
            cells.append(float(np.mean(accs)) if accs else None)
            # sample SD: the eight generators stand in for the generators one could
            # have used, and a single surviving set has no spread to report
            cells.append(float(np.std(accs, ddof=1)) if len(accs) > 1 else None)
        cells.append(group_acc(scored, group_ids.get(ANCHOR, set())))
        rows.append((label, cells))

    human = senate['Humans']
    rows.append(('Humans', [100 * human['HumanGen'][0], 100 * human['AIGen'][0]]
                 + [None] * (len(REB_COLS) - 2)))

    # a generator that contributed to no row at all, and why: either it wrote too few
    # usable questions under that prompt, or it refused every image and wrote none
    left_out = {v: [(g, len(group_ids.get((g, v), ())))
                    for g in generators if g not in seen[v]]
                for v, _ in REB_VERSIONS}
    return rows, used, generators, left_out


def report_rebuttal(per_model, group_ids):
    rows, used, generators, left_out = rebuttal_rows(per_model, group_ids)
    body = [(label, [fmt(v) for v in cells]) for label, cells in rows]
    print_grid(f'Accuracy by inferring VLM: the paper\'s two datasets, then the new '
               f'question sets\nsummarised over the {len(generators)} generating models '
               f'(uniform mean, sets with n < {MIN_N_REBUTTAL} left out)',
               REB_COLS, body, double_before=len(body) - 1)
    for version, _ in REB_VERSIONS:
        ns = used[version]
        span = f'{min(ns)}' if min(ns) == max(ns) else f'{min(ns)}-{max(ns)}'
        out = ', '.join(f'{g} (n={n})' for g, n in left_out[version])
        print(f'{version:>10}: {span} of {len(generators)} generating models entered '
              f'each mean and SD' + (f'; left out: {out}' if out else ''))

    write_tex(
        REBUTTAL_TEX, REB_COLS, body,
        r'Accuracy (\%%) on the two datasets in the paper and on the new, per-generator '
        r'question sets. HumanGen and AIGen are senate weighted over the human-study '
        r'participants. The Mean and SD columns are taken uniformly over the %d '
        r'generating models, so every generator counts equally regardless of how many '
        r'questions it produced; a generator whose set has fewer than %d questions '
        r'answered is left out of that row. The last column is one generating model and '
        r'prompt on its own, holding both fixed against AIGen. Human subjects were never '
        r'shown the new questions.' % (len(generators), MIN_N_REBUTTAL),
        'tab:generator_comparison', midrule_before=len(body) - 1)


# ── Table 2: one row per GENERATING model, one column per prompt ────────────────
#
# The transpose of the summary columns above: here the generator is the unit and the
# inferring VLMs are averaged away, uniformly, so a question set is described by how
# hard it was for VLMs in general rather than for any one of them.

def generator_prompt_rows(per_model, group_ids):
    """([(generator label, [one value or None per prompt version]), ...], n per cell)."""
    import numpy as np
    from analyze_reasoning_paths import DISPLAY as FULL_DISPLAY

    vlms   = inferring_vlms()
    scored = {m: per_model.get(safe_name(m), {}) for m in vlms}

    # generators are named as the inferring VLMs are (the eight are the same eight
    # models), and ordered the same way -- except that the ANCHOR generator is hoisted
    # to the first row: (g2.5pro, v1) is the new set closest to AIGen, same generator and
    # same prompt, so it is the row the other rows are read against.
    order = [DISPLAY[safe_name(m)] for m in vlms if safe_name(m) in DISPLAY]
    label_of = {DISPLAY[safe_name(m)]: FULL_DISPLAY.get(m, m)
                for m in vlms if safe_name(m) in DISPLAY}
    present = {g for g, _ in group_ids}
    generators = [g for g in order if g in present] + \
                 [g for g in sorted(present) if g not in order]
    generators = ([ANCHOR[0]] if ANCHOR[0] in generators else []) + \
                 [g for g in generators if g != ANCHOR[0]]

    rows, sizes, n_vlms = [], {}, {}
    for g in generators:
        cells = []
        for version, _ in REB_VERSIONS:
            ids = group_ids.get((g, version), set())
            sizes[(g, version)] = len(ids)
            accs = [a for m in vlms
                    for a in [group_acc(scored[m], ids)] if a is not None]
            n_vlms[(g, version)] = len(accs)
            cells.append(float(np.mean(accs)) if accs else None)
        rows.append((label_of.get(g, g), cells))
    return rows, sizes, n_vlms, generators


def report_generator_prompt(per_model, group_ids):
    rows, sizes, n_vlms, generators = generator_prompt_rows(per_model, group_ids)
    cols = [name for _, name in REB_VERSIONS]
    body = [(label, [fmt(v) for v in cells]) for label, cells in rows]
    n_av = sorted({n for n in n_vlms.values() if n})
    print_grid(f'Accuracy by generating model and prompt, averaged uniformly over the '
               f'{len(inferring_vlms())} inferring VLMs\n(a cell is blank where the set '
               f'has fewer than {MIN_N_REBUTTAL} questions)',
               cols, body)
    blank = [(g, v, sizes[(g, v)]) for g in generators for v, _ in REB_VERSIONS
             if not n_vlms[(g, v)]]
    if blank:
        print('blank cells: ' + ', '.join(f'{g} {v} (n={n})' for g, v, n in blank))
    print(f'VLMs entering a cell: {"-".join(str(n) for n in (n_av[0], n_av[-1]))}'
          if len(n_av) > 1 else f'VLMs entering every cell: {n_av[0]}')

    write_tex(
        GENPROMPT_TEX, cols, body,
        r'Accuracy (\%%) on each generating model and prompt, averaged uniformly over '
        r'the %d inferring VLMs. A cell is blank where that '
        r'generator produced fewer than %d usable questions under that prompt; '
        r'Gemini 3.7 Flash produced none at all under the enhanced prompt.'
        % (len(inferring_vlms()), MIN_N_REBUTTAL),
        'tab:generator_prompt')


def version_key(v):
    return (VERSION_ORDER.index(v) if v in VERSION_ORDER else len(VERSION_ORDER), v)


def load(path):
    """{example_id: agg_credit} for the usable rows of one inferring model's file."""
    rows = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                rows[r['example_id']] = r
    return {k: v['agg_credit'] for k, v in rows.items()
            if 'ERROR' not in v and v.get('agg_credit') is not None}


def generator_of(example_id):
    """(generating model, prompt version) out of the example_id."""
    parts = example_id.split('-')
    return parts[3], parts[4]


def main():
    # --min-n drops thin rows: a generator that refused almost everything leaves a
    # handful of questions whose accuracy swings wildly on one item
    min_n = 0
    if '--min-n' in sys.argv:
        min_n = int(sys.argv[sys.argv.index('--min-n') + 1])

    # --first <model> hoists one generator's rows to the top, for reading a single
    # generator's three prompts together without losing the rest of the table
    first = None
    if '--first' in sys.argv:
        first = sys.argv[sys.argv.index('--first') + 1]

    # --delta shows every cell as its difference from the FIRST row of the table, in
    # the same column, so one row can be used as a reference line for all the others
    delta = '--delta' in sys.argv

    # the best accuracy in each row is bolded, so the strongest answerer for a given
    # generator+prompt reads off at a glance. --no-bold for piping somewhere that
    # cannot render ANSI.
    bold = '--no-bold' not in sys.argv

    if not os.path.isdir(RESULTS):
        sys.exit(f'no results yet at {RESULTS}')

    per_model = {}
    for path in sorted(glob.glob(os.path.join(RESULTS, '*.jsonl'))):
        stem = os.path.splitext(os.path.basename(path))[0]
        per_model[stem] = load(path)
    if not per_model:
        sys.exit(f'no jsonl files in {RESULTS}')

    cols = [c for c in COL_ORDER if c in per_model] + \
           [c for c in sorted(per_model) if c not in COL_ORDER]
    stem_of = {alias: stem for stem, alias in DISPLAY.items()}

    # The row set and each row's n come from the dataset, not from what has been
    # answered so far -- otherwise a column still filling in would make n look smaller
    # than the group really is.
    *_, l3_to_generator = load_AIGenModelExploration(verbose=False)
    group_ids = collections.defaultdict(set)
    for l3_id, gen in l3_to_generator.items():
        group_ids[gen].add(l3_id)
    gens = sorted(group_ids, key=lambda g: (g[0], version_key(g[1])))
    dropped = [g for g in gens if len(group_ids[g]) < min_n]
    gens = [g for g in gens if len(group_ids[g]) >= min_n]
    if first:
        gens = ([g for g in gens if g[0] == first]
                + [g for g in gens if g[0] != first])

    # columns follow the same model order as the rows: the eight inferring models are
    # the same eight generators, so lining the two axes up makes the diagonal readable
    row_models = list(dict.fromkeys(g[0] for g in gens))
    ordered = [stem_of[m] for m in row_models if m in stem_of and stem_of[m] in per_model]
    cols = ordered + [c for c in cols if c not in ordered]

    w, gw, pw = 16, 14, 9      # generator column, prompt-version column
    head = gw + 1 + pw + 6 + w * len(cols)
    print(f'\nAccuracy by generating model (rows) x inferring model (columns)')
    print(f'{"generator":>{gw}} {"prompt":>{pw}} {"n":>5} '
          + ''.join(f'{DISPLAY.get(c, c)[:w]:>{w}}' for c in cols))
    print('-' * head)

    def cell_value(gen, c):
        ids = group_ids[gen]
        vals = [per_model[c][i] for i in ids if i in per_model[c]]
        if not vals:
            return None, ''
        mark = '' if len(vals) == len(ids) else '*'
        return 100 * sum(vals) / len(vals), mark

    base = {c: cell_value(gens[0], c)[0] for c in cols} if (delta and gens) else {}

    any_partial = False
    for k, gen in enumerate(gens):
        ids = group_ids[gen]
        line = f'{gen[0]:>{gw}} {gen[1]:>{pw}} {len(ids):>5} '
        vals_row = {c: cell_value(gen, c)[0] for c in cols}
        best = max((v for v in vals_row.values() if v is not None), default=None)
        for c in cols:
            val, mark = cell_value(gen, c)
            any_partial = any_partial or bool(mark)
            if val is None:
                cell = '--'
            elif delta and k > 0 and base.get(c) is not None:
                cell = f'{val:.1f}{mark} ({val - base[c]:+.1f})'
            else:
                cell = f'{val:.1f}{mark}'
            cell = f'{cell:>{w}}'          # pad first: escapes are not printable width
            if bold and val is not None and best is not None and val == best:
                cell = BOLD + cell + RESET
            line += cell
        print(line)

    print('-' * (14 + 6 + w * len(cols)))

    shown = set().union(*[group_ids[g] for g in gens]) if gens else set()
    done = {c: len([i for i in per_model[c] if i in shown]) for c in cols}
    print(f'\n{"answered":>{gw}} {"":>{pw}} {"":>5} ' + ''.join(f'{done[c]:>{w}}' for c in cols))
    if dropped:
        print('\nrows with n < %d, not shown: %s'
              % (min_n, ', '.join('%s %s (n=%d)' % (g[0], g[1], len(group_ids[g]))
                                  for g in dropped)))

    n_all = len(shown)
    partial = [DISPLAY.get(c, c) for c in cols if done[c] < n_all]
    if any_partial:
        print('\n* that cell is still filling in: accuracy is over the answered '
              'questions only')
    if partial:
        print(f'incomplete columns: {", ".join(partial)} (of {n_all} questions)')

    # the rebuttal table reads the same files, but is turned the other way round:
    # inferring VLMs as rows, with the generators averaged over
    if '--no-rebuttal' not in sys.argv:
        report_rebuttal(per_model, group_ids)
        report_generator_prompt(per_model, group_ids)


if __name__ == '__main__':
    main()
