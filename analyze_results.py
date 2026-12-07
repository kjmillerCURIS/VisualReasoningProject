#!/usr/bin/env python3
"""
analyze_results.py

Usage:
    python3 analyze_results.py HumanGen
    python3 analyze_results.py AIGen --no-moonshot
"""

import argparse
import json
import os
from collections import defaultdict, Counter

from tabulate import tabulate
import matplotlib
from matplotlib.legend_handler import HandlerBase
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

from data_utils import (
    SCRIPT_DIR, RESULTS_BASE,
    load_AIGen_data, load_HumanGen_data,
    load_AIGen_vlm_outputs, load_HumanGen_vlm_outputs,
    model_to_filename,
)
from scipy import stats as scipy_stats

matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype']  = 42

# ── Custom legend handler for alternating black/white hatch ────────────────────

class _AlternatingHatchPatch(mpatches.Patch):
    """Sentinel Patch subclass; triggers HandlerAlternatingHatch in the legend."""
    pass


class HandlerAlternatingHatch(HandlerBase):
    """Renders three stacked rectangles to match the alternating hatch bars."""
    def create_artists(self, legend, orig_handle,
                       xdescent, ydescent, width, height, fontsize, trans):
        color = orig_handle.get_facecolor()
        kw = dict(transform=trans)
        bg = mpatches.Rectangle((-xdescent, -ydescent), width, height,
                                 facecolor=color, edgecolor='white', linewidth=0.4, **kw)
        bk = mpatches.Rectangle((-xdescent, -ydescent), width, height,
                                 facecolor='none', hatch='////', edgecolor='black',
                                 linewidth=0, **kw)
        wh = mpatches.Rectangle((-xdescent, -ydescent), width, height,
                                 facecolor='none', hatch='//', edgecolor='white',
                                 linewidth=0, **kw)
        return [bg, bk, wh]


# ── Model registry (same order as universal_vlm_inference_pipeline.py) ─────────

MOONSHOT_MODEL_ID = 'moonshotai.kimi-k2.5'

MODELS = [
    ('moonshotai.kimi-k2.5',                         'openai_style', 'us-east-2'),
    ('qwen.qwen3-vl-235b-a22b',                      'openai_style', 'us-east-2'),
    ('nvidia.nemotron-nano-12b-v2',                  'openai_style', 'us-east-2'),
    ('google.gemma-3-4b-it',                         'openai_style', 'us-east-2'),
    ('google.gemma-3-12b-it',                        'openai_style', 'us-east-2'),
    ('google.gemma-3-27b-it',                        'openai_style', 'us-east-2'),
    ('writer.palmyra-vision-7b',                     'openai_style', 'us-east-2'),
    ('us.mistral.pixtral-large-2502-v1:0',           'openai_style', 'us-east-2'),
    ('us.meta.llama3-2-11b-instruct-v1:0',           'converse',     'us-east-2'),
    ('us.meta.llama4-scout-17b-instruct-v1:0',       'converse',     'us-east-2'),
    ('us.meta.llama4-maverick-17b-instruct-v1:0',    'converse',     'us-east-2'),
    ('us.amazon.nova-pro-v1:0',                      'nova',         'us-east-2'),
    ('arn:aws:bedrock:us-east-2:109370254440:inference-profile/us.amazon.nova-2-pro-preview-20251202-v1:0',
                                                     'nova',         'us-east-2'),
    ('us.anthropic.claude-haiku-4-5-20251001-v1:0',  'claude',       'us-east-2'),
    ('us.anthropic.claude-sonnet-4-5-20250929-v1:0', 'claude',       'us-east-2'),
    # ('us.anthropic.claude-opus-4-1-20250805-v1:0',   'claude',       'us-east-2'),  # deprecated
    # ('claude-opus-5',                                 'claude',       'us-east-2'),  # too error-prone
    ('claude-opus-4-8',                               'claude',       'us-east-2'),
    ('gemini-2.5-pro',                               'gemini',       'gemini'),
    ('gemini-3.1-pro-preview',                       'gemini',       'gemini'),
    ('gemini-robotics-er-2-preview',                 'gemini',       'gemini'),
    ('gemini-3.7-flash',                             'gemini',       'gemini'),
]

SKIP_MODELS = {
    'nvidia.nemotron-nano-12b-v2',
    'writer.palmyra-vision-7b',
    'us.mistral.pixtral-large-2502-v1:0',
    'us.amazon.nova-pro-v1:0',
    'arn:aws:bedrock:us-east-2:109370254440:inference-profile/us.amazon.nova-2-pro-preview-20251202-v1:0',
}

MODEL_DISPLAY_NAMES = {
    'moonshotai.kimi-k2.5':                          'Kimi K2.5',
    'qwen.qwen3-vl-235b-a22b':                       'Qwen3-VL 235B',
    'nvidia.nemotron-nano-12b-v2':                   'Nemotron 12B',
    'google.gemma-3-4b-it':                          'Gemma-3 4B',
    'google.gemma-3-12b-it':                         'Gemma-3 12B',
    'google.gemma-3-27b-it':                         'Gemma-3 27B',
    'writer.palmyra-vision-7b':                      'Palmyra 7B',
    'us.mistral.pixtral-large-2502-v1:0':            'Pixtral Large',
    'us.meta.llama3-2-11b-instruct-v1:0':            'Llama3.2 11B',
    'us.meta.llama4-scout-17b-instruct-v1:0':        'Llama4 Scout',
    'us.meta.llama4-maverick-17b-instruct-v1:0':     'Llama4 Maverick',
    'us.amazon.nova-pro-v1:0':                       'Nova Pro',
    'arn:aws:bedrock:us-east-2:109370254440:inference-profile/us.amazon.nova-2-pro-preview-20251202-v1:0':
                                                     'Nova 2 Pro',
    'us.anthropic.claude-haiku-4-5-20251001-v1:0':   'Claude Haiku 4.5',
    'us.anthropic.claude-sonnet-4-5-20250929-v1:0':  'Claude Sonnet 4.5',
    # 'us.anthropic.claude-opus-4-1-20250805-v1:0':    'Claude Opus 4.1',  # deprecated
    # 'claude-opus-5':                                  'Claude Opus 5',  # too error-prone
    'claude-opus-4-8':                                'Claude Opus 4.8',
    'gemini-2.5-pro':                                'Gemini 2.5 Pro',
    'gemini-3.1-pro-preview':                        'Gemini 3.1 Pro',
    'gemini-robotics-er-2-preview':                  'Gemini Robotics ER2',
    'gemini-3.7-flash':                              'Gemini 3.7 Flash',
}

# L1 uses 'category'; L2 uses 'relation_type'
L1_CATEGORIES = [
    'action', 'color', 'counting', 'emotion', 'fine_grained',
    'localization', 'object_recognition', 'ocr', 'orientation',
    'scene_state', 'texture_material',
]
L2_RELATION_TYPES = ['functional', 'interactional', 'social/emotional', 'spatial']
ALL_CATEGORIES    = L1_CATEGORIES + L2_RELATION_TYPES

CATEGORY_DISPLAY = {
    'action':             'Action',
    'color':              'Color',
    'counting':           'Counting',
    'emotion':            'Emotion',
    'fine_grained':       'Fine-Grained',
    'localization':       'Localization',
    'object_recognition': 'Object Rec.',
    'ocr':                'OCR',
    'orientation':        'Orientation',
    'scene_state':        'Scene State',
    'texture_material':   'Tex./Mat.',
    'functional':         'Functional',
    'interactional':      'Interactional',
    'social/emotional':   'Social/Emo.',
    'spatial':            'Spatial',
}

# ── State chart constants ───────────────────────────────────────────────────────

P_STATES_ORDERED = ['below_chance', 'near_chance', 'weak_signal', 'strong_signal', 'near_perfect']

P_STATE_META = {
    'below_chance':  {'description': 'L1/L2 Below Chance (0--40\%)',   'color': '#c0392b'},
    'near_chance':   {'description': 'L1/L2 Near Chance (40--60\%)',   'color': '#e67e22'},
    'weak_signal':   {'description': 'L1/L2 Weak Signal (60--80\%)',   'color': '#d4ac0d'},
    'strong_signal': {'description': 'L1/L2 Strong Signal (80--95\%)', 'color': '#148f77'},
    'near_perfect':  {'description': 'L1/L2 Near Perfect (95+\%)',     'color': '#1f618d'},
}

# Colors for matplotlib (no LaTeX escapes)
P_STATE_COLORS = {
    'below_chance':  '#c0392b',
    'near_chance':   '#e67e22',
    'weak_signal':   '#d4ac0d',
    'strong_signal': '#148f77',
    'near_perfect':  '#1f618d',
}

P_STATE_DESCRIPTIONS_PLOT = {
    'below_chance':  'L1/L2 Below Chance (0-40%)',
    'near_chance':   'L1/L2 Near Chance (40-60%)',
    'weak_signal':   'L1/L2 Weak Signal (60-80%)',
    'strong_signal': 'L1/L2 Strong Signal (80-95%)',
    'near_perfect':  'L1/L2 Near Perfect (95+%)',
}

HATCH_LW        = 1.0   # hatch line width in points (applies globally to this figure)
LABEL_THRESHOLD = 0.08

# Stack order: J=1 (correct) P ascending, then J=0 (incorrect) P descending
STACK_ORDER = (
    [(1, p) for p in P_STATES_ORDERED] +
    [(0, p) for p in reversed(P_STATES_ORDERED)]
)


# ── Helpers ────────────────────────────────────────────────────────────────────

def get_p_state(avg_accuracy):
    if avg_accuracy < 40: return 'below_chance'
    if avg_accuracy < 60: return 'near_chance'
    if avg_accuracy < 80: return 'weak_signal'
    if avg_accuracy < 95: return 'strong_signal'
    return 'near_perfect'


def q_category(q):
    """Return the discriminating field for an L12 question (category or relation_type)."""
    return q.get('category') or q.get('relation_type')


def _label_color(hex_color):
    r, g, b = int(hex_color[1:3], 16), int(hex_color[3:5], 16), int(hex_color[5:7], 16)
    return 'black' if (0.299*r + 0.587*g + 0.114*b) > 140 else 'white'


def _tex_escape(s):
    return s.replace('_', r'\_').replace('%', r'\%').replace('&', r'\&')


def _tex_cell(value_str, n):
    """Grey out a table cell when the sample count is too small to trust."""
    if n <= 5:
        return f'\\textcolor[gray]{{0.72}}{{{value_str}}}'
    return value_str


# ── Joint (J, P) distribution ─────────────────────────────────────────────────

def compute_jp_joint(model_id, l3_to_image, l3_to_l12s, l3_to_question,
                     l12_to_question, vlm_loader, source_tuple):
    """
    Returns (dist, n_l3s_used, n_l3s_per_pstate) where:
      dist            maps (J, p_state) → weighted proportion (overall, no category filtering)
      n_l3s_used      total L3 count that contributed
      n_l3s_per_pstate maps p_state → raw L3 count (unweighted, for masking sparse cells)
    Returns (None, 0, {}) if no data.
    Image weighting: each image contributes equally (1 / n_l3s_in_image).
    """
    l3_outputs, l12_outputs = vlm_loader(model_id, _source=source_tuple)
    active_l3  = {lid: e for lid, e in l3_outputs.items()  if lid in l3_to_question}
    active_l12 = {lid: e for lid, e in l12_outputs.items() if lid in l12_to_question}

    if not active_l3:
        return None, 0, {}

    image_to_l3s = defaultdict(list)
    for l3_id, image_id in l3_to_image.items():
        image_to_l3s[image_id].append(l3_id)

    tuples           = []   # (J, p_state, weight) per trial
    n_l3s_used       = 0
    n_l3s_per_pstate = defaultdict(int)

    for l3_id, l3_entry in active_l3.items():
        image_id  = l3_to_image[l3_id]
        n_img_l3s = sum(1 for lid in image_to_l3s[image_id] if lid in active_l3)
        w = 1.0 / n_img_l3s

        l12s_for_p = [lid for lid in l3_to_l12s.get(l3_id, []) if lid in active_l12]
        if not l12s_for_p:
            continue

        n_l3s_used += 1
        avg_acc = (sum(active_l12[lid]['agg_credit'] for lid in l12s_for_p)
                   / len(l12s_for_p)) * 100.0
        p_state = get_p_state(avg_acc)
        n_l3s_per_pstate[p_state] += 1

        for trial in l3_entry['outputs']:
            tuples.append((trial['credit'], p_state, w))

    if not tuples:
        return None, 0, {}

    total_w = sum(t[2] for t in tuples)
    dist = defaultdict(float)
    for J, p_state, w in tuples:
        dist[(J, p_state)] += w / total_w

    return dict(dist), n_l3s_used, dict(n_l3s_per_pstate)


# ── Phase 1: accuracy tables ───────────────────────────────────────────────────

def make_accuracy_tables(question_source, models_to_use, out_dir,
                         l3_to_image, l3_to_l12s, l3_to_question, l12_to_question, vlm_loader, source_tuple):
    print(f'\n{"="*64}')
    print('Accuracy tables')
    print('='*64)

    # Build image → list of source L3 ids, and L12 → parent L3 reverse map
    image_to_l3s = defaultdict(list)
    for l3_id, image_id in l3_to_image.items():
        image_to_l3s[image_id].append(l3_id)

    l12_to_l3 = {
        l12_id: l3_id
        for l3_id, l12_ids in l3_to_l12s.items()
        for l12_id in l12_ids
    }

    l3_rows  = []   # [(display_name, weighted_acc, n_l3s, {cat: (acc, n_l3s_with_cat)})]
    l12_rows = []   # [(display_name, {cat: (acc, count)}, (all_acc, all_count))]

    for model_id, _, _ in models_to_use:
        display = MODEL_DISPLAY_NAMES.get(model_id, model_id)
        print(f'  Loading {display}...')
        l3_outputs, l12_outputs = vlm_loader(model_id, _source=source_tuple)

        # Filter to active (non-flagged) questions
        active_l3  = {lid: e for lid, e in l3_outputs.items()  if lid in l3_to_question}
        active_l12 = {lid: e for lid, e in l12_outputs.items() if lid in l12_to_question}

        # L3 image-weighted accuracy
        if active_l3:
            weight_sum = 0.0
            credit_sum = 0.0

            for l3_id, entry in active_l3.items():
                image_id = l3_to_image[l3_id]
                agg      = entry['agg_credit']
                n_act    = sum(1 for lid in image_to_l3s[image_id] if lid in active_l3)
                weight_sum += 1.0 / n_act
                credit_sum += agg / n_act

            weighted_acc = credit_sum / weight_sum
            l3_rows.append((display, weighted_acc, len(active_l3)))
        else:
            l3_rows.append((display, None, 0))

        # L12 per-category accuracy, weighted by 1/(n_img_l3s * n_l12s_for_l3).
        # n_l12s_for_l3 counts ALL unflagged L12s for the parent L3 (not category-filtered),
        # so each image contributes equal total weight and each L3 equal weight within its image.
        if active_l12:
            cat_wsum   = defaultdict(float)
            cat_wdenom = defaultdict(float)
            cat_count  = defaultdict(int)
            all_wsum   = 0.0
            all_wdenom = 0.0
            all_count  = 0

            for lid, entry in active_l12.items():
                l3_id = l12_to_l3.get(lid)
                if l3_id is None:
                    continue
                image_id      = l3_to_image[l3_id]
                n_img_l3s     = len(image_to_l3s[image_id])
                n_l12s_for_l3 = len(l3_to_l12s[l3_id])
                if n_img_l3s == 0 or n_l12s_for_l3 == 0:
                    continue
                w   = 1.0 / (n_img_l3s * n_l12s_for_l3)
                agg = entry['agg_credit']
                cat = q_category(l12_to_question[lid])

                all_wsum   += w * agg
                all_wdenom += w
                all_count  += 1
                if cat:
                    cat_wsum[cat]   += w * agg
                    cat_wdenom[cat] += w
                    cat_count[cat]  += 1

            all_acc   = all_wsum / all_wdenom if all_wdenom > 0 else None
            cat_stats = {
                cat: (cat_wsum[cat] / cat_wdenom[cat], cat_count[cat])
                for cat in cat_wsum
                if cat_wdenom[cat] > 0
            }
            l12_rows.append((display, cat_stats, (all_acc, all_count) if all_acc is not None else None))
        else:
            l12_rows.append((display, {}, None))

    # ── Write L3 LaTeX table ────────────────────────────────────────────────────
    qs_label = question_source.lower()
    l3_path  = os.path.join(out_dir, 'l3_accuracy_table.tex')
    with open(l3_path, 'w') as f:
        f.write('\\begin{table}[htbp]\n\\centering\n')
        f.write('\\begin{tabular}{l|r}\n\\hline\n')
        f.write('\\textbf{Model} & \\textbf{L3 Accuracy} \\\\\n\\hline\n')
        for display, acc, n in l3_rows:
            acc_str = _tex_cell(f'{acc*100:.1f}\\% ({n})', n) if acc is not None else '---'
            f.write(f'{_tex_escape(display)} & {acc_str} \\\\\n')
        f.write('\\hline\n\\end{tabular}\n')
        f.write(
            f'\\caption{{L3 accuracy on the \\textit{{{question_source}}} dataset. '
            f'Each image contributes equal weight.}}\n'
        )
        f.write(f'\\label{{tab:{qs_label}_l3_accuracy}}\n')
        f.write('\\end{table}\n')
    print(f'  Saved {os.path.relpath(l3_path, SCRIPT_DIR)}')

    # ── Write L12 LaTeX table ───────────────────────────────────────────────────
    cats_present = sorted({cat for _, cat_stats, _ in l12_rows for cat in cat_stats})
    l12_path = os.path.join(out_dir, f'l12_accuracy_table.tex')
    col_spec = 'l' + 'r' * (len(cats_present) + 1)
    with open(l12_path, 'w') as f:
        f.write('\\begin{table}[htbp]\n\\centering\n')
        f.write('\\resizebox{\\textwidth}{!}{\n')
        f.write(f'\\begin{{tabular}}{{{col_spec}}}\n\\hline\n')
        header_cols = ['\\textbf{Model}'] + \
                      [f'\\textbf{{{CATEGORY_DISPLAY.get(c, c)}}}' for c in cats_present] + \
                      ['\\textbf{All}']
        f.write(' & '.join(header_cols) + ' \\\\\n\\hline\n')
        for display, cat_stats, all_stat in l12_rows:
            row = [_tex_escape(display)]
            for cat in cats_present:
                if cat in cat_stats:
                    acc, n = cat_stats[cat]
                    row.append(_tex_cell(f'{acc*100:.1f}\\% ({n})', n))
                else:
                    row.append('---')
            if all_stat is None:
                row.append('---')
            else:
                acc, n = all_stat
                row.append(_tex_cell(f'{acc*100:.1f}\\% ({n})', n))
            f.write(' & '.join(row) + ' \\\\\n')
        f.write('\\hline\n\\end{tabular}\n}\n')
        f.write(
            f'\\caption{{L1/L2 accuracy on the \\textit{{{question_source}}} dataset, '
            f'broken down by category (L1) and relation type (L2). '
            f'Each question is weighted equally. '
            f'Counts in parentheses are the number of questions evaluated.}}\n'
        )
        f.write(f'\\label{{tab:{qs_label}_l12_accuracy}}\n')
        f.write('\\end{table}\n')
    print(f'  Saved {os.path.relpath(l12_path, SCRIPT_DIR)}')

    # ── Terminal preview ────────────────────────────────────────────────────────
    print(f'\nL3 accuracy ({question_source}):')
    t3 = [[display, f'{acc*100:.1f}%  ({n})' if acc is not None else '---']
          for display, acc, n in l3_rows]
    print(tabulate(t3, headers=['Model', 'L3 Accuracy'], tablefmt='simple'))

    print(f'\nL12 accuracy ({question_source}):')
    cat_cols = sorted({cat for _, cat_stats, _ in l12_rows for cat in cat_stats})
    headers  = ['Model'] + [CATEGORY_DISPLAY.get(c, c) for c in cat_cols] + ['All']
    t12 = []
    for display, cat_stats, all_stat in l12_rows:
        row = [display]
        for cat in cat_cols:
            if cat in cat_stats:
                acc, n = cat_stats[cat]
                row.append(f'{acc*100:.1f}%  ({n})')
            else:
                row.append('---')
        row.append(f'{all_stat[0]*100:.1f}%  ({all_stat[1]})' if all_stat else '---')
        t12.append(row)
    print(tabulate(t12, headers=headers, tablefmt='simple'))
    print()


# ── Phase 1b: oracle accuracy table ───────────────────────────────────────────

ORACLE_MODES = [
    ('L3-oracle',         '-oracle',         'Oracle'),
    ('L3-oracle-img',     '-oracle-img',     'Oracle+Img'),
    ('L3-oracle-cap',     '-oracle-cap',     'Oracle+Cap'),
    ('L3-oracle-img-cap', '-oracle-img-cap', 'Oracle+Img+Cap'),
]


def _read_oracle_jsonl(path):
    """Return {example_id: agg_credit} for non-ERROR entries in a JSONL file."""
    if not os.path.isfile(path):
        return {}
    groups = defaultdict(list)
    with open(path) as f:
        for raw in f:
            raw = raw.strip()
            if raw:
                entry = json.loads(raw)
                groups[entry['example_id']].append(entry)
    return {
        eid: next(e for e in entries if 'ERROR' not in e)['agg_credit']
        for eid, entries in groups.items()
        if any('ERROR' not in e for e in entries)
    }


def _image_weighted_acc(eid_to_credit, l3_to_image, l3_to_question, image_to_l3s):
    active = {eid: c for eid, c in eid_to_credit.items() if eid in l3_to_question}
    if not active:
        return None, 0
    weight_sum = credit_sum = 0.0
    for l3_id, agg in active.items():
        image_id = l3_to_image[l3_id]
        n_act = sum(1 for lid in image_to_l3s[image_id] if lid in active)
        weight_sum += 1.0 / n_act
        credit_sum += agg / n_act
    return credit_sum / weight_sum, len(active)


def make_oracle_table(question_source, models_to_use, out_dir,
                      l3_to_image, l3_to_question, vlm_loader, source_tuple):
    print(f'\n{"="*64}')
    print('Oracle accuracy table')
    print('='*64)

    image_to_l3s = defaultdict(list)
    for l3_id, image_id in l3_to_image.items():
        image_to_l3s[image_id].append(l3_id)

    base = os.path.join(RESULTS_BASE, question_source)

    # Only include oracle columns where at least one model has a result file
    modes_present = []
    for subdir, suffix, label in ORACLE_MODES:
        if any(
            os.path.isfile(os.path.join(
                base, subdir, 'full_results',
                model_to_filename(m_id).replace('.jsonl', '') + suffix + '.jsonl',
            ))
            for m_id, _, _ in models_to_use
        ):
            modes_present.append((subdir, suffix, label))

    rows = []
    for model_id, _, _ in models_to_use:
        display    = MODEL_DISPLAY_NAMES.get(model_id, model_id)
        fname_base = model_to_filename(model_id).replace('.jsonl', '')
        print(f'  {display}...')

        l3_out, _ = vlm_loader(model_id, _source=source_tuple)
        l3_acc, l3_n = _image_weighted_acc(
            {eid: e['agg_credit'] for eid, e in l3_out.items()},
            l3_to_image, l3_to_question, image_to_l3s,
        )

        oracle_accs = []
        for subdir, suffix, _ in modes_present:
            path    = os.path.join(base, subdir, 'full_results', fname_base + suffix + '.jsonl')
            credits = _read_oracle_jsonl(path)
            oracle_accs.append(_image_weighted_acc(credits, l3_to_image, l3_to_question, image_to_l3s))

        rows.append((display, l3_acc, l3_n, oracle_accs))

    # ── LaTeX ─────────────────────────────────────────────────────────────────
    qs_label  = question_source.lower()
    col_spec  = 'l' + 'r' * (1 + len(modes_present))
    out_path  = os.path.join(out_dir, 'oracle_accuracy_table.tex')
    with open(out_path, 'w') as f:
        f.write('\\begin{table}[htbp]\n\\centering\n')
        f.write(f'\\begin{{tabular}}{{{col_spec}}}\n\\hline\n')
        headers = (['\\textbf{Model}', '\\textbf{L3}'] +
                   [f'\\textbf{{{label}}}' for _, _, label in modes_present])
        f.write(' & '.join(headers) + ' \\\\\n\\hline\n')
        for display, l3_acc, l3_n, oracle_accs in rows:
            l3_cell = _tex_cell(f'{l3_acc*100:.1f}\\% ({l3_n})', l3_n) if l3_acc is not None else '---'
            cells   = [_tex_escape(display), l3_cell]
            for acc, n in oracle_accs:
                cells.append(_tex_cell(f'{acc*100:.1f}\\% ({n})', n) if acc is not None else '---')
            f.write(' & '.join(cells) + ' \\\\\n')
        f.write('\\hline\n\\end{tabular}\n')
        mode_desc = ', '.join(label for _, _, label in modes_present)
        f.write(
            f'\\caption{{L3 accuracy under oracle conditions on the '
            f'\\textit{{{question_source}}} dataset '
            f'({_tex_escape(mode_desc)}). '
            f'Each image contributes equal weight; counts in parentheses are L3 questions evaluated.}}\n'
        )
        f.write(f'\\label{{tab:{qs_label}_oracle_accuracy}}\n')
        f.write('\\end{table}\n')
    print(f'  Saved {os.path.relpath(out_path, SCRIPT_DIR)}')

    # ── Terminal preview ───────────────────────────────────────────────────────
    print(f'\nOracle accuracy ({question_source}):')
    t_headers = ['Model', 'L3'] + [label for _, _, label in modes_present]
    tab = []
    for display, l3_acc, l3_n, oracle_accs in rows:
        row = [display, f'{l3_acc*100:.1f}% ({l3_n})' if l3_acc is not None else '---']
        for acc, n in oracle_accs:
            row.append(f'{acc*100:.1f}% ({n})' if acc is not None else '---')
        tab.append(row)
    print(tabulate(tab, headers=t_headers, tablefmt='simple'))
    print()


# ── Phase 2: state distribution chart ─────────────────────────────────────────

def make_state_chart(question_source, models_to_use, out_dir,
                     l3_to_image, l3_to_l12s, l3_to_question, l12_to_question,
                     vlm_loader, source_tuple):
    print('  State chart: all')

    model_results = []  # [(display_name, dist_dict, n_l3s_used)]

    for model_id, _, _ in models_to_use:
        display = MODEL_DISPLAY_NAMES.get(model_id, model_id)
        dist, n_l3s_used, _ = compute_jp_joint(
            model_id, l3_to_image, l3_to_l12s, l3_to_question, l12_to_question,
            vlm_loader, source_tuple,
        )
        if dist is None:
            continue
        model_results.append((display, dist, n_l3s_used))

    if not model_results:
        print(f'    No data — skipping.')
        return

    # ── Plot ────────────────────────────────────────────────────────────────────
    n     = len(model_results)
    bar_h = 0.55
    gap   = 0.30
    fig_h = max(4, n * (bar_h + gap) + 3.0)

    matplotlib.rcParams['hatch.linewidth'] = HATCH_LW
    fig, ax = plt.subplots(figsize=(10, fig_h))
    y_positions = np.arange(n) * (bar_h + gap)
    y_labels    = []

    for yi, (display, dist, n_l3s) in zip(y_positions, model_results):
        y_labels.append(f'{display}  (n={n_l3s})')
        left = 0.0
        for J, p_key in STACK_ORDER:
            prop  = dist.get((J, p_key), 0.0)
            if prop <= 0:
                continue
            color = P_STATE_COLORS[p_key]
            if J == 0:
                # Solid color base, then dense black hatch (////), then sparse white hatch (//).
                # // has half the period of ////, so white lines land on every other black line,
                # leaving alternating black/white diagonal stripes on the colored background.
                ax.barh(yi, prop, height=bar_h, left=left,
                        facecolor=color, edgecolor='white', linewidth=0.4)
                ax.barh(yi, prop, height=bar_h, left=left,
                        facecolor='none', hatch='////', edgecolor='black', linewidth=0)
                ax.barh(yi, prop, height=bar_h, left=left,
                        facecolor='none', hatch='//', edgecolor='white', linewidth=0)
            else:
                ax.barh(yi, prop, height=bar_h, left=left,
                        facecolor=color, edgecolor='white', linewidth=0.4)
            if prop >= LABEL_THRESHOLD:
                lc = _label_color(color)
                ax.text(left + prop / 2, yi, f'{prop*100:.0f}',
                        ha='center', va='center', fontsize=6.5, fontweight='bold', color=lc)
            left += prop

        if n_l3s <= 5:
            ax.barh(yi, 1.0, height=bar_h, left=0.0,
                    facecolor='white', alpha=0.72, zorder=5)

    ax.set_yticks(y_positions)
    ax.set_yticklabels(y_labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.0)
    ax.set_xlabel('Proportion of weighted L3 trials', fontsize=9)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(xmax=1, decimals=0))
    ax.tick_params(axis='x', labelsize=8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(0.8)
    ax.spines['bottom'].set_linewidth(0.8)
    ax.grid(axis='x', linestyle='--', linewidth=0.5, alpha=0.4)
    ax.set_axisbelow(True)

    # Legend: P-outer, J-inner — mirrors STACK_ORDER
    legend_patches = []
    for p_key in P_STATES_ORDERED:
        for J in [0, 1]:
            j_label = 'L3 Incorrect' if J == 0 else 'L3 Correct'
            color = P_STATE_COLORS[p_key]
            desc  = P_STATE_DESCRIPTIONS_PLOT[p_key]
            label = f'{j_label}, {desc}'
            if J == 0:
                patch = _AlternatingHatchPatch(facecolor=color, linewidth=0, label=label)
            else:
                patch = mpatches.Patch(facecolor=color, edgecolor='white',
                                       linewidth=0.4, label=label)
            legend_patches.append(patch)

    ax.legend(handles=legend_patches, loc='upper center',
              bbox_to_anchor=(0.5, -0.08), ncol=2, fontsize=7.5,
              frameon=True, framealpha=0.95, edgecolor='#cccccc',
              handlelength=1.6, handleheight=1.2,
              columnspacing=0.8, labelspacing=0.35,
              handler_map={_AlternatingHatchPatch: HandlerAlternatingHatch()})

    title = f'{question_source} — State Distribution'
    ax.set_title(title, fontsize=12, fontweight='bold', pad=8)

    plt.tight_layout()
    outfile = os.path.join(out_dir, 'state_chart_all.png')
    fig.savefig(outfile, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'    Saved {os.path.relpath(outfile, SCRIPT_DIR)}')


# ── Phase 3: Potemkin barcharts ────────────────────────────────────────────────

FILTER_NAMES = ['presence', 'majority', 'plurality']
MIN_S_BARCHART = 10
CI_ALPHA = 0.05


def _category_filters(cat_counts):
    """Return {filter_name: set_of_categories} for one L3's L1/L2 cat counts."""
    total = sum(cat_counts.values())
    if total == 0:
        return {f: set() for f in FILTER_NAMES}
    max_count = max(cat_counts.values())
    return {
        'presence':  set(cat_counts),
        'majority':  {c for c, n in cat_counts.items() if n / total >= 0.5},
        'plurality': {c for c, n in cat_counts.items() if n == max_count},
    }


BARCHART_MODEL_IDS = {
    'gemini-2.5-pro',
    'qwen.qwen3-vl-235b-a22b',
    'us.anthropic.claude-opus-4-1-20250805-v1:0',
    'us.meta.llama4-maverick-17b-instruct-v1:0',
}


def make_potemkin_barchart(question_source, models_to_use, out_dir,
                           l3_to_image, l3_to_l12s, l3_to_question, l12_to_question,
                           vlm_loader, source_tuple):
    print(f'\n{"="*64}')
    print('Potemkin barcharts')
    print('='*64)

    models_to_use = [m for m in models_to_use if m[0] in BARCHART_MODEL_IDS]

    # Collect per-model results: model_name -> filter_name -> cat -> (mean, ci, n_l3s)
    all_results = {}

    for model_id, _, _ in models_to_use:
        display = MODEL_DISPLAY_NAMES.get(model_id, model_id)
        print(f'  {display}...', flush=True)
        l3_out, l12_out = vlm_loader(model_id, _source=source_tuple)

        # Total L3s per image across full model dataset (for image weights)
        img_l3_count = {}
        for l3_id in l3_out:
            img = l3_to_image[l3_id]
            img_l3_count[img] = img_l3_count.get(img, 0) + 1

        # Build S: near-perfect L3s (active, with model outputs)
        S_data = []
        for l3_id, entry in l3_out.items():
            if l3_id not in l3_to_question:
                continue
            l12_ids = [lid for lid in l3_to_l12s.get(l3_id, []) if lid in l12_out]
            if not l12_ids:
                continue
            avg_acc = 100.0 * sum(l12_out[lid]['agg_credit'] for lid in l12_ids) / len(l12_ids)
            if avg_acc < 95.0:
                continue

            img    = l3_to_image[l3_id]
            w      = 1.0 / img_l3_count[img]
            trials = [t['credit'] for t in entry['outputs']]

            cat_counts = Counter()
            for lid in l12_ids:
                c = q_category(l12_to_question[lid])
                if c:
                    cat_counts[c] += 1

            S_data.append((w, trials, cat_counts))

        if len(S_data) < MIN_S_BARCHART:
            continue

        model_results = {f: {} for f in FILTER_NAMES}
        for cat in ALL_CATEGORIES:
            for fname in FILTER_NAMES:
                # Collect (weight, trial_credit) for L3s that pass filter
                obs_w, obs_v = [], []
                for w, trials, cat_counts in S_data:
                    fsets = _category_filters(cat_counts)
                    if cat not in fsets[fname]:
                        continue
                    for j in trials:
                        obs_w.append(w)
                        obs_v.append(j)

                n_l3s = len(obs_w) // 4  # approximate; each L3 contributes 4 trials
                if n_l3s < 2:
                    model_results[fname][cat] = None
                    continue

                weights = np.array(obs_w)
                values  = np.array(obs_v)
                W       = weights.sum()
                W2      = (weights ** 2).sum()
                wmean   = np.dot(weights, values) / W
                wvar    = np.dot(weights, (values - wmean) ** 2) / (W - W2 / W)
                n_eff   = W ** 2 / W2
                se      = np.sqrt(wvar / n_eff)
                t_crit  = scipy_stats.t.ppf(1 - CI_ALPHA / 2, df=max(n_eff - 1, 1))
                ci      = t_crit * se

                model_results[fname][cat] = (wmean, ci, n_l3s)

        all_results[display] = model_results

    if not all_results:
        print('  No models with sufficient |S|, skipping.')
        return

    included = list(all_results.keys())
    n_models = len(included)
    ncols    = 2
    nrows    = (n_models + ncols - 1) // ncols
    x        = np.arange(len(ALL_CATEGORIES))
    xlabels  = [CATEGORY_DISPLAY.get(c, c) for c in ALL_CATEGORIES]

    for fname in FILTER_NAMES:
        fig, axes = plt.subplots(nrows, ncols,
                                 figsize=(5 * ncols, 3.5 * nrows),
                                 sharey=True)
        axes_flat = np.array(axes).flatten() if n_models > 1 else np.array([axes])

        for ax_idx, model_name in enumerate(included):
            ax  = axes_flat[ax_idx]
            res = all_results[model_name][fname]

            means = [1 - res[c][0] if res[c] else np.nan for c in ALL_CATEGORIES]
            cis   = [res[c][1]     if res[c] else 0.0   for c in ALL_CATEGORIES]
            ns    = [res[c][2]     if res[c] else 0      for c in ALL_CATEGORIES]

            ax.bar(x, means, yerr=cis, capsize=3,
                   color='steelblue', alpha=0.75, linewidth=0,
                   error_kw={'elinewidth': 1.0, 'capthick': 1.0, 'ecolor': 'black'})
            # annotate n_l3s above each bar
            for xi, (m, n) in enumerate(zip(means, ns)):
                if not np.isnan(m) and n > 0:
                    ax.text(xi, min(m + cis[xi] + 0.03, 0.97), str(n),
                            ha='center', va='bottom', fontsize=5, color='#444444')

            ax.set_xticks(x)
            ax.set_xticklabels(xlabels, rotation=50, ha='right', fontsize=6.5)
            ax.set_ylim(0, 1.05)
            ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.2))
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(xmax=1, decimals=0))
            ax.set_title(model_name, fontsize=9, fontweight='bold')
            ax.set_ylabel('Potemkin rate', fontsize=7)
            ax.axhline(0.5, color='gray', linestyle='--', linewidth=0.7, alpha=0.6)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.grid(axis='y', linestyle='--', linewidth=0.4, alpha=0.4)
            ax.set_axisbelow(True)

        for ax_idx in range(n_models, len(axes_flat)):
            axes_flat[ax_idx].set_visible(False)

        fig.suptitle(
            f'{question_source} — Potemkin rate within near-perfect stratum\n'
            f'filter: {fname}  (numbers above bars = n L3s)',
            fontsize=11, fontweight='bold',
        )
        fig.tight_layout()
        out_path = os.path.join(out_dir, f'potemkin_barchart_{fname}.png')
        fig.savefig(out_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f'    Saved {os.path.relpath(out_path, SCRIPT_DIR)}')


# ── Phase 4: conditional probability plot ─────────────────────────────────────

def make_conditional_plot(question_source, models_to_use, out_dir,
                          l3_to_image, l3_to_l12s, l3_to_question, l12_to_question,
                          vlm_loader, source_tuple):
    """Heatmap of Pr(J=0 | P=x): rows=VLMs, columns=P states.
    Cells with <5 L3 questions are white with a black X."""
    print('  Conditional probability heatmap: Pr(J=0 | P)')

    row_labels   = []
    prob_matrix  = []   # NaN where n_l3s < 5
    n_l3s_matrix = []

    for model_id, _, _ in models_to_use:
        display = MODEL_DISPLAY_NAMES.get(model_id, model_id)
        dist, _, n_per_p = compute_jp_joint(
            model_id, l3_to_image, l3_to_l12s, l3_to_question, l12_to_question,
            vlm_loader, source_tuple,
        )
        if dist is None:
            continue

        probs, ns = [], []
        for p_state in P_STATES_ORDERED:
            n  = n_per_p.get(p_state, 0)
            p1 = dist.get((1, p_state), 0.0)
            p0 = dist.get((0, p_state), 0.0)
            total = p1 + p0
            probs.append(p0 / total if (n >= 5 and total > 0) else np.nan)
            ns.append(n)

        row_labels.append(display)
        prob_matrix.append(probs)
        n_l3s_matrix.append(ns)

    if not row_labels:
        print('    No data — skipping.')
        return

    prob_arr = np.array(prob_matrix,  dtype=float)  # (n_models, n_p_states)
    n_arr    = np.array(n_l3s_matrix, dtype=int)
    n_models = len(row_labels)
    n_p      = len(P_STATES_ORDERED)

    cmap = plt.cm.cividis.copy()
    cmap.set_bad('white')

    fig_h = max(3.0, n_models * 0.6 + 1.8)
    fig, ax = plt.subplots(figsize=(8, fig_h))

    im = ax.imshow(prob_arr, aspect='auto', cmap=cmap, vmin=0.0, vmax=1.0,
                   interpolation='none')

    # Cell boundary lines
    for x in np.arange(-0.5, n_p, 1):
        ax.axvline(x, color='black', linewidth=0.8, zorder=3)
    for y in np.arange(-0.5, n_models, 1):
        ax.axhline(y, color='black', linewidth=0.8, zorder=3)

    # Per-cell annotations
    for r in range(n_models):
        for c in range(n_p):
            n = int(n_arr[r, c])
            if n < 5:
                ax.plot([c - 0.38, c + 0.38], [r - 0.38, r + 0.38],
                        'k-', linewidth=1.5, zorder=4)
                ax.plot([c - 0.38, c + 0.38], [r + 0.38, r - 0.38],
                        'k-', linewidth=1.5, zorder=4)
            else:
                p = prob_arr[r, c]
                txt_color = 'white' if p < 0.5 else 'black'
                ax.text(c, r, f'{p*100:.0f}%',
                        ha='center', va='center', fontsize=8.5,
                        fontweight='bold', color=txt_color, zorder=4)

    x_labels = [P_STATE_DESCRIPTIONS_PLOT[p] for p in P_STATES_ORDERED]
    ax.set_xticks(range(n_p))
    ax.set_xticklabels(x_labels, rotation=20, ha='right', fontsize=8.5)
    ax.set_yticks(range(n_models))
    ax.set_yticklabels(row_labels, fontsize=8.5)
    ax.tick_params(axis='both', length=0)

    cbar = fig.colorbar(im, ax=ax, shrink=0.75, pad=0.02)
    cbar.set_label('Pr(J = 0 | P)', fontsize=9)
    cbar.ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(xmax=1, decimals=0))

    ax.set_title(f'{question_source} — Pr(J=0 | P) by VLM',
                 fontsize=11, fontweight='bold', pad=10)

    plt.tight_layout()
    out_path = os.path.join(out_dir, 'conditional_prob_plot.png')
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'    Saved {os.path.relpath(out_path, SCRIPT_DIR)}')


# ── Phase 5: combined accuracy summary table ──────────────────────────────────

HUMAN_STUDY_DIR = os.path.join(SCRIPT_DIR, 'HumanStudyResults')


def _image_weighted_l3_acc(l3_out, l3_to_image, l3_to_question):
    image_to_l3s = defaultdict(list)
    for l3_id, image_id in l3_to_image.items():
        image_to_l3s[image_id].append(l3_id)
    active = {eid: e for eid, e in l3_out.items() if eid in l3_to_question}
    if not active:
        return None, 0
    weight_sum = credit_sum = 0.0
    for l3_id, entry in active.items():
        image_id = l3_to_image[l3_id]
        n_act = sum(1 for lid in image_to_l3s[image_id] if lid in active)
        weight_sum += 1.0 / n_act
        credit_sum += entry['agg_credit'] / n_act
    return credit_sum / weight_sum, len(active)


def _human_study_avg_of_avgs(l3_out, prefix, study_files):
    per_file_acc = []
    per_file_n   = []
    for fpath in study_files:
        outputs = json.load(open(fpath))
        ids = [qid for qid in outputs if qid.startswith(prefix) and qid in l3_out]
        if not ids:
            continue
        per_file_acc.append(sum(l3_out[qid]['agg_credit'] for qid in ids) / len(ids))
        per_file_n.append(len(ids))
    if not per_file_acc:
        return None, 0
    total_n = sum(per_file_n)
    weighted_avg = sum(a * n for a, n in zip(per_file_acc, per_file_n)) / total_n
    return weighted_avg, total_n


def make_combined_table(models_to_use):
    import glob

    print(f'\n{"="*64}')
    print('Combined accuracy summary')
    print('='*64)

    study_files = sorted(glob.glob(os.path.join(HUMAN_STUDY_DIR, 'human_outputs-seed*-*-*.json')))

    print('  Loading HumanGen data...')
    hg_l3_to_image, _, hg_l3_to_question, _, _ = load_HumanGen_data(ignore_status=False)
    print('  Loading AIGen data...')
    ai_l3_to_image, _, ai_l3_to_question, _, _ = load_AIGen_data(ignore_status=False)

    rows = []
    for model_id, _, _ in models_to_use:
        display = MODEL_DISPLAY_NAMES.get(model_id, model_id)
        hg_out, _ = load_HumanGen_vlm_outputs(model_id, _source=(hg_l3_to_question, {}))
        ai_out, _ = load_AIGen_vlm_outputs(model_id,    _source=(ai_l3_to_question, {}))

        hg_acc, hg_n     = _image_weighted_l3_acc(hg_out, hg_l3_to_image, hg_l3_to_question)
        ai_acc, ai_n     = _image_weighted_l3_acc(ai_out, ai_l3_to_image, ai_l3_to_question)
        hg_hs, hg_hs_n  = _human_study_avg_of_avgs(hg_out, 'HumanGen-L3-', study_files)
        ai_hs, ai_hs_n  = _human_study_avg_of_avgs(ai_out, 'AIGen-L3-',    study_files)

        def fmt(acc, n=None):
            if acc is None:
                return '---'
            s = f'{acc*100:.1f}%'
            return f'{s} ({n})' if n is not None else s

        rows.append([
            display,
            fmt(hg_acc, hg_n),
            fmt(ai_acc, ai_n),
            fmt(hg_hs, hg_hs_n),
            fmt(ai_hs, ai_hs_n),
        ])

    # Human study row
    if study_files:
        hg_l3_q_dict = hg_l3_to_question
        ai_l3_q_dict = ai_l3_to_question

        def human_avg_n(prefix, q_dict):
            per_file_acc, per_file_n = [], []
            for fpath in study_files:
                outputs = json.load(open(fpath))
                ids = [qid for qid in outputs if qid.startswith(prefix)]
                if not ids:
                    continue
                n_correct = sum(1 for qid in ids if outputs[qid]['pred'] == q_dict[qid]['correct_answer'])
                per_file_acc.append(n_correct / len(ids))
                per_file_n.append(len(ids))
            if not per_file_acc:
                return None, 0
            total_n = sum(per_file_n)
            weighted_avg = sum(a * n for a, n in zip(per_file_acc, per_file_n)) / total_n
            return weighted_avg, total_n

        hg_h, hg_hn = human_avg_n('HumanGen-L3-', hg_l3_q_dict)
        ai_h, ai_hn = human_avg_n('AIGen-L3-',    ai_l3_q_dict)
        rows.append(['Human participants', '---', '---', fmt(hg_h, hg_hn), fmt(ai_h, ai_hn)])

    headers = ['Model', 'HumanGen L3', 'AIGen L3',
               'HumanGen L3\n(human study subset)', 'AIGen L3\n(human study subset)']
    print()
    print(tabulate(rows, headers=headers, tablefmt='grid'))
    print()


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='Analyze VLM inference results.')
    parser.add_argument('question_source', choices=['AIGen', 'HumanGen'])
    parser.add_argument('--no-moonshot', action='store_true',
                        help=f'Skip {MOONSHOT_MODEL_ID}')
    args = parser.parse_args()

    question_source = args.question_source
    skip_models     = set(SKIP_MODELS)
    if args.no_moonshot:
        skip_models.add(MOONSHOT_MODEL_ID)

    models_to_use = [(m, t, r) for m, t, r in MODELS if m not in skip_models]

    out_dir = os.path.join(RESULTS_BASE, question_source)
    os.makedirs(out_dir, exist_ok=True)

    # Load source data once; pass to all loaders to avoid reloading per model.
    # ignore_status=False → flagged questions excluded from analysis.
    print(f'Loading {question_source} source data...')
    loader = load_AIGen_data if question_source == 'AIGen' else load_HumanGen_data
    l3_to_image, l3_to_l12s, l3_to_question, l12_to_question, _ = loader(ignore_status=False)
    print(f'  {len(l3_to_question)} active L3 questions, {len(l12_to_question)} active L12 questions')

    # For vlm output verification we pass the same source dicts.
    # Flagged questions won't be in the dicts, so their JSONL entries skip verification
    # and are filtered out during analysis.
    source_tuple = (l3_to_question, l12_to_question)
    vlm_loader   = load_AIGen_vlm_outputs if question_source == 'AIGen' else load_HumanGen_vlm_outputs

    make_accuracy_tables(
        question_source, models_to_use, out_dir,
        l3_to_image, l3_to_l12s, l3_to_question, l12_to_question,
        vlm_loader, source_tuple,
    )

    make_oracle_table(
        question_source, models_to_use, out_dir,
        l3_to_image, l3_to_question, vlm_loader, source_tuple,
    )

    print(f'\n{"="*64}')
    print('State distribution charts')
    print('='*64)
    make_state_chart(
        question_source, models_to_use, out_dir,
        l3_to_image, l3_to_l12s, l3_to_question, l12_to_question,
        vlm_loader, source_tuple,
    )

    make_potemkin_barchart(
        question_source, models_to_use, out_dir,
        l3_to_image, l3_to_l12s, l3_to_question, l12_to_question,
        vlm_loader, source_tuple,
    )

    print(f'\n{"="*64}')
    print('Conditional probability plot')
    print('='*64)
    make_conditional_plot(
        question_source, models_to_use, out_dir,
        l3_to_image, l3_to_l12s, l3_to_question, l12_to_question,
        vlm_loader, source_tuple,
    )

    make_combined_table(models_to_use)

    print('\nDone.')


if __name__ == '__main__':
    main()
