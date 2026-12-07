#!/usr/bin/env python3
"""
visualize_l1l2_stats.py

1. Histogram: L1+L2 count per L3 for AIGen dataset (bin width = 1).
2. Histogram: same for HumanGen, fractionally weighted so L3s sharing an
   image are down-weighted proportionally.
3. Interactive loop: type "AI" or "Human" to sample a random L3 and see
   a category breakdown table for its associated L1/L2 questions.
"""

import os
import random
import sys
from collections import Counter, defaultdict

import matplotlib.pyplot as plt

from split_datasets_for_human_subjects import load_AIGen_data, load_HumanGen_data


# All possible category names (discovered from data; kept in fixed order).
ALL_CATEGORIES = [
    'action',
    'color',
    'counting',
    'emotion',
    'fine_grained',
    'functional',
    'interactional',
    'localization',
    'object_recognition',
    'ocr',
    'orientation',
    'scene_state',
    'social/emotional',
    'spatial',
    'texture_material',
]


def get_category(q: dict) -> str:
    return q.get('category') or q.get('relation_type') or 'unknown'


# ── Histograms ─────────────────────────────────────────────────────────────────

def plot_histograms(ai_l3_to_l12s, hu_l3_to_l12s, hu_l3_to_image):
    # AIGen: one count per L3
    ai_counts = [len(v) for v in ai_l3_to_l12s.values()]

    # HumanGen: weight each L3 by 1 / (# L3s sharing its image)
    image_l3_count = Counter(hu_l3_to_image.values())
    hu_counts  = []
    hu_weights = []
    for l3_id, l12s in hu_l3_to_l12s.items():
        hu_counts.append(len(l12s))
        hu_weights.append(1.0 / image_l3_count[hu_l3_to_image[l3_id]])

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, counts, weights, title in [
        (axes[0], ai_counts,  None,       'AIGen — L1+L2 questions per L3'),
        (axes[1], hu_counts,  hu_weights, 'HumanGen — L1+L2 questions per L3\n(image-weighted)'),
    ]:
        lo, hi = min(counts), max(counts)
        bins = [x - 0.5 for x in range(lo, hi + 2)]
        kw = dict(bins=bins, color='steelblue', edgecolor='white', linewidth=0.6)
        if weights is not None:
            kw['weights'] = weights
        ax.hist(counts, **kw)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel('# L1+L2 questions')
        ax.set_ylabel('Weighted count' if weights else 'Count')
        ax.set_xticks(range(lo, hi + 1))

    plt.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'l1l2_histograms.png')
    plt.savefig(out, dpi=150)
    print(f'Saved histograms → {out}')
    plt.show()


# ── Interactive loop ───────────────────────────────────────────────────────────

def print_category_table(l3_id: str, l3_question: dict, l12_ids: list, l12_to_question: dict):
    questions = [l12_to_question[lid] for lid in l12_ids]
    cat_counts = Counter(get_category(q) for q in questions)
    total = len(questions)

    print(f'\nL3: {l3_id}  ({total} L1+L2 questions)')
    print(f'Q:  {l3_question.get("question", "(no question field)")}')
    for key, val in l3_question.get('options', {}).items():
        print(f'    {key}: {val}')
    reasoning = l3_question.get('reasoning', '')
    if reasoning:
        print(f'Reasoning: {reasoning}')
    print()

    if total == 0:
        print('  (no L1/L2 questions found)\n')
        return

    # Column widths: wide enough for header or "N (100.0%)"
    sample_val = '99 (100.0%)'
    col_w = [max(len(c), len(sample_val)) for c in ALL_CATEGORIES]

    # Header row
    header = '  '.join(f'{c:^{w}}' for c, w in zip(ALL_CATEGORIES, col_w))
    sep    = '  '.join('-' * w for w in col_w)

    # Value row
    def fmt(c, w):
        n   = cat_counts.get(c, 0)
        pct = n / total * 100
        cell = f'{n} ({pct:.1f}%)' if n else '—'
        return f'{cell:^{w}}'

    values = '  '.join(fmt(c, w) for c, w in zip(ALL_CATEGORIES, col_w))

    print(header)
    print(sep)
    print(values)
    print()


def interactive_loop(ai_l3_to_l12s, ai_l3_to_question, ai_l12_to_question,
                     hu_l3_to_l12s, hu_l3_to_question, hu_l12_to_question):
    ai_ids = list(ai_l3_to_l12s.keys())
    hu_ids = list(hu_l3_to_l12s.keys())

    print('─' * 60)
    print('Interactive mode')
    print('  "AI"    → sample a random AIGen L3')
    print('  "Human" → sample a random HumanGen L3')
    print('  "quit"  → exit')
    print('─' * 60)

    while True:
        try:
            cmd = input('\n> ').strip()
        except (EOFError, KeyboardInterrupt):
            print('\nExiting.')
            break

        if cmd.lower() in ('quit', 'exit', 'q'):
            break
        elif cmd == 'AI':
            l3_id   = random.choice(ai_ids)
            l12_ids = ai_l3_to_l12s[l3_id]
            print_category_table(l3_id, ai_l3_to_question[l3_id], l12_ids, ai_l12_to_question)
        elif cmd == 'Human':
            l3_id   = random.choice(hu_ids)
            l12_ids = hu_l3_to_l12s[l3_id]
            print_category_table(l3_id, hu_l3_to_question[l3_id], l12_ids, hu_l12_to_question)
        else:
            print('  → Enter "AI", "Human", or "quit".')


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    print('Loading AIGen data...')
    ai_l3_to_image, ai_l3_to_l12s, ai_l3_to_question, ai_l12_to_question, _ = load_AIGen_data()
    print(f'  {len(ai_l3_to_image)} L3s, {sum(len(v) for v in ai_l3_to_l12s.values())} L12s')

    print('Loading HumanGen data...')
    hu_l3_to_image, hu_l3_to_l12s, hu_l3_to_question, hu_l12_to_question, _ = load_HumanGen_data()
    print(f'  {len(hu_l3_to_image)} L3s, {sum(len(v) for v in hu_l3_to_l12s.values())} L12s\n')

    plot_histograms(ai_l3_to_l12s, hu_l3_to_l12s, hu_l3_to_image)

    interactive_loop(ai_l3_to_l12s, ai_l3_to_question, ai_l12_to_question,
                     hu_l3_to_l12s, hu_l3_to_question, hu_l12_to_question)


if __name__ == '__main__':
    main()
