#!/usr/bin/env python3
"""
fetch_question.py

For an L3 ID  → returns (l3_dict, {l12_id: l12_dict, ...})
For an L12 ID → returns l12_dict

ID formats:
    AIGen-L3-<image_id>-0
    AIGen-L<1|2>-<image_id>-0-<idx>
    HumanGen-L3-<image_id>-<qnum>
    HumanGen-L<1|2>-<image_id>-<qnum>-<idx>

Usage:
    python3 fetch_question.py <question_id>
"""

import glob
import json
import os
import sys

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
FULLAI_BASE = os.path.join(SCRIPT_DIR, 'FullAIGenData')


def fetch_question(question_id: str):
    """
    L3 ID  → (l3_dict, {l12_id: l12_dict})
    L12 ID → l12_dict
    """
    parts    = question_id.split('-')
    source   = parts[0]   # 'AIGen' or 'HumanGen'
    level    = parts[1]   # 'L3', 'L1', 'L2'
    image_id = parts[2]
    qnum     = parts[3]

    if level == 'L3':
        l3_dict  = _fetch_l3_dict(source, image_id, qnum)
        l12_dict = _fetch_associated_l12s(source, image_id, qnum)
        return l3_dict, l12_dict
    else:
        return _fetch_l12_dict(source, level, image_id, qnum, idx=int(parts[4]))


# ── Internal helpers ───────────────────────────────────────────────────────────

def _fetch_l3_dict(source: str, image_id: str, qnum: str) -> dict:
    if source == 'AIGen':
        pattern = os.path.join(
            FULLAI_BASE, 'outputs_kevin_v1_*', 'generated', 'suitable',
            f'{image_id}-{qnum}-output.json',
        )
    else:
        pattern = os.path.join(
            SCRIPT_DIR, 'outputs_kevin_v1_*', 'human_generated',
            f'{image_id}-{qnum}-output.json',
        )
    matches = glob.glob(pattern)
    if not matches:
        raise FileNotFoundError(f'No source file found matching: {pattern}')
    with open(matches[0]) as f:
        return json.load(f)


def _fetch_associated_l12s(source: str, image_id: str, qnum: str) -> dict:
    """Return {l12_id: l12_dict} for every L1/L2 associated with the given L3."""
    if source == 'AIGen':
        pattern = os.path.join(
            FULLAI_BASE, 'examples_5_12', f'*__{image_id}',
            'level1_2_questions.json',
        )
        def make_id(level_num, idx):
            return f'AIGen-L{level_num}-{image_id}-{qnum}-{idx}'
    else:
        pattern = os.path.join(
            SCRIPT_DIR, 'outputs_kevin_v1_*', 'human_generated',
            f'{image_id}-{qnum}-output-L1L2.json',
        )
        def make_id(level_num, idx):
            return f'HumanGen-L{level_num}-{image_id}-{qnum}-{idx}'

    matches = glob.glob(pattern)
    if not matches:
        return {}   # no L12 file found — return empty rather than crash

    with open(matches[0]) as f:
        data = json.load(f)

    result = {}
    for level_num in [1, 2]:
        for idx, q in enumerate(data.get(f'level{level_num}', [])):
            result[make_id(level_num, idx)] = q
    return result


def _fetch_l12_dict(source: str, level: str, image_id: str, qnum: str, idx: int) -> dict:
    level_num = int(level[1])
    level_key = f'level{level_num}'

    if source == 'AIGen':
        pattern = os.path.join(
            FULLAI_BASE, 'examples_5_12', f'*__{image_id}',
            'level1_2_questions.json',
        )
    else:
        pattern = os.path.join(
            SCRIPT_DIR, 'outputs_kevin_v1_*', 'human_generated',
            f'{image_id}-{qnum}-output-L1L2.json',
        )

    matches = glob.glob(pattern)
    if not matches:
        raise FileNotFoundError(f'No source file found matching: {pattern}')

    with open(matches[0]) as f:
        data = json.load(f)

    questions = data.get(level_key, [])
    if idx >= len(questions):
        raise IndexError(
            f'Index {idx} out of range for {level_key} '
            f'(file has {len(questions)} entries): {matches[0]}'
        )
    return questions[idx]


# ── CLI ────────────────────────────────────────────────────────────────────────

def _print_result(question_id: str, result) -> None:
    if isinstance(result, tuple):
        l3_dict, l12_dict = result
        print(f'┌── L3: {question_id}')
        for line in json.dumps(l3_dict, indent=2).splitlines():
            print(f'│  {line}')
        print(f'│')
        print(f'└── Associated L1/L2 questions ({len(l12_dict)} total)')
        items = list(l12_dict.items())
        for i, (l12_id, l12_q) in enumerate(items):
            connector = '   ├──' if i < len(items) - 1 else '   └──'
            print(f'{connector} {l12_id}')
            for line in json.dumps(l12_q, indent=2).splitlines():
                print(f'   │  {line}' if i < len(items) - 1 else f'      {line}')
    else:
        print(json.dumps(result, indent=2))


if __name__ == '__main__':
    if len(sys.argv) != 2:
        print(f'Usage: python3 {os.path.basename(__file__)} <question_id>', file=sys.stderr)
        sys.exit(1)

    try:
        result = fetch_question(sys.argv[1])
        _print_result(sys.argv[1], result)
    except (FileNotFoundError, IndexError) as e:
        print(f'Error: {e}', file=sys.stderr)
        sys.exit(1)
