#!/usr/bin/env python3
"""
summarize_l12_review.py

Usage:
    python3 summarize_l12_review.py <webui_folder>

Reads questions.json and answers.json from the given folder and reports
how many answers were changed from the original correct_answer, along with
not-critical and low-quality counts.
"""

import json
import os
import sys


def main():
    if len(sys.argv) != 2:
        print('Usage: python3 summarize_l12_review.py <webui_folder>')
        sys.exit(1)

    folder = os.path.abspath(sys.argv[1])
    name   = os.path.basename(folder)

    if 'AIGen' in name:
        source = 'AIGen'
    elif 'HumanGen' in name:
        source = 'HumanGen'
    else:
        source = 'Unknown'

    questions_path = os.path.join(folder, 'questions.json')
    answers_path   = os.path.join(folder, 'answers.json')

    if not os.path.isfile(questions_path):
        print(f'Error: {questions_path} not found')
        sys.exit(1)
    if not os.path.isfile(answers_path):
        print(f'No answers.json found in {folder} — nothing reviewed yet.')
        sys.exit(0)

    with open(questions_path) as f:
        questions = json.load(f)
    with open(answers_path) as f:
        saved = json.load(f)

    answers = saved.get('answers', {})

    correct_answer_map = {q['l12_id']: q['correct_answer'] for q in questions}
    question_text_map  = {q['l12_id']: q['question']       for q in questions}

    total_answered  = len(answers)
    flipped         = []
    not_critical    = []
    low_quality     = []

    for l12_id, state in answers.items():
        orig = correct_answer_map.get(l12_id)
        ans  = state.get('answer')
        if ans is not None and ans != orig:
            flipped.append((l12_id, orig, ans, question_text_map.get(l12_id, '')))
        if state.get('not_critical'):
            not_critical.append(l12_id)
        if state.get('low_quality'):
            low_quality.append(l12_id)

    print(f'Dataset:          {source}  ({name})')
    print(f'Total questions:  {len(questions)}')
    print(f'Answered so far:  {total_answered}')
    print(f'Answers flipped:  {len(flipped)}')
    print(f'Not critical:     {len(not_critical)}')
    print(f'Low quality:      {len(low_quality)}')

    if flipped:
        print(f'\n── Flipped answers ({len(flipped)}) ──────────────────────────────')
        for l12_id, orig, new, qtext in flipped:
            short_q = qtext[:80] + ('…' if len(qtext) > 80 else '')
            print(f'  {l12_id}')
            print(f'    {orig} → {new}  |  {short_q}')

    if not_critical:
        print(f'\n── Marked not critical ({len(not_critical)}) ──────────────────────')
        for l12_id in not_critical:
            print(f'  {l12_id}')

    if low_quality:
        print(f'\n── Marked low quality ({len(low_quality)}) ────────────────────────')
        for l12_id in low_quality:
            print(f'  {l12_id}')


if __name__ == '__main__':
    main()
