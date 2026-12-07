#!/usr/bin/env python3
"""
make_l12_review_webuis.py

Generates L1/L2 review WebUI folders for AIGen and HumanGen datasets.

Output:
    L12ReviewWebUI_AIGen/
    L12ReviewWebUI_HumanGen/

Each folder contains questions.json, images/, index.html, app.js, style.css.
Open index.html in Chrome/Edge and pick the folder to start reviewing.
Answers are saved to answers.json inside the same folder.
"""

import argparse
import json
import os
import re
import shutil
from pathlib import Path

from data_utils import SCRIPT_DIR, load_AIGen_data, load_HumanGen_data

WEBUI_RESOURCES = os.path.join(SCRIPT_DIR, 'WebUI_l12review_resources')


def build_questions(l3_to_image, l3_to_l12s, l3_to_question, l12_to_question):
    questions = []
    for l3_id, l12_ids in l3_to_l12s.items():
        l3_q     = l3_to_question[l3_id]
        image_id = l3_to_image[l3_id]
        for l12_id in l12_ids:
            l12_q = l12_to_question[l12_id]
            questions.append({
                'l12_id':         l12_id,
                'question':       l12_q.get('question', ''),
                'options':        l12_q.get('options', {}),
                'correct_answer': l12_q.get('correct_answer', ''),
                'l3_id':             l3_id,
                'l3_question':       l3_q.get('question', ''),
                'l3_options':        l3_q.get('options', {}),
                'l3_correct_answer': l3_q.get('correct_answer', ''),
                'image_base':     f'{image_id}.png',
            })
    return questions


def make_webui(out_dir, questions, image_to_path, force=False):
    # Guard: never silently rebuild a folder that already holds review progress, since
    # regenerating questions.json desyncs it from answers.json's current_index.
    answers_path = os.path.join(out_dir, 'answers.json')
    if os.path.exists(answers_path) and not force:
        print(f'  REFUSING to overwrite {os.path.basename(out_dir)}: it already has answers.json '
              f'(review progress). Move/rename it, or re-run with --force.')
        return

    os.makedirs(out_dir, exist_ok=True)
    img_dir = os.path.join(out_dir, 'images')
    os.makedirs(img_dir, exist_ok=True)

    with open(os.path.join(out_dir, 'questions.json'), 'w') as f:
        json.dump(questions, f, indent=2)

    seen = set()
    for q in questions:
        image_id = os.path.splitext(q['image_base'])[0]
        if image_id in seen:
            continue
        seen.add(image_id)
        shutil.copy2(image_to_path[image_id], os.path.join(img_dir, q['image_base']))

    for fname in ['index.html', 'app.js', 'style.css']:
        shutil.copy2(os.path.join(WEBUI_RESOURCES, fname), os.path.join(out_dir, fname))

    print(f'  {os.path.basename(out_dir)}: {len(questions)} questions, {len(seen)} images')


def image_ids_in_folders(folders):
    """Image ids owned by the given source folders (from their <index>-<qnum>-output.json files)."""
    pat = re.compile(r'^(\d+)-(\d+)-output\.json$')
    image_ids = set()
    for folder in folders:
        p = Path(folder)
        if not p.exists():
            print(f'  WARNING: --only-folder not found: {folder}')
            continue
        for f in p.glob('*-output.json'):
            m = pat.match(f.name)
            if m:
                image_ids.add(m.group(1))
    return image_ids


def suffix_for(folders):
    """Sanitized dir suffix built from the --only-folder path(s)."""
    parts = []
    for folder in folders:
        rel = os.path.relpath(os.path.abspath(folder), SCRIPT_DIR)
        parts.append(re.sub(r'[^A-Za-z0-9]+', '_', rel).strip('_'))
    return '__' + '__'.join(parts)


def main():
    parser = argparse.ArgumentParser(
        description=('Generate L1/L2 review WebUIs. With --only-folder, restricts the review to '
                     'the images owned by that source folder and writes to a separate, suffixed '
                     'output dir so existing review folders (and their answers.json) are untouched.'))
    parser.add_argument('--only-folder', action='append', default=None, metavar='PATH',
                        help='Only include images from this source folder (repeatable).')
    parser.add_argument('--force', action='store_true',
                        help='Rebuild even if the output folder already has an answers.json '
                             '(this desyncs existing review progress).')
    args = parser.parse_args()

    only = args.only_folder
    keep = image_ids_in_folders(only) if only else None
    suffix = suffix_for(only) if only else ''
    if only:
        print(f'Restricting to {len(keep)} image(s) from: {", ".join(only)}')

    def emit(name, loader, image_to_path_key='image_to_path'):
        l3_to_image, l3_to_l12s, l3_to_question, l12_to_question, image_to_path = loader()
        questions = build_questions(l3_to_image, l3_to_l12s, l3_to_question, l12_to_question)
        if keep is not None:
            questions = [q for q in questions if os.path.splitext(q['image_base'])[0] in keep]
        if only and not questions:
            print(f'  {name}: no matching images — skipping')
            return
        make_webui(os.path.join(SCRIPT_DIR, f'L12ReviewWebUI_{name}{suffix}'), questions,
                   image_to_path, force=args.force)

    print('Loading AIGen data...')
    emit('AIGen', load_AIGen_data)

    print('Loading HumanGen data...')
    emit('HumanGen', load_HumanGen_data)

    print(f'\nDone! Open L12ReviewWebUI_<source>{suffix}/index.html in Chrome/Edge.')


if __name__ == '__main__':
    main()
