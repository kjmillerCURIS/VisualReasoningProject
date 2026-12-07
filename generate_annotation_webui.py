#!/usr/bin/env python3
"""
Generates AnnotationWebUI/ with images and data.json for the reasoning-step
annotation tool.

Run:
    conda run -n ai2thor3 python3 generate_annotation_webui.py
"""

import json, os, shutil, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_utils import load_HumanGen_data, load_AIGen_data

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR    = os.path.join(SCRIPT_DIR, 'AnnotationWebUI')
IMG_DIR    = os.path.join(OUT_DIR, 'images')

os.makedirs(IMG_DIR, exist_ok=True)


def build_source(l3_to_image, l3_to_question, image_to_path, source_label):
    """Returns { image_ids: [...], by_image: { img_id: [question_entries] } }"""
    by_image = {}
    for l3_id, img_id in l3_to_image.items():
        if img_id not in by_image:
            src = image_to_path.get(img_id, '')
            ext = os.path.splitext(src)[1] if src else '.png'
            img_base = f'{source_label}__{img_id}{ext}'
            img_dest = os.path.join(IMG_DIR, img_base)
            if src and os.path.exists(src):
                if not os.path.exists(img_dest):
                    shutil.copy2(src, img_dest)
                img_rel = f'images/{img_base}'
            else:
                print(f'  WARNING: image not found for {img_id}')
                img_rel  = ''
                img_base = ''
            by_image[img_id] = {'image': img_rel, 'image_base': img_base, 'questions': []}

        q = l3_to_question[l3_id]
        correct_key   = q['correct_answer']
        incorrect_key = 'B' if correct_key == 'A' else 'A'
        by_image[img_id]['questions'].append({
            'id':        l3_id,
            'image_id':  img_id,
            'image':     by_image[img_id]['image'],
            'image_base': by_image[img_id]['image_base'],
            'question':  q['question'],
            'correct':   q['options'][correct_key],
            'incorrect': q['options'][incorrect_key],
            'reasoning': q.get('reasoning', ''),
        })

    return {
        'image_ids': sorted(by_image.keys()),
        'by_image':  {img_id: v['questions'] for img_id, v in by_image.items()},
    }


print('Loading HumanGen data...')
hg_l3_to_image, _, hg_l3_to_question, _, hg_image_to_path = load_HumanGen_data(ignore_status=False)
n_hg_imgs = len(set(hg_l3_to_image.values()))
print(f'  {len(hg_l3_to_question)} L3 questions across {n_hg_imgs} images')

print('Loading AIGen data...')
ai_l3_to_image, _, ai_l3_to_question, _, ai_image_to_path = load_AIGen_data(ignore_status=False)
n_ai_imgs = len(set(ai_l3_to_image.values()))
print(f'  {len(ai_l3_to_question)} L3 questions across {n_ai_imgs} images')

print('Building HumanGen entries + copying images...')
hg_data = build_source(hg_l3_to_image, hg_l3_to_question, hg_image_to_path, 'HumanGen')
print(f'  {len(hg_data["image_ids"])} images')

print('Building AIGen entries + copying images...')
ai_data = build_source(ai_l3_to_image, ai_l3_to_question, ai_image_to_path, 'AIGen')
print(f'  {len(ai_data["image_ids"])} images')

data_path = os.path.join(OUT_DIR, 'data.json')
with open(data_path, 'w') as f:
    json.dump({'HumanGen': hg_data, 'AIGen': ai_data}, f, indent=2)
print(f'Wrote {data_path}')
print('Done. Open AnnotationWebUI/index.html in a browser.')
