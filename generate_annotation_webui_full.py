#!/usr/bin/env python3
"""
Generates AnnotationWebUIFull/ — a walkthrough-only annotation UI over ALL
HumanGen + AIGen L3 questions, seeded with any existing AnnotationWebUI annotations.

Run:
    conda run -n ai2thor3 python3 generate_annotation_webui_full.py
"""

import json, os, random, shutil

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_UI  = os.path.join(SCRIPT_DIR, 'AnnotationWebUI')
OUT_DIR = os.path.join(SCRIPT_DIR, 'AnnotationWebUIFull')

os.makedirs(OUT_DIR, exist_ok=True)

# Load data.json (built by generate_annotation_webui.py)
data_src = os.path.join(SRC_UI, 'data.json')
with open(data_src) as f:
    data = json.load(f)

# Collect all L3 IDs
def all_ids(section):
    return [q['id']
            for img_id in section['image_ids']
            for q in section['by_image'][img_id]]

hg_ids = all_ids(data['HumanGen'])
ai_ids = all_ids(data['AIGen'])
combined = hg_ids + ai_ids
random.seed(42)
random.shuffle(combined)
print(f'Total questions: {len(combined)}  ({len(hg_ids)} HumanGen + {len(ai_ids)} AIGen)')

# Write questions.json
q_path = os.path.join(OUT_DIR, 'questions.json')
with open(q_path, 'w') as f:
    json.dump(combined, f, indent=2)
print(f'Wrote questions.json')

# Copy data.json
shutil.copy2(data_src, os.path.join(OUT_DIR, 'data.json'))
print('Copied data.json')

# Copy images/
img_src = os.path.join(SRC_UI, 'images')
img_dst = os.path.join(OUT_DIR, 'images')
if os.path.exists(img_dst):
    shutil.rmtree(img_dst)
shutil.copytree(img_src, img_dst)
n_imgs = len(os.listdir(img_dst))
print(f'Copied images/ ({n_imgs} files)')

# Seed annotations.json from existing AnnotationWebUI/annotations.json
orig_ann = os.path.join(SRC_UI, 'annotations.json')
if os.path.exists(orig_ann):
    with open(orig_ann) as f:
        src_ann = json.load(f)
    items = src_ann.get('items', {})
    print(f'Seeding {len(items)} existing annotation(s) from AnnotationWebUI/annotations.json')
else:
    items = {}
    print('No existing annotations.json found — starting fresh')

ann_path = os.path.join(OUT_DIR, 'annotations.json')
with open(ann_path, 'w') as f:
    json.dump({'items': items}, f, indent=2)
print(f'Wrote annotations.json')
print('Done. Open AnnotationWebUIFull/index.html in a browser.')
