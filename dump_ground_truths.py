#!/usr/bin/env python3
"""
Dump every question (HumanGen + AIGen, L3 + L1/L2) with all the metadata that
data_utils exposes, to a JSON file: { question_id: {...} }.

Per-question fields:
    dataset          'HumanGen' | 'AIGen'
    level            3 | 1 | 2
    image_id         e.g. '000021762'
    image_path       absolute path to the image
    question         question text
    options          {'A': ..., 'B': ...}
    correct_answer   'A' | 'B'                  (the ground truth)
    reasoning        generator reasoning trace  (L3 only)
    category         L1 taxonomy category       (level-1 questions only)
    relation_type    spatial/interactional/...  (level-2 questions only)
    l3_id            parent L3 id               (L1/L2 questions only)
    l12_ids          child L1/L2 ids            (L3 questions only)

Run:
    conda run -n ai2thor3 python3 dump_ground_truths.py
"""

import os, json

from data_utils import load_HumanGen_data, load_AIGen_data

SCRIPT_DIR    = os.path.dirname(os.path.abspath(__file__))
OUT_PATH      = os.path.join(SCRIPT_DIR, 'questions_dump.json')
IGNORE_STATUS = False   # False = respect _status filtering (matches human-study scoring)


def l3_entry(l3_id, q, image_id, image_path, l12_ids, dataset):
    return {
        'dataset':        dataset,
        'level':          3,
        'image_id':       image_id,
        'image_path':     image_path,
        'question':       q.get('question', ''),
        'options':        q.get('options', {}),
        'correct_answer': q.get('correct_answer', ''),
        'reasoning':      q.get('reasoning', ''),
        'l12_ids':        l12_ids,
    }


def l12_entry(l12_id, q, image_id, image_path, l3_id, dataset):
    entry = {
        'dataset':        dataset,
        'level':          q.get('level'),
        'image_id':       image_id,
        'image_path':     image_path,
        'question':       q.get('question', ''),
        'options':        q.get('options', {}),
        'correct_answer': q.get('correct_answer', ''),
        'l3_id':          l3_id,
    }
    # level-1 questions carry a taxonomy category; level-2 carry a relation_type
    if 'category' in q:
        entry['category'] = q['category']
    if 'relation_type' in q:
        entry['relation_type'] = q['relation_type']
    return entry


def collect_dataset(dataset, loader):
    """Return {qid: entry} for one dataset's L3 and L1/L2 questions."""
    l3_to_image, l3_to_l12s, l3_to_question, l12_to_question, image_to_path = \
        loader(ignore_status=IGNORE_STATUS)

    out = {}
    for l3_id, q in l3_to_question.items():
        image_id = l3_to_image[l3_id]
        out[l3_id] = l3_entry(l3_id, q, image_id, image_to_path.get(image_id, ''),
                              l3_to_l12s.get(l3_id, []), dataset)

    # parent lookup for the L1/L2s
    l12_parent = {l12_id: l3_id
                  for l3_id, l12_ids in l3_to_l12s.items()
                  for l12_id in l12_ids}
    for l12_id, q in l12_to_question.items():
        l3_id    = l12_parent.get(l12_id)
        image_id = l3_to_image.get(l3_id, l12_id.split('-')[2])
        out[l12_id] = l12_entry(l12_id, q, image_id, image_to_path.get(image_id, ''),
                                l3_id, dataset)
    return out


def collect_all():
    questions = {}
    for dataset, loader in (('HumanGen', load_HumanGen_data), ('AIGen', load_AIGen_data)):
        questions.update(collect_dataset(dataset, loader))
    return questions


def summarize(questions):
    from collections import Counter
    by = Counter((e['dataset'], e['level']) for e in questions.values())
    for (ds, lvl), n in sorted(by.items()):
        print(f'  {ds:9s} L{lvl}: {n}')


def main():
    questions = collect_all()
    with open(OUT_PATH, 'w') as f:
        json.dump(questions, f, indent=2, sort_keys=True)
    print(f'Wrote {len(questions)} questions to {OUT_PATH}')
    summarize(questions)


if __name__ == '__main__':
    main()
