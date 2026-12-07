#!/usr/bin/env python3
"""
cluster_by_l1l2.py

Represents each L3 question as a raw count vector of its L1+L2 question
categories, then clusters with BisectingKMeans(n_clusters=8).

Outputs:
    ClusteringByL1L2/clusters.json   — clusterings for k=2..8
    ClusteringByL1L2/model.joblib    — fitted model
"""

import json
import os
from collections import Counter

import joblib
import numpy as np
from sklearn.cluster import BisectingKMeans
from sklearn.metrics import pairwise_distances_argmin

from split_datasets_for_human_subjects import load_AIGen_data, load_HumanGen_data

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR    = os.path.join(SCRIPT_DIR, 'ClusteringByL1L2')
N_CLUSTERS = 8

ALL_CATEGORIES = [
    'action', 'color', 'counting', 'emotion', 'fine_grained',
    'functional', 'interactional', 'localization', 'object_recognition',
    'ocr', 'orientation', 'scene_state', 'social/emotional', 'spatial',
    'texture_material',
]
CAT_INDEX  = {c: i for i, c in enumerate(ALL_CATEGORIES)}
N_FEATURES = len(ALL_CATEGORIES)


def get_category(q: dict) -> str:
    return q.get('category') or q.get('relation_type') or 'unknown'


def build_feature_vector(l3_id: str, l3_to_l12s: dict, l12_to_question: dict) -> np.ndarray:
    vec = np.zeros(N_FEATURES, dtype=np.float64)
    for l12_id in l3_to_l12s.get(l3_id, []):
        cat = get_category(l12_to_question.get(l12_id, {}))
        if cat in CAT_INDEX:
            vec[CAT_INDEX[cat]] += 1
    return vec


def bisecting_history(model: BisectingKMeans, X: np.ndarray) -> list[dict]:
    """
    Reconstruct the split sequence from a fitted BisectingKMeans model.
    Returns a list of dicts, one per k (1 through n_clusters):
        { 'n_clusters': int, 'centers': np.array, 'labels': np.array }
    """
    root   = model._bisecting_tree
    X_mean = getattr(model, '_X_mean', 0)

    active  = [root]
    history = []

    def snapshot():
        centers = np.array([n.center + X_mean for n in active])
        labels  = pairwise_distances_argmin(X, centers)
        history.append({'n_clusters': len(active), 'centers': centers, 'labels': labels})

    snapshot()  # k=1

    while True:
        splittable = [n for n in active if n.left is not None]
        if not splittable:
            break
        to_split = max(splittable, key=lambda n: n.score)
        active   = [n for n in active if n is not to_split]
        active  += [to_split.left, to_split.right]
        snapshot()

    return history


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print('Loading AIGen data...')
    ai_l3_to_image, ai_l3_to_l12s, ai_l3_to_question, ai_l12_to_question, _ = load_AIGen_data()
    n_ai = len(ai_l3_to_image)
    print(f'  {n_ai} L3s')

    print('Loading HumanGen data...')
    hu_l3_to_image, hu_l3_to_l12s, hu_l3_to_question, hu_l12_to_question, _ = load_HumanGen_data()
    n_hu = len(hu_l3_to_image)
    print(f'  {n_hu} L3s')

    # Number of HumanGen L3s per image (for per-image down-weighting)
    image_to_hu_count = Counter(hu_l3_to_image.values())

    # Build data arrays — deterministic order
    ids           = []
    vectors       = []
    weights       = []
    question_dicts = []

    for l3_id in sorted(ai_l3_to_image):
        ids.append(l3_id)
        vectors.append(build_feature_vector(l3_id, ai_l3_to_l12s, ai_l12_to_question))
        weights.append(1.0)
        q = dict(ai_l3_to_question[l3_id])
        q['l3_id'] = l3_id
        question_dicts.append(q)

    for l3_id in sorted(hu_l3_to_image):
        image_id   = hu_l3_to_image[l3_id]
        n_per_img  = image_to_hu_count[image_id]
        weight     = n_ai / (n_hu * n_per_img)
        ids.append(l3_id)
        vectors.append(build_feature_vector(l3_id, hu_l3_to_l12s, hu_l12_to_question))
        weights.append(weight)
        q = dict(hu_l3_to_question[l3_id])
        q['l3_id'] = l3_id
        question_dicts.append(q)

    X = np.array(vectors)   # shape: (n_l3s, n_categories)
    W = np.array(weights)

    print(f'\nFitting BisectingKMeans(n_clusters={N_CLUSTERS}) on {len(ids)} L3 questions...')
    model = BisectingKMeans(
        n_clusters=N_CLUSTERS,
        bisecting_strategy='biggest_inertia',
        random_state=42,
    )
    model.fit(X, sample_weight=W)

    history = bisecting_history(model, X)

    # Build output — skip k=1 (trivial single cluster), keep k=2..8
    output = {}
    for h in history[1:]:
        k       = h['n_clusters']
        centers = h['centers']
        labels  = h['labels']
        clusters = []
        for ci in range(k):
            centroid_dict  = {cat: float(centers[ci, j]) for j, cat in enumerate(ALL_CATEGORIES)}
            member_indices = [i for i, lbl in enumerate(labels) if lbl == ci]
            points         = [question_dicts[i] for i in member_indices]
            clusters.append({'centroid': centroid_dict, 'points': points})
        output[str(k)] = clusters
        sizes = [len(c['points']) for c in clusters]
        print(f'  k={k}: cluster sizes {sizes}')

    json_path = os.path.join(OUT_DIR, 'clusters.json')
    with open(json_path, 'w') as f:
        json.dump(output, f, indent=2)
    print(f'\nSaved clusters → {json_path}')

    model_path = os.path.join(OUT_DIR, 'model.joblib')
    joblib.dump(model, model_path)
    print(f'Saved model    → {model_path}')


if __name__ == '__main__':
    main()
