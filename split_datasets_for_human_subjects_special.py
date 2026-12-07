"""
split_datasets_for_human_subjects_special.py

A special human-study split generator. Unlike split_datasets_for_human_subjects.py:
  * Only L3 questions are sampled: 15 from HumanGen + 30 from AIGen per split.
  * Sampling is driven by existing human-answer COVERAGE (from HumanStudyResults/):
      - each 0-coverage L3 gets 3 copies in the sampling list,
      - each 1-coverage L3 gets 2 copies,
      - each 2-coverage L3 gets 1 copy,
      - L3s with >=3 coverage are not sampled.
    The list is shuffled thoroughly, then dealt into splits.
  * For each split we walk the list, moving questions into the split, subject to:
      - no two copies of the same question in one split (subsequent copies are skipped),
      - no two questions with the same image id in one split.
  * If a split can't be filled, we crash BEFORE writing anything.

Each split becomes a functioning WebUI directory, just like the sibling script.

Run:
    conda run -n ai2thor3 python3 split_datasets_for_human_subjects_special.py <num_splits> --seed <int>
"""

import argparse
import glob
import json
import os
import random
import shutil
import sys

from data_utils import SCRIPT_DIR, load_AIGen_data, load_HumanGen_data

HUMAN_STUDY_RESULTS = os.path.join(SCRIPT_DIR, 'HumanStudyResults')
N_HUMANGEN = 15
N_AIGEN    = 30


# ── Coverage + sampling list ────────────────────────────────────────────────────

def compute_coverage(l3_ids: set) -> dict:
    """
    coverage[qid] = number of human subjects (HumanStudyResults files) that gave a
    non-empty answer for that L3 question. Every qid in l3_ids gets an entry (>=0).
    """
    coverage = {qid: 0 for qid in l3_ids}
    for fpath in glob.glob(os.path.join(HUMAN_STUDY_RESULTS, 'human_outputs-*.json')):
        with open(fpath) as f:
            outputs = json.load(f)
        for qid, rec in outputs.items():
            if qid in coverage and isinstance(rec, dict) and rec.get('pred'):
                coverage[qid] += 1
    return coverage


def build_sampling_list(l3_ids: set, coverage: dict) -> list:
    """0-coverage x3, 1-coverage x2, 2-coverage x1; >=3 coverage omitted."""
    copies_for = {0: 3, 1: 2, 2: 1}
    sampling = []
    for qid in sorted(l3_ids):
        sampling.extend([qid] * copies_for.get(coverage[qid], 0))
    return sampling


# ── Splitting ────────────────────────────────────────────────────────────────────

def die(msg: str):
    print('\n' + '!' * 72, file=sys.stderr)
    print('CANNOT BUILD SPLITS: ' + msg, file=sys.stderr)
    print('!' * 72 + '\n', file=sys.stderr)
    sys.exit(1)


def make_splits(sampling_list: list, l3_to_image: dict, per_split: int,
                num_splits: int, dataset_name: str, fallback_qids: list | None = None) -> list:
    """
    Deal `sampling_list` into `num_splits` splits of `per_split` questions each.
    Walk the (shuffled) remaining list per split; place a copy only if its qid and
    its image are not already in the split, otherwise leave it for later splits.

    If a split can't be filled from the weighted list and `fallback_qids` is given,
    top it up by sampling those higher-coverage questions uniformly at random (still
    respecting the no-duplicate-qid / no-duplicate-image rules). Crashes only if the
    split still can't be filled.
    """
    remaining = list(sampling_list)
    splits = []
    for s in range(num_splits):
        chosen, chosen_qids, chosen_images, leftover = [], set(), set(), []
        for qid in remaining:
            img = l3_to_image[qid]
            if len(chosen) < per_split and qid not in chosen_qids and img not in chosen_images:
                chosen.append(qid)
                chosen_qids.add(qid)
                chosen_images.add(img)
            else:
                leftover.append(qid)   # duplicate qid, image clash, or split already full

        # Fallback: fill any remaining slots uniformly at random from higher-coverage questions.
        if len(chosen) < per_split and fallback_qids:
            pool = list(fallback_qids)
            random.shuffle(pool)
            for qid in pool:
                if len(chosen) >= per_split:
                    break
                img = l3_to_image[qid]
                if qid not in chosen_qids and img not in chosen_images:
                    chosen.append(qid)
                    chosen_qids.add(qid)
                    chosen_images.add(img)

        if len(chosen) < per_split:
            die(f'{dataset_name}: split #{s} only reached {len(chosen)}/{per_split} questions '
                f'(ran out of non-conflicting copies'
                f'{" even with higher-coverage fill" if fallback_qids else ""}). '
                f'Ask for fewer splits{"" if fallback_qids else " or pass --fill-high-coverage"}.')
        remaining = leftover
        splits.append(chosen)
    return splits


# ── Website entry ────────────────────────────────────────────────────────────────

def make_question_entry(qid: str, image_id: str, question_dict: dict) -> dict:
    return {
        'id':         qid,
        'image_base': f'{image_id}.png',
        'question':   question_dict['question'],
        'options':    question_dict['options'],
        'flip':       random.choice([True, False]),
    }


# ── Main ─────────────────────────────────────────────────────────────────────────

def generate(num_splits: int, seed: int, fill_high_coverage: bool = False):
    random.seed(seed)
    seed_tag = f'special-seed{seed}'
    print(f'Random seed: {seed} | num_splits: {num_splits} | fill_high_coverage: {fill_high_coverage}')

    print('Loading AIGen data...')
    (ai_l3_to_image, _, ai_l3_to_question, _, ai_image_to_path) = load_AIGen_data(ignore_status=False)
    print('Loading HumanGen data...')
    (hu_l3_to_image, _, hu_l3_to_question, _, hu_image_to_path) = load_HumanGen_data(ignore_status=False)
    image_to_path = {**ai_image_to_path, **hu_image_to_path}

    # Coverage-weighted sampling lists (0-cov x3, 1-cov x2, 2-cov x1), shuffled thoroughly.
    ai_cov = compute_coverage(set(ai_l3_to_question))
    hu_cov = compute_coverage(set(hu_l3_to_question))
    ai_list = build_sampling_list(set(ai_l3_to_question), ai_cov)
    hu_list = build_sampling_list(set(hu_l3_to_question), hu_cov)
    random.shuffle(ai_list)
    random.shuffle(hu_list)

    # Higher-coverage fallback pools (coverage >= 3) — only used when the flag is set.
    ai_fallback = [q for q in ai_l3_to_question if ai_cov[q] >= 3] if fill_high_coverage else None
    hu_fallback = [q for q in hu_l3_to_question if hu_cov[q] >= 3] if fill_high_coverage else None
    print(f'  AIGen: {len(ai_list)} weighted copies'
          f'{f", {len(ai_fallback)} higher-coverage fallback" if ai_fallback is not None else ""}')
    print(f'  HumanGen: {len(hu_list)} weighted copies'
          f'{f", {len(hu_fallback)} higher-coverage fallback" if hu_fallback is not None else ""}')

    # Build ALL splits first; make_splits crashes before anything is written if infeasible.
    ai_splits = make_splits(ai_list, ai_l3_to_image, N_AIGEN,    num_splits, 'AIGen',    ai_fallback)
    hu_splits = make_splits(hu_list, hu_l3_to_image, N_HUMANGEN, num_splits, 'HumanGen', hu_fallback)
    print(f'All {num_splits} splits are fillable. Writing websites...')

    webui_dir = os.path.join(SCRIPT_DIR, 'WebUI_resources')

    for i in range(num_splits):
        entries = []
        for qid in ai_splits[i]:
            entries.append(make_question_entry(qid, ai_l3_to_image[qid], ai_l3_to_question[qid]))
        for qid in hu_splits[i]:
            entries.append(make_question_entry(qid, hu_l3_to_image[qid], hu_l3_to_question[qid]))

        random.shuffle(entries)   # one last shuffle so datasets are interleaved

        out_dir = os.path.join(SCRIPT_DIR, 'HumanStudyWebUIs', f'HumanSubject-{seed_tag}-{i}')
        img_dir = os.path.join(out_dir, f'images-{seed_tag}-{i}')
        os.makedirs(img_dir, exist_ok=True)

        with open(os.path.join(out_dir, f'questions-{seed_tag}-{i}.json'), 'w') as f:
            json.dump(entries, f, indent=2)

        seen_images = set()
        for entry in entries:
            image_id = os.path.splitext(entry['image_base'])[0]
            if image_id in seen_images:
                continue
            seen_images.add(image_id)
            shutil.copy2(image_to_path[image_id], os.path.join(img_dir, entry['image_base']))

        for fname in ['app.js', 'index.html', 'style.css']:
            shutil.copy2(os.path.join(webui_dir, fname), os.path.join(out_dir, fname))
        shutil.copytree(os.path.join(webui_dir, 'break_gifs'),
                        os.path.join(out_dir, 'break_gifs'), dirs_exist_ok=True)

        print(f'HumanSubject-{seed_tag}-{i}: {len(entries)} questions '
              f'({len(ai_splits[i])} AIGen-L3, {len(hu_splits[i])} HumanGen-L3), '
              f'{len(seen_images)} unique images')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description=('Special human-study splitter: L3 only, coverage-weighted sampling '
                     '(15 HumanGen + 30 AIGen per split).'),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('num_splits', type=int, help='Number of splits to generate')
    parser.add_argument('--seed', type=int, required=True, metavar='INT',
                        help='Random seed (also embedded in the output path)')
    parser.add_argument('--fill-high-coverage', action='store_true',
                        help='If a split runs out of weighted (coverage<=2) copies, top it up by '
                             'uniformly sampling higher-coverage (>=3) questions instead of crashing.')
    args = parser.parse_args()
    if args.num_splits < 1:
        parser.error('num_splits must be >= 1')
    generate(num_splits=args.num_splits, seed=args.seed, fill_high_coverage=args.fill_high_coverage)
