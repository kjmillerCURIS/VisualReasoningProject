import argparse
import copy
import json
import os
import random
import re
import shutil
from typing import Generator

from data_utils import SCRIPT_DIR, load_AIGen_data, load_HumanGen_data


# ── Part 1: Generators ────────────────────────────────────────────────────────

def split_pair_generator(num_l3s_per_pair: int, l3_to_image: dict) -> Generator[list, None, None]:
    """
    Yields random batches of `num_l3s_per_pair` L3 IDs such that no two L3s
    in a batch map to the same image. Cycles through the full set before
    reshuffling to keep batches non-overlapping over time.
    """
    orig_l3_ids = sorted(l3_to_image.keys())
    cur_l3_ids = copy.deepcopy(orig_l3_ids)

    while True:
        if len(cur_l3_ids) < num_l3s_per_pair:
            cur_l3_ids = copy.deepcopy(orig_l3_ids)

        cur_batch = []
        images_in_batch = set()

        for _ in range(num_l3s_per_pair):
            # Shuffle candidates and pick the first one whose image isn't in the batch.
            # If all remaining candidates conflict (unavoidable), fall back to any pick.
            candidates = list(cur_l3_ids)
            random.shuffle(candidates)
            chosen = next(
                (c for c in candidates if l3_to_image[c] not in images_in_batch),
                candidates[0],
            )
            cur_l3_ids.remove(chosen)
            cur_batch.append(chosen)
            images_in_batch.add(l3_to_image[chosen])

        yield cur_batch


def split_ids_generator(
    K: int,
    N3: int,
    N12: int,
    l3_to_image: dict,
    l3_to_l12s: dict,
) -> Generator[dict, None, None]:
    """
    Yields K splits, each a dict {'L3': [...], 'L12': [...]}.

    Splits are generated in paired batches of 2*N3 L3s. Within each pair the
    two subjects receive disjoint halves of those L3s, and each subject's L12s
    are drawn from the *other* subject's L3s — so no subject ever sees both an
    L3 question and an L1/L2 directly associated with it.

    L12 sampling: if fewer than N12 L12s are available across the paired L3s,
    all of them are used. Otherwise, one L12 is drawn per bucket (per L3) in
    round-robin order until N12 samples are collected.

    Parameters
    ----------
    K   : total number of splits to yield (must be even)
    N3  : L3 questions per split
    N12 : target L12 questions per split
    l3_to_image : l3_id -> image_id
    l3_to_l12s  : l3_id -> list of l12_ids
    """
    assert K % 2 == 0, "K must be even"

    pair_gen = split_pair_generator(2 * N3, l3_to_image)

    for _ in range(K // 2):
        split_pair = next(pair_gen)

        for parity in [0, 1]:
            split = {'L3': [], 'L12': []}

            # This subject's L3s: every other element starting at parity
            split['L3'] = list(split_pair[parity::2])

            # L12 pool: the L12s associated with the *other* subject's L3s
            other_l3_ids = split_pair[(1 - parity)::2]
            buckets = [copy.deepcopy(l3_to_l12s[l3_id]) for l3_id in other_l3_ids]

            total_available = sum(len(b) for b in buckets)

            if total_available <= N12:
                for bucket in buckets:
                    split['L12'].extend(bucket)
            else:
                # Round-robin: one sample per non-empty bucket per pass, until N12 total
                active = [b for b in buckets if b]
                sampled = []
                while len(sampled) < N12 and active:
                    still_active = []
                    for bucket in active:
                        if len(sampled) < N12:
                            item = bucket.pop(random.randint(0, len(bucket) - 1))
                            sampled.append(item)
                        if bucket:
                            still_active.append(bucket)
                    active = still_active
                split['L12'] = sampled

            yield split


# ── Helpers ────────────────────────────────────────────────────────────────────

def make_question_entry(qid: str, image_id: str, question_dict: dict) -> dict:
    return {
        'id':         qid,
        'image_base': f'{image_id}.png',
        'question':   question_dict['question'],
        'options':    question_dict['options'],
        'flip':       random.choice([True, False]),
    }


# ── Main: generate splits ──────────────────────────────────────────────────────

def generate_splits(seed: int | None = None):
    K = 6

    seed_tag = f'seed{seed}' if seed is not None else 'unseeded'

    if seed is not None:
        random.seed(seed)
        print(f'Random seed: {seed}')

    # ignore_status=False (the default) excludes questions flagged NOT_CRITICAL or LOW_QUALITY.
    print('Loading AIGen data...')
    (ai_l3_to_image, ai_l3_to_l12s,
     ai_l3_to_question, ai_l12_to_question,
     ai_image_to_path) = load_AIGen_data(ignore_status=False)
    print(f'  {len(ai_l3_to_image)} L3s, '
          f'{sum(len(v) for v in ai_l3_to_l12s.values())} L12s')

    print('Loading HumanGen data...')
    (hu_l3_to_image, hu_l3_to_l12s,
     hu_l3_to_question, hu_l12_to_question,
     hu_image_to_path) = load_HumanGen_data(ignore_status=False)
    print(f'  {len(hu_l3_to_image)} L3s, '
          f'{sum(len(v) for v in hu_l3_to_l12s.values())} L12s')

    image_to_path = {**ai_image_to_path, **hu_image_to_path}

    # Build l12_to_image (L12s share the image of their parent L3)
    ai_l12_to_image = {
        l12_id: ai_l3_to_image[l3_id]
        for l3_id, l12_ids in ai_l3_to_l12s.items()
        for l12_id in l12_ids
    }
    hu_l12_to_image = {
        l12_id: hu_l3_to_image[l3_id]
        for l3_id, l12_ids in hu_l3_to_l12s.items()
        for l12_id in l12_ids
    }

    # Generate splits
    ai_splits = list(split_ids_generator(K, N3=20, N12=60,
                                         l3_to_image=ai_l3_to_image,
                                         l3_to_l12s=ai_l3_to_l12s))
    hu_splits = list(split_ids_generator(K, N3=10, N12=30,
                                         l3_to_image=hu_l3_to_image,
                                         l3_to_l12s=hu_l3_to_l12s))

    webui_dir = os.path.join(SCRIPT_DIR, 'WebUI_resources')

    for i in range(K):
        split_id = f'{i // 2}-{i % 2}'
        ai_split = ai_splits[i]
        hu_split = hu_splits[i]

        entries = []
        for l3_id  in ai_split['L3']:  entries.append(make_question_entry(l3_id,  ai_l3_to_image[l3_id],   ai_l3_to_question[l3_id]))
        for l12_id in ai_split['L12']: entries.append(make_question_entry(l12_id, ai_l12_to_image[l12_id], ai_l12_to_question[l12_id]))
        for l3_id  in hu_split['L3']:  entries.append(make_question_entry(l3_id,  hu_l3_to_image[l3_id],   hu_l3_to_question[l3_id]))
        for l12_id in hu_split['L12']: entries.append(make_question_entry(l12_id, hu_l12_to_image[l12_id], hu_l12_to_question[l12_id]))

        random.shuffle(entries)

        out_dir = os.path.join(SCRIPT_DIR, 'HumanStudyWebUIs', f'HumanSubject-{seed_tag}-{split_id}')
        img_dir = os.path.join(out_dir, f'images-{seed_tag}-{split_id}')
        os.makedirs(img_dir, exist_ok=True)

        # Write questions JSON
        with open(os.path.join(out_dir, f'questions-{seed_tag}-{split_id}.json'), 'w') as f:
            json.dump(entries, f, indent=2)

        # Copy images (deduplicated — many questions share the same image)
        seen_images: set[str] = set()
        for entry in entries:
            image_id = os.path.splitext(entry['image_base'])[0]
            if image_id in seen_images:
                continue
            seen_images.add(image_id)
            shutil.copy2(image_to_path[image_id], os.path.join(img_dir, entry['image_base']))

        # Copy WebUI resources
        for fname in ['app.js', 'index.html', 'style.css']:
            shutil.copy2(os.path.join(webui_dir, fname), os.path.join(out_dir, fname))
        shutil.copytree(os.path.join(webui_dir, 'break_gifs'),
                        os.path.join(out_dir, 'break_gifs'),
                        dirs_exist_ok=True)

        print(f'HumanSubject-{seed_tag}-{split_id}: {len(entries)} questions '
              f'({len(ai_split["L3"])} AI-L3, {len(ai_split["L12"])} AI-L12, '
              f'{len(hu_split["L3"])} Hu-L3, {len(hu_split["L12"])} Hu-L12), '
              f'{len(seen_images)} unique images')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description=(
            'Generate K=6 paired human-study splits from the AIGen and HumanGen datasets.\n\n'
            'Each split is written to HumanStudyWebUIs/HumanSubject-<seed>-<pair>-<parity>/ and contains:\n'
            '  - A questions JSON file with L3 and L1/L2 questions for one subject\n'
            '  - A copy of the relevant images\n'
            '  - The WebUI files (index.html, app.js, style.css, break_gifs/)\n\n'
            'Splits are generated in pairs. Within each pair the two subjects receive disjoint\n'
            'sets of L3 questions, and each subject\'s L1/L2 questions are drawn from the L3s\n'
            'assigned to the *other* subject — so no subject ever sees both an L3 question and\n'
            'an L1/L2 question that directly refers to the same trial.\n\n'
            'Questions flagged NOT_CRITICAL or LOW_QUALITY (_status field) are excluded.\n\n'
            'AIGen splits:   20 L3s + 60 L1/L2s per subject\n'
            'HumanGen splits: 10 L3s + 30 L1/L2s per subject'
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        '--seed', type=int, default=None, metavar='INT',
        help='Random seed for reproducible splits (default: unseeded)',
    )
    args = parser.parse_args()
    generate_splits(seed=args.seed)
