#!/usr/bin/env python3
"""
apply_exploration_filter.py

Applies the verdicts in AIGeneratorModelExploration/filter.json to the question files
themselves -- the *-0-output.json files under models/, models_v1nocap/ and models_v2/.

filter.json is the source of truth. Every run brings the question files into agreement
with it, so a verdict can be changed or withdrawn and re-applied, and running twice
changes nothing the second time.

WHAT IT WRITES INTO A QUESTION FILE
    reassigned answer   correct_answer is set to the new letter, and
                        ORIG_GENERATED_ANSWER records what the generator originally
                        said. That field is written ONCE and never overwritten, so it
                        always holds the true original no matter how many times the
                        answer is reassigned afterwards.

    withdrawn answer    a question that no longer has a new_answer but does have an
                        ORIG_GENERATED_ANSWER has its correct_answer restored from it.
                        This is what makes an un-flip actually undo.

    ambiguous           AMBIGUOUS: true.

    not ambiguous       AMBIGUOUS: false, but only if the field is already there from an
                        earlier run. Questions that have never been flagged stay clean
                        rather than collecting a false everywhere.

Nothing else in the file is touched, key order is preserved, and a file whose content
would not change is left alone (its mtime included).

The VLM inference outputs are deliberately NOT touched -- rerun inference after applying.

Run:
    /opt/miniconda3/envs/ai2thor3/bin/python3 apply_exploration_filter.py --dry-run
    /opt/miniconda3/envs/ai2thor3/bin/python3 apply_exploration_filter.py
"""

import os, re, sys, json, argparse

from data_utils import AIGEN_EXPLORATION_VERSION_DIRS
from generate_aigen_model_exploration import OUTPUT_DIR, QNUM

OUT_PATTERN = re.compile(r'^(\d+)-(\d+)-output\.json$')
ORIG_KEY    = 'ORIG_GENERATED_ANSWER'
AMB_KEY     = 'AMBIGUOUS'


def question_files(base_dir):
    """(l3_id, path, question dict) for every suitable question on disk."""
    for version, vdir in sorted(AIGEN_EXPLORATION_VERSION_DIRS.items()):
        vpath = os.path.join(base_dir, vdir)
        if not os.path.isdir(vpath):
            continue
        for model in sorted(os.listdir(vpath)):
            mdir = os.path.join(vpath, model)
            if not os.path.isdir(mdir):
                continue
            for fname in sorted(os.listdir(mdir)):
                m = OUT_PATTERN.match(fname)
                if not m or int(m.group(2)) != QNUM:
                    continue
                path = os.path.join(mdir, fname)
                with open(path) as f:
                    q = json.load(f)
                if 'unsuitable' in q:
                    continue        # no answer and no question to be ambiguous about
                l3_id = (f'AIGenModelExploration-L3-{m.group(1)}-{model}-{version}'
                         f'-{QNUM}')
                yield l3_id, path, q


def apply_mark(q, mark):
    """Return (new question dict, list of change descriptions)."""
    q = dict(q)
    changes = []

    new_answer = mark.get('new_answer')
    if new_answer:
        if q.get('correct_answer') != new_answer or ORIG_KEY not in q:
            if ORIG_KEY not in q:
                q[ORIG_KEY] = q.get('correct_answer')
                changes.append(f'recorded {ORIG_KEY}={q[ORIG_KEY]!r}')
            if q.get('correct_answer') != new_answer:
                changes.append(f'answer {q.get("correct_answer")!r} -> {new_answer!r}')
                q['correct_answer'] = new_answer
    elif ORIG_KEY in q and q.get('correct_answer') != q[ORIG_KEY]:
        # the reassignment was withdrawn: put the generator's answer back
        changes.append(f'answer restored {q.get("correct_answer")!r} -> {q[ORIG_KEY]!r}')
        q['correct_answer'] = q[ORIG_KEY]

    want_ambiguous = bool(mark.get('ambiguous'))
    if want_ambiguous:
        if q.get(AMB_KEY) is not True:
            changes.append(f'{AMB_KEY} -> true')
            q[AMB_KEY] = True
    elif AMB_KEY in q and q[AMB_KEY] is not False:
        changes.append(f'{AMB_KEY} -> false')
        q[AMB_KEY] = False

    return q, changes


def main():
    parser = argparse.ArgumentParser(
        description='Apply filter.json verdicts to the exploration question files.')
    parser.add_argument('--base_dir', default=OUTPUT_DIR)
    parser.add_argument('--filter', default=None,
                        help='path to filter.json (default: <base_dir>/filter.json)')
    parser.add_argument('--dry-run', action='store_true',
                        help='report what would change without writing anything')
    parser.add_argument('--verbose', action='store_true',
                        help='list every change, not just the summary')
    args = parser.parse_args()

    filter_path = args.filter or os.path.join(args.base_dir, 'filter.json')
    if not os.path.exists(filter_path):
        sys.exit(f'no filter file at {filter_path} -- review some questions first')
    with open(filter_path) as f:
        marks = json.load(f)
    print(f'{len(marks)} marks in {filter_path}')

    seen, changed, n_amb, n_new, n_restored, n_unamb = set(), 0, 0, 0, 0, 0
    for l3_id, path, q in question_files(args.base_dir):
        mark = marks.get(l3_id, {})
        if l3_id in marks:
            seen.add(l3_id)
        new_q, changes = apply_mark(q, mark)
        if not changes:
            continue
        changed += 1
        for c in changes:
            if c.startswith('answer restored'): n_restored += 1
            elif c.startswith('answer '):       n_new += 1
            elif c.endswith('-> true'):         n_amb += 1
            elif c.endswith('-> false'):        n_unamb += 1
        if args.verbose or args.dry_run:
            print(f'  {l3_id}')
            for c in changes:
                print(f'      {c}')
        if not args.dry_run:
            with open(path, 'w') as f:
                json.dump(new_q, f, indent=2)

    missing = sorted(set(marks) - seen)
    verb = 'would change' if args.dry_run else 'changed'
    print(f'\n{verb} {changed} question files')
    print(f'  {n_new} answers reassigned, {n_restored} answers restored')
    print(f'  {n_amb} marked ambiguous, {n_unamb} un-marked')
    if missing:
        print(f'\n{len(missing)} ids in filter.json match no question file on disk:')
        for l3_id in missing[:10]:
            print(f'    {l3_id}')
        if len(missing) > 10:
            print(f'    ... and {len(missing) - 10} more')
    if args.dry_run:
        print('\n(dry run -- nothing written)')
    else:
        print('\nInference outputs were not touched; rerun inference when you are done.')


if __name__ == '__main__':
    main()
