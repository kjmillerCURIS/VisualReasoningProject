#!/usr/bin/env python3
"""
Merge the per-person annotation files in AnnotationWebUIFull/individual_annotations/
into a single AnnotationWebUIFull/annotations.json usable by the annotation web UI.

For each L3 id (identified across all files):
  * exactly one file has a non-empty annotation for it  -> use it.
  * multiple files have it and they are all identical    -> use it.
  * multiple files have it and they differ               -> show each version (with the
                                                            source filename) and let you
                                                            pick one by typing its number.

Run:
    conda run -n ai2thor3 python3 merge_annotations.py            # writes annotations.json
    conda run -n ai2thor3 python3 merge_annotations.py --dry-run  # preview only, no prompts/write
"""

import os, sys, json, glob, argparse

SCRIPT_DIR      = os.path.dirname(os.path.abspath(__file__))
DEFAULT_IN_DIR  = os.path.join(SCRIPT_DIR, 'AnnotationWebUIFull', 'individual_annotations')
DEFAULT_OUT     = os.path.join(SCRIPT_DIR, 'AnnotationWebUIFull', 'annotations.json')


def load_nonempty(fpath):
    """Return {l3_id: annotation_obj} for entries with a non-empty 'steps' list."""
    with open(fpath) as f:
        d = json.load(f)
    items = d.get('items', {}) if isinstance(d, dict) else {}
    return {k: v for k, v in items.items() if v.get('steps')}


def canon(obj):
    """Canonical string for equality comparison (dict-key order normalized, list order kept)."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False)


def collect(in_dir):
    """Return {l3_id: [(filename, annotation_obj), ...]} across all json files in in_dir."""
    by_id = {}
    files = sorted(glob.glob(os.path.join(in_dir, '*.json')))
    for fpath in files:
        fname = os.path.basename(fpath)
        for l3_id, ann in load_nonempty(fpath).items():
            by_id.setdefault(l3_id, []).append((fname, ann))
    return by_id, files


def distinct_versions(sources):
    """Group sources into [(annotation_obj, [filenames]), ...] by canonical equality."""
    versions = []
    for fname, ann in sources:
        c = canon(ann)
        for v in versions:
            if v['canon'] == c:
                v['files'].append(fname)
                break
        else:
            versions.append({'canon': c, 'ann': ann, 'files': [fname]})
    return versions


def format_steps(ann):
    lines = []
    for i, s in enumerate(ann.get('steps', []), 1):
        pt = s.get('path_type', '')
        ex = s.get('explicit_in_question', '')
        lines.append(f'    {i}. [{pt} / {ex}] {s.get("description", "")}')
        if s.get('comment'):
            lines.append(f'       comment: {s["comment"]}')
    return '\n'.join(lines) if lines else '    (no steps)'


def resolve(l3_id, sources):
    """Pick the annotation for one L3 id. Prompts the user only on a real conflict."""
    versions = distinct_versions(sources)
    if len(versions) == 1:
        return versions[0]['ann']

    print('\n' + '=' * 72)
    print(f'CONFLICT for {l3_id}: {len(versions)} differing versions')
    print('=' * 72)
    for idx, v in enumerate(versions, 1):
        print(f'\n  [{idx}] from: {", ".join(v["files"])}   ({len(v["ann"].get("steps", []))} steps)')
        print(format_steps(v['ann']))
    while True:
        choice = input(f'\n  Pick version for {l3_id} [1-{len(versions)}]: ').strip()
        if choice.isdigit() and 1 <= int(choice) <= len(versions):
            return versions[int(choice) - 1]['ann']
        print('    invalid, try again.')


def summarize(by_id, files):
    single = auto = conflict = 0
    conflict_ids = []
    for l3_id, sources in by_id.items():
        n_versions = len(distinct_versions(sources))
        if len(sources) == 1:
            single += 1
        elif n_versions == 1:
            auto += 1
        else:
            conflict += 1
            conflict_ids.append(l3_id)
    print(f'{len(files)} files: {", ".join(os.path.basename(f) for f in files)}')
    print(f'{len(by_id)} distinct L3 ids with a non-empty annotation')
    print(f'  {single} single-source | {auto} multi-source identical | {conflict} conflicts')
    if conflict_ids:
        print('  conflict ids:')
        for cid in sorted(conflict_ids):
            print(f'    {cid}')
    return conflict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in-dir', default=DEFAULT_IN_DIR)
    ap.add_argument('--out',    default=DEFAULT_OUT)
    ap.add_argument('--dry-run', action='store_true',
                    help='Report the merge plan (incl. conflicts) without prompting or writing.')
    args = ap.parse_args()

    if not args.dry_run and os.path.exists(args.out):
        print(f'\n!!! OUTPUT FILE ALREADY EXISTS: {args.out}\n'
              f'    Refusing to overwrite. Move/rename/delete it first (or pass a different --out).\n',
              file=sys.stderr)
        sys.exit(1)

    by_id, files = collect(args.in_dir)
    if not files:
        print(f'No json files found in {args.in_dir}', file=sys.stderr)
        sys.exit(1)

    n_conflict = summarize(by_id, files)
    if args.dry_run:
        print('\n(dry run — nothing written)')
        return

    if n_conflict:
        print(f'\nResolving {n_conflict} conflict(s) interactively...\n')
    merged = {l3_id: resolve(l3_id, by_id[l3_id]) for l3_id in sorted(by_id)}

    with open(args.out, 'w') as f:
        json.dump({'items': merged}, f, indent=2, ensure_ascii=False)
    print(f'\nWrote {len(merged)} merged annotations -> {args.out}')


if __name__ == '__main__':
    main()
