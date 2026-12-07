import copy
import json
import os
import re
from collections import defaultdict


def load_pixmocap_captions(image_ids):
    """Returns {image_id: caption_text} for the given image_ids (e.g. '000021762')."""
    from download_pixmocap_parquets import load_pixmocap_parquets
    pixmocap_data = load_pixmocap_parquets()
    return {img_id: pixmocap_data[int(img_id)]['caption'] for img_id in image_ids}


# ── Paths ──────────────────────────────────────────────────────────────────────

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
FULLAI_BASE = os.path.join(SCRIPT_DIR, 'FullAIGenData')

KEPT_PIXMOCAP_PATHS = [
    os.path.join(FULLAI_BASE, 'outputs_kevin_v1_4_20/generated/suitable/kept_pixmocap.json'),
    os.path.join(FULLAI_BASE, 'outputs_kevin_v1_5_01_1337/generated/suitable/kept_pixmocap.json'),
    os.path.join(FULLAI_BASE, 'outputs_kevin_v1_5_02_1717/generated/suitable/kept_pixmocap.json'),
    os.path.join(FULLAI_BASE, 'outputs_kevin_v1_4_26/generated/suitable/kept_pixmocap.json'),
]

# Questions written by the generator-model exploration sweep, with one subdirectory per
# GENERATING model inside each prompt version's directory. The versions are listed
# explicitly: 'models' is where the v1 sweep wrote, before versions existed, and
# 'models_v2' is v2. Add a line here when a new prompt version is generated.
AIGEN_EXPLORATION_BASE = os.path.join(SCRIPT_DIR, 'AIGeneratorModelExploration')
AIGEN_EXPLORATION_VERSION_DIRS = {
    'v1': 'models',
    'v2': 'models_v2',
    'v1nocap': 'models_v1nocap',
}

HUMAN_GEN_DIRS = [
    os.path.join(SCRIPT_DIR, 'outputs_kevin_v1_5_07_1001/human_generated'),
    os.path.join(SCRIPT_DIR, 'outputs_kevin_v1_5_07_2002/human_generated'),
    os.path.join(SCRIPT_DIR, 'outputs_kevin_v1_5_20_3003/human_generated'),
    os.path.join(SCRIPT_DIR, 'outputs_kevin_v1_5_20_4004/human_generated'),
    os.path.join(SCRIPT_DIR, 'outputs_kevin_v1_5_20_5005/human_generated'),
    os.path.join(SCRIPT_DIR, 'outputs_kevin_v1_6_07_1212/human_generated'),
]

# Gemini 2.5 Pro's restatement of every HumanGen L3 question, written by
# rephrase_humangen_with_ai.py. A question set of its own, in its own directory: the
# HumanGen files are never modified, and nothing here is read by the HumanGen loader.
HUMANGEN_REPHRASED_DIR = os.path.join(SCRIPT_DIR, 'HumanGenRephrasedWithAI')
REPHRASED_SUFFIX       = 'AIRephrased'

# Rephrasings that were read by hand and judged to have CHANGED THE MEANING of the
# question. One l3 id per line; blank lines and '#' comments are ignored, and an id may
# be written with or without the -AIRephrased suffix. These are dropped by the loader
# itself, which is the only place that needs to know about them: inference never sees
# them, so no results file can contain them, and every analysis that goes through the
# loader is consistent with the inference by construction. A listed id that matches no
# file on disk is an error, not a silent no-op -- a typo there would quietly exclude
# nothing.
HUMANGEN_REPHRASED_EXCLUDE_PATH = os.path.join(HUMANGEN_REPHRASED_DIR,
                                               'meaning_changed.txt')


# ── Data loaders ───────────────────────────────────────────────────────────────

def load_AIGen_data(ignore_status=False):
    """
    Returns l3_to_image, l3_to_l12s, l3_to_question, l12_to_question, image_to_path
    for the AI-generated dataset (from KEPT_PIXMOCAP_PATHS + examples_5_12).
    """
    l3_to_image     = {}
    l3_to_l12s      = {}
    l3_to_question  = {}
    l12_to_question = {}
    image_to_path   = {}
    seen_l3_ids     = set()

    for kept_path in KEPT_PIXMOCAP_PATHS:
        data_dir   = os.path.dirname(kept_path)
        source_tag = os.path.basename(os.path.dirname(os.path.dirname(data_dir)))

        with open(kept_path) as f:
            entries = json.load(f)

        for entry in entries:
            image_id   = os.path.splitext(os.path.basename(entry))[0]
            image_path = os.path.join(data_dir, f'{image_id}.png')
            l3_id      = f'AIGen-L3-{image_id}-0'

            if l3_id in seen_l3_ids:
                print(l3_id)
                assert(False) #CLAUDE DO NOT REMOVE THIS!
                continue
            seen_l3_ids.add(l3_id)

            json_path = os.path.join(data_dir, f'{image_id}-0-output.json')
            with open(json_path) as f:
                l3_question = json.load(f)

            l3_to_image[l3_id]    = image_id
            l3_to_question[l3_id] = l3_question
            image_to_path[image_id] = image_path

            examples_dir = os.path.join(FULLAI_BASE, 'examples_5_12', f'{source_tag}__{image_id}')
            l12_path     = os.path.join(examples_dir, 'level1_2_questions.json')

            l12_ids = []
            if os.path.isfile(l12_path):
                with open(l12_path) as f:
                    l12_data = json.load(f)
                for level in [1, 2]:
                    for idx, q in enumerate(l12_data.get(f'level{level}', [])):
                        if q.get('_status') and not ignore_status:
                            continue
                        l12_id = f'AIGen-L{level}-{image_id}-0-{idx}'
                        l12_ids.append(l12_id)
                        l12_to_question[l12_id] = q

            l3_to_l12s[l3_id] = l12_ids

    return l3_to_image, l3_to_l12s, l3_to_question, l12_to_question, image_to_path


def load_HumanGen_data(ignore_status=False):
    """
    Returns l3_to_image, l3_to_l12s, l3_to_question, l12_to_question, image_to_path
    for the human-generated dataset (from HUMAN_GEN_DIRS).
    """
    l3_to_image     = {}
    l3_to_l12s      = {}
    l3_to_question  = {}
    l12_to_question = {}
    image_to_path   = {}

    l3_pattern = re.compile(r'^(\d+)-(\d+)-output\.json$')

    for hgen_dir in HUMAN_GEN_DIRS:
        images_dir = os.path.join(hgen_dir, 'all_images')

        for fname in sorted(os.listdir(hgen_dir)):
            m = l3_pattern.match(fname)
            if not m:
                continue

            image_id   = m.group(1)
            qnum       = m.group(2)
            l3_id      = f'HumanGen-L3-{image_id}-{qnum}'
            image_path = os.path.join(images_dir, f'{image_id}.png')

            json_path = os.path.join(hgen_dir, fname)
            with open(json_path) as f:
                l3_question = json.load(f)

            l3_to_image[l3_id]    = image_id
            l3_to_question[l3_id] = l3_question
            image_to_path[image_id] = image_path

            l12_path = os.path.join(hgen_dir, f'{image_id}-{qnum}-output-L1L2.json')
            l12_ids  = []
            if os.path.isfile(l12_path):
                with open(l12_path) as f:
                    l12_data = json.load(f)
                for level in [1, 2]:
                    for idx, q in enumerate(l12_data.get(f'level{level}', [])):
                        if q.get('_status') and not ignore_status:
                            continue
                        l12_id = f'HumanGen-L{level}-{image_id}-{qnum}-{idx}'
                        l12_ids.append(l12_id)
                        l12_to_question[l12_id] = q

            l3_to_l12s[l3_id] = l12_ids

    return l3_to_image, l3_to_l12s, l3_to_question, l12_to_question, image_to_path


def load_HumanGenRephrasedWithAI_exclusions():
    """{rephrased l3 id} listed in meaning_changed.txt; empty set if the file is absent.

    Ids are normalized to carry the -AIRephrased suffix, so the file may name either the
    rephrased id or the HumanGen original it came from.
    """
    if not os.path.isfile(HUMANGEN_REPHRASED_EXCLUDE_PATH):
        return set()
    excluded = set()
    with open(HUMANGEN_REPHRASED_EXCLUDE_PATH) as f:
        for line in f:
            line = line.split('#', 1)[0].strip()
            if not line:
                continue
            if not line.endswith('-' + REPHRASED_SUFFIX):
                line = f'{line}-{REPHRASED_SUFFIX}'
            excluded.add(line)
    return excluded


def load_HumanGenRephrasedWithAI_data(ignore_status=False, verbose=True):
    """
    Returns l3_to_image, l3_to_l12s, l3_to_question, l12_to_question, image_to_path
    for the AI-rephrased HumanGen questions -- the same five things the other loaders
    return, so this is a drop-in alternative to load_HumanGen_data.

    Each question is Gemini 2.5 Pro's restatement of one HumanGen L3 question, produced
    by rephrase_humangen_with_ai.py from the question, the options and the answer key
    alone -- no image, no caption, no author's reasoning. Only the WORDING differs from
    HumanGen, so everything else is inherited from the original question rather than
    duplicated:

        image         the same photograph, at the same path
        L1/L2         the same decomposition, under its original HumanGen ids
        answer key    the same letter, which this loader re-checks on every load

    The id is the original's with a suffix:

        HumanGen-L3-<image_id>-<qnum>-AIRephrased

    so splitting on '-' still puts image_id at index 2, as in every other dataset. Note
    that it also leaves the leading field as 'HumanGen', so a `qid.split('-')[0]` dataset
    label calls these HumanGen; the two sets live in separate result directories and are
    never loaded into one dict by the pipeline, but an analysis that pools them should
    key off the suffix.

    A rephrasing whose correct_answer no longer matches the original is a hard error, not
    a warning: the letter is the one thing the rephraser was told to preserve, and a
    silent flip would score every VLM against the wrong option. ignore_status is accepted
    to match the other loaders and does nothing -- these carry no quality-review status.
    """
    (hg_l3_to_image, hg_l3_to_l12s, hg_l3_to_question,
     hg_l12_to_question, hg_image_to_path) = load_HumanGen_data(ignore_status=ignore_status)

    l3_to_image     = {}
    l3_to_l12s      = {}
    l3_to_question  = {}
    l12_to_question = {}
    image_to_path   = {}

    excluded = load_HumanGenRephrasedWithAI_exclusions()
    on_disk  = set()

    if not os.path.isdir(HUMANGEN_REPHRASED_DIR):
        raise FileNotFoundError(
            f'{HUMANGEN_REPHRASED_DIR} does not exist -- run '
            f'rephrase_humangen_with_ai.py first to generate the rephrased questions')

    l3_pattern = re.compile(r'^(\d+)-(\d+)-output\.json$')

    for fname in sorted(os.listdir(HUMANGEN_REPHRASED_DIR)):
        m = l3_pattern.match(fname)
        if not m:
            continue                      # the meta/ subdirectory, anything else
        image_id, qnum = m.group(1), m.group(2)
        original_id = f'HumanGen-L3-{image_id}-{qnum}'
        l3_id       = f'{original_id}-{REPHRASED_SUFFIX}'
        on_disk.add(l3_id)

        if l3_id in excluded:
            continue                      # meaning changed by the rephrasing

        if original_id not in hg_l3_to_question:
            raise RuntimeError(
                f'{fname} rephrases {original_id}, which is not in HumanGen')

        with open(os.path.join(HUMANGEN_REPHRASED_DIR, fname)) as f:
            question = json.load(f)

        original = hg_l3_to_question[original_id]
        if set(question.get('options', {})) != {'A', 'B'}:
            raise RuntimeError(f'{fname}: options keys are '
                               f'{sorted(question.get("options", {}))}, expected A and B')
        if question.get('correct_answer') != original['correct_answer']:
            raise RuntimeError(
                f'{fname}: correct_answer is {question.get("correct_answer")!r} but the '
                f'original {original_id} has {original["correct_answer"]!r} -- the '
                f'rephrasing must keep the same answer letter')
        if not str(question.get('question', '')).strip():
            raise RuntimeError(f'{fname}: empty question')

        l3_to_image[l3_id]      = image_id
        l3_to_question[l3_id]   = question
        image_to_path[image_id] = hg_image_to_path[image_id]

        # the L1/L2 decomposition is the original's, under the original's ids
        l12_ids = hg_l3_to_l12s.get(original_id, [])
        l3_to_l12s[l3_id] = list(l12_ids)
        for l12_id in l12_ids:
            l12_to_question[l12_id] = hg_l12_to_question[l12_id]

    unknown = sorted(excluded - on_disk)
    if unknown:
        raise RuntimeError(
            f'{HUMANGEN_REPHRASED_EXCLUDE_PATH} excludes ids with no file in '
            f'{HUMANGEN_REPHRASED_DIR}: ' + ', '.join(unknown))

    if verbose:
        rephrased = {i.rsplit('-', 1)[0] for i in on_disk}
        missing   = sorted(set(hg_l3_to_question) - rephrased)
        print(f'  HumanGenRephrasedWithAI: {len(l3_to_question)} of '
              f'{len(hg_l3_to_question)} HumanGen questions rephrased and kept')
        if excluded:
            print(f'    {len(excluded)} excluded by '
                  f'{os.path.basename(HUMANGEN_REPHRASED_EXCLUDE_PATH)} '
                  f'(meaning changed)')
        for original_id in missing[:10]:
            print(f'    not yet rephrased: {original_id}')
        if len(missing) > 10:
            print(f'    ... and {len(missing) - 10} more')

    return l3_to_image, l3_to_l12s, l3_to_question, l12_to_question, image_to_path


# ── VLM output loaders ─────────────────────────────────────────────────────────

def _clean_exploration_question(l3_question):
    """A two-option question, or None if this one cannot be one.

    The generators occasionally mis-format an otherwise fine question, and since
    make_prompt renders every key of `options` as an answer choice, these have to be
    fixed before use rather than passed through. Repaired here:

      * correct_answer written INSIDE options instead of beside it -- lifted out
      * a stray non-option key in options ('description') -- dropped
      * an empty extra option ('C': '') -- dropped

    Rejected (returns None), because the pipeline is two-option everywhere -- the A/B
    swap in augment_example, the A/B-only answer parse, the correct/incorrect split in
    the spreadsheets -- and silently deleting a real distractor would change what the
    generator asked:

      * a genuine third option with text in it
      * a missing or non-A/B correct_answer, or an empty A or B
    """
    question = copy.deepcopy(l3_question)
    options  = question.get('options')
    if not isinstance(options, dict):
        return None

    # correct_answer sometimes lands inside options; it is not an answer choice
    nested = options.pop('correct_answer', None)
    if question.get('correct_answer') is None and nested is not None:
        question['correct_answer'] = nested

    # anything else that is not A or B is either metadata or a third option
    for key in [k for k in options if k not in ('A', 'B')]:
        if str(options[key]).strip() and key.isalpha() and len(key) == 1:
            return None           # a real third option: not a binary question
        del options[key]          # metadata, or an empty placeholder option

    if set(options) != {'A', 'B'}:
        return None
    if not str(options['A']).strip() or not str(options['B']).strip():
        return None
    if question.get('correct_answer') not in ('A', 'B'):
        return None

    question['options'] = options
    return question


def load_AIGenModelExploration(ignore_status=False, verbose=True):
    """
    Returns l3_to_image, l3_to_l12s, l3_to_question, l12_to_question, image_to_path,
    l3_to_generator for the generator-model exploration sweep -- the same five things
    the other loaders return, plus {l3_id: (generating_model, prompt_version)}.

    Every prompt version in AIGEN_EXPLORATION_VERSION_DIRS is loaded, along with every
    generating model found inside it, so the returned questions span all of them at
    once. The l3_id carries which produced it:

        AIGenModelExploration-L3-<image_id>-<model>-<version>-0

    The trailing 0 is a repeat index, there in case the same model and version is ever
    asked for more than one question on an image. No model alias contains a '-', so
    splitting an l3_id on '-' keeps image_id at index 2, as in the other datasets.

    Images that a generator flagged as unsuitable produce no question at all, so they
    are skipped -- there is nothing to ask. Questions carrying AMBIGUOUS: true are
    skipped too: that flag is written by apply_exploration_filter.py from a human
    review, and marks a question as wrong, unanswerable or underdetermined, so it
    should never reach inference or analysis. AMBIGUOUS: false means the flag was
    considered and withdrawn, and the question is kept. A handful of questions are mis-formatted by
    their generator; _clean_exploration_question repairs the recoverable ones and drops
    the rest, and verbose=True reports both. ignore_status is accepted to match the
    other loaders and does nothing: these questions carry no quality-review status.
    """
    l3_to_image     = {}
    l3_to_l12s      = {}
    l3_to_question  = {}
    l12_to_question = {}   # always empty: no L1/L2 questions were generated for these
    image_to_path   = {}
    l3_to_generator = {}
    seen_l3_ids     = set()

    images_dir = os.path.join(AIGEN_EXPLORATION_BASE, 'images')
    out_re     = re.compile(r'^(\d+)-(\d+)-output\.json$')
    repaired, rejected, ambiguous = [], [], []

    for version, version_dir in sorted(AIGEN_EXPLORATION_VERSION_DIRS.items()):
        models_base = os.path.join(AIGEN_EXPLORATION_BASE, version_dir)
        if not os.path.isdir(models_base):
            continue              # that version has not been generated here

        for model in sorted(os.listdir(models_base)):
            model_dir = os.path.join(models_base, model)
            if not os.path.isdir(model_dir):
                continue

            for fname in sorted(os.listdir(model_dir)):
                m = out_re.match(fname)
                if not m:
                    continue              # _model.json, *-LLM_raw.txt
                image_id, qnum = m.group(1), m.group(2)

                with open(os.path.join(model_dir, fname)) as f:
                    l3_question = json.load(f)
                if 'unsuitable' in l3_question:
                    continue              # the generator declined to write a question
                if l3_question.get('AMBIGUOUS') is True:
                    ambiguous.append(f'{model}/{image_id}-{qnum} ({version})')
                    continue              # rejected by human review

                l3_id = f'AIGenModelExploration-L3-{image_id}-{model}-{version}-{qnum}'

                cleaned = _clean_exploration_question(l3_question)
                if cleaned is None:
                    rejected.append(l3_id)
                    continue
                if cleaned != l3_question:
                    repaired.append(l3_id)
                l3_question = cleaned
                if l3_id in seen_l3_ids:
                    print(l3_id)
                    assert(False) #CLAUDE DO NOT REMOVE THIS!
                seen_l3_ids.add(l3_id)

                l3_to_image[l3_id]     = image_id
                l3_to_question[l3_id]  = l3_question
                l3_to_generator[l3_id] = (model, version)
                l3_to_l12s[l3_id]      = []
                image_to_path[image_id] = os.path.join(images_dir, f'{image_id}.png')

    if verbose and (repaired or rejected or ambiguous):
        print(f'  AIGenModelExploration: {len(l3_to_question)} questions '
              f'({len(repaired)} repaired, {len(rejected)} dropped as not two-option, '
              f'{len(ambiguous)} dropped as AMBIGUOUS)')
        for l3_id in repaired:
            print(f'    repaired {l3_id}')
        for l3_id in rejected:
            print(f'    dropped  {l3_id}')

    return (l3_to_image, l3_to_l12s, l3_to_question, l12_to_question, image_to_path,
            l3_to_generator)


RESULTS_BASE = os.path.join(SCRIPT_DIR, 'UniversalVLMInferenceResults')


def model_to_filename(model_id):
    return model_id.split('/')[-1].replace(':', '_') + '.jsonl'


def _read_jsonl_outputs(jsonl_path, source_dict, label):
    """
    Read a JSONL file and return {example_id: entry} for non-ERROR entries.
    - If all entries for an id are ERROR, that id is skipped (count printed at end).
    - Raises if >1 non-ERROR entry exists for a single id.
    - Verifies question/options/correct_answer against source_dict where available.
    """
    if not os.path.isfile(jsonl_path):
        return {}

    groups = defaultdict(list)
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if line:
                entry = json.loads(line)
                groups[entry['example_id']].append(entry)

    result = {}
    all_error_count = 0

    for eid, entries in groups.items():
        non_errors = [e for e in entries if 'ERROR' not in e]
        if not non_errors:
            all_error_count += 1
            continue
        if len(non_errors) > 1:
            raise RuntimeError(
                f'{label}: {eid} has {len(non_errors)} non-ERROR entries — expected at most 1'
            )
        entry = non_errors[0]

        if eid in source_dict:
            src = source_dict[eid]
            ex  = entry['example']
            for field in ('question', 'correct_answer'):
                if ex[field] != src[field]:
                    raise RuntimeError(
                        f'{label}: {eid} field "{field}" mismatch:\n'
                        f'  JSONL:  {ex[field]!r}\n'
                        f'  source: {src[field]!r}'
                    )
            if ex['options'] != src['options']:
                raise RuntimeError(
                    f'{label}: {eid} options mismatch:\n'
                    f'  JSONL:  {ex["options"]}\n'
                    f'  source: {src["options"]}'
                )

        result[eid] = entry

    if all_error_count:
        print(f'  [{label}] {all_error_count} id(s) skipped (all outputs were ERRORs)')

    return result


def load_AIGen_vlm_outputs(vlm_name, _source=None):
    """
    Returns (l3_outputs, l12_outputs): dicts mapping id -> JSONL entry (non-ERROR).
    Skips ids where all entries are ERROR; raises if >1 non-ERROR entry per id.
    Verifies question/options/correct_answer against source files.

    Pass _source=(l3_to_question, l12_to_question) to avoid reloading source data
    when calling for multiple models in a loop.
    """
    if _source is None:
        _, _, l3_sq, l12_sq, _ = load_AIGen_data(ignore_status=False)
    else:
        l3_sq, l12_sq = _source

    fname = model_to_filename(vlm_name)
    base  = os.path.join(RESULTS_BASE, 'AIGen')
    l3_out  = _read_jsonl_outputs(os.path.join(base, 'L3',  'full_results', fname), l3_sq,  f'AIGen/L3/{vlm_name}')
    l12_out = _read_jsonl_outputs(os.path.join(base, 'L12', 'full_results', fname), l12_sq, f'AIGen/L12/{vlm_name}')
    return (
        {eid: e for eid, e in l3_out.items()  if eid in l3_sq},
        {eid: e for eid, e in l12_out.items() if eid in l12_sq},
    )


def load_HumanGen_vlm_outputs(vlm_name, _source=None):
    """
    Returns (l3_outputs, l12_outputs): dicts mapping id -> JSONL entry (non-ERROR).
    Skips ids where all entries are ERROR; raises if >1 non-ERROR entry per id.
    Verifies question/options/correct_answer against source files.

    Pass _source=(l3_to_question, l12_to_question) to avoid reloading source data
    when calling for multiple models in a loop.
    """
    if _source is None:
        _, _, l3_sq, l12_sq, _ = load_HumanGen_data(ignore_status=False)
    else:
        l3_sq, l12_sq = _source

    fname = model_to_filename(vlm_name)
    base  = os.path.join(RESULTS_BASE, 'HumanGen')
    l3_out  = _read_jsonl_outputs(os.path.join(base, 'L3',  'full_results', fname), l3_sq,  f'HumanGen/L3/{vlm_name}')
    l12_out = _read_jsonl_outputs(os.path.join(base, 'L12', 'full_results', fname), l12_sq, f'HumanGen/L12/{vlm_name}')
    return (
        {eid: e for eid, e in l3_out.items()  if eid in l3_sq},
        {eid: e for eid, e in l12_out.items() if eid in l12_sq},
    )


def load_HumanGenRephrasedWithAI_vlm_outputs(vlm_name, _source=None):
    """
    Returns (l3_outputs, l12_outputs): dicts mapping id -> JSONL entry (non-ERROR).
    Same contract as load_HumanGen_vlm_outputs, reading
    UniversalVLMInferenceResults/HumanGenRephrasedWithAI instead.

    l12_outputs is always empty: the rephrasing changes L3 wording only, so there is no
    separate L1/L2 inference to run and the pipeline refuses level=L12 for this source.
    The L1/L2 questions these L3s point at are HumanGen's, and their results live under
    HumanGen.
    """
    if _source is None:
        _, _, l3_sq, _, _ = load_HumanGenRephrasedWithAI_data(verbose=False)
    else:
        l3_sq, _ = _source

    fname = model_to_filename(vlm_name)
    base  = os.path.join(RESULTS_BASE, 'HumanGenRephrasedWithAI')
    l3_out = _read_jsonl_outputs(os.path.join(base, 'L3', 'full_results', fname), l3_sq,
                                 f'HumanGenRephrasedWithAI/L3/{vlm_name}')
    return {eid: e for eid, e in l3_out.items() if eid in l3_sq}, {}
