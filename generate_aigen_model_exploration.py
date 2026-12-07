#!/usr/bin/env python3
"""
generate_aigen_model_exploration.py

Small experiment: take the images that HumanGen annotators wrote questions for, and ask
several different VLMs to generate a question for each one, using the exact AIGen
generator prompt. The point is to see how the choice of generator model changes the
questions (and the suitable/unsuitable verdicts) on a fixed set of images.

NOTHING ABOUT GENERATION CHANGES EXCEPT WHICH MODEL IS CALLED.
    The prompt is generate_examples.py's build_prompt(), imported and called as-is: same
    in-context examples, same ICL shuffling and A/B flipping, same PixMo-Cap captions,
    same temperature and max_output_tokens, same extract_json() parsing, same three
    attempts. Images are sent at full resolution -- Gemini receives the very PIL objects
    build_prompt() put in the message list, and the other backends get the pipeline's own
    encode_image() of the original file.

ONE PROMPT PER IMAGE, SHARED BY EVERY MODEL
    build_prompt() shuffles the ICL examples and randomly flips their A/B options, so two
    calls never produce the same prompt. We therefore build the 40 prompts ONCE, under
    --random_seed, and hand the identical prompt to all eight models. Every model sees
    the same ICL order, the same flips and the same caption, which is what makes the
    outputs comparable. Rerunning with the same seed rebuilds the same prompts.

MULTI-IMAGE REQUESTS
    This prompt is interleaved text/image with 22 image messages in it (21 ICL examples
    over 20 distinct images, plus the query image), whereas the query_* helpers in
    universal_vlm_inference_pipeline.py each take a single image. So the dispatch here is
    its own: to_content_blocks() converts build_prompt()'s list of str/PIL.Image into the
    backend's block format, using the same block shapes as that pipeline. Model setup is
    reused from it via setup_model(), including its DeepInfra and Anthropic redirects --
    which is why all eight of these models go to a direct API:

        gemini      gemini-2.5-pro, gemini-3.1-pro-preview, gemini-3.7-flash,
                    gemini-robotics-er-2-preview        (google.generativeai)
        openai      gpt-6-astra                         (OpenAI SDK)
        deepinfra   qwen.qwen3-vl-235b-a22b             (OpenAI SDK, DeepInfra base_url)
        claude_api  claude-opus-4-8, claude-sonnet-4-5  (Anthropic SDK)

    There is no Bedrock path here. A model that resolves to a Bedrock backend is rejected
    up front rather than half-supported.

OUTPUT
    AIGeneratorModelExploration/
        images/<image_id>.png                 the query images, as fed to the models
        captions/<image_id>.txt               the PixMo-Cap caption, also part of the prompt
        models/<alias>/_model.json            which model id/backend the alias ran on
        models/<alias>/<image_id>-0-output.json
                                              the generator's JSON, verbatim: either
                                              {question, options, reasoning, correct_answer}
                                              or {unsuitable: "..."}
        models/<alias>/<image_id>-0-LLM_raw.txt   only with --save_raw

    Already-written outputs are skipped, so the script is resumable; --overwrite forces a
    regeneration. A model that never returns parseable JSON leaves no file behind, and a
    later run retries it.

Run:
    /opt/miniconda3/envs/ai2thor3/bin/python3 generate_aigen_model_exploration.py
    /opt/miniconda3/envs/ai2thor3/bin/python3 generate_aigen_model_exploration.py --models astra qwen
    /opt/miniconda3/envs/ai2thor3/bin/python3 generate_aigen_model_exploration.py --mock   # no API calls
"""

import os, sys, io, json, time, base64, random, shutil, argparse
from concurrent.futures import ThreadPoolExecutor

from PIL import Image as PILImage
from tqdm import tqdm

from extract_json import extract_json
from data_utils import load_HumanGen_data
from download_pixmocap_parquets import load_pixmocap_parquets
from download_pixmocap_images import get_image_path

# the generator itself: prompt, ICL examples, image cache, nice-format conventions
from generate_examples import (TEMPERATURE, MAX_OUTPUT_TOKENS, MAX_NUM_ATTEMPTS,
                               PROMPT_VERSIONS, get_prompt_version,
                               build_prompt, build_image_cache,
                               save_ICL_examples_in_nice_format)

import universal_vlm_inference_pipeline as uvip


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, 'AIGeneratorModelExploration')

# The eight generators, in the order the experiment asks for them. The short alias is the
# output directory name; the model id is looked up in uvip.MODELS so the backend always
# matches the main inference sweep rather than being restated here.
MODEL_ALIASES = [
    ('astra',        'gpt-6-astra'),
    ('g2.5pro',      'gemini-2.5-pro'),
    ('g3.1pro',      'gemini-3.1-pro-preview'),
    ('opus4.8',      'claude-opus-4-8'),
    ('g3.7flash',    'gemini-3.7-flash'),
    ('groboticser2', 'gemini-robotics-er-2-preview'),
    ('qwen',         'qwen.qwen3-vl-235b-a22b'),
    ('sonnet4.5',    'us.anthropic.claude-sonnet-4-5-20250929-v1:0'),
]

# Where each prompt version's outputs live. v1 keeps the bare 'models' directory it was
# generated into, so the completed v1 sweep is found and skipped rather than redone; v2
# gets its own tree beside it, so the two can never overwrite each other.
VERSION_DIRS = {'v1': 'models', 'v2': 'models_v2', 'v1nocap': 'models_v1nocap'}

# Backends with a multi-image payload here. The rest are Bedrock, which none of the eight
# models above resolves to.
SUPPORTED_BACKENDS = {'gemini', 'openai', 'deepinfra', 'claude_api'}

# Model ids that answered 400 on `temperature` and were retried without it, so the run
# record can say what was actually sent instead of what was asked for. claude-opus-4-8
# is one of these: it rejects temperature outright and runs at the API default.
TEMP_REJECTED = set()

QNUM     = 0        # one question per image, but keep the qnum slot the rest of the codebase uses
SAVE_RAW = False    # set by --save_raw

# The Anthropic API caps a MANY-IMAGE request at this many pixels per dimension; an
# ordinary one-image request is allowed up to 8000, which is why the single-image
# inference pipeline never hits this and a 22-image generation prompt always does. Ten of
# the HumanGen images are larger, and every claude_api request carrying one of them is
# refused outright with
#   400 invalid_request_error: At least one of the image dimensions exceed max allowed
#   size for many-image requests: 3000 pixels
# so for that backend only, an oversized image is resized isotropically to fit. The
# resize preserves aspect ratio and crops nothing. Every other backend, and every image
# already within the cap, is sent at full resolution exactly as before. All 20 ICL images
# are under the cap, so the in-context examples are never touched.
CLAUDE_MAX_SIDE = 3000


def model_tuple(model_id):
    """The (model_id, backend, region) row for this id, from the main sweep's table."""
    for row in uvip.MODELS:
        if row[0] == model_id:
            return row
    raise KeyError(f'{model_id} is not in universal_vlm_inference_pipeline.MODELS')


def effective_backend(model_id):
    """The backend setup_model() will actually pick, after its redirects."""
    if model_id in uvip.DEEPINFRA_REDIRECT:
        return 'deepinfra'
    if model_id in uvip.CLAUDE_REDIRECT:
        return 'claude_api'
    return model_tuple(model_id)[1]


# ── prompt -> backend payload ─────────────────────────────────────────────────

def encode_pil(img, quality=85):
    """base64 JPEG of a PIL image, with the same settings as uvip.encode_image()."""
    buf = io.BytesIO()
    img.convert('RGB').save(buf, format='JPEG', quality=quality)
    return base64.standard_b64encode(buf.getvalue()).decode('utf-8')


def clamp_isotropic(img, max_side=CLAUDE_MAX_SIDE):
    """img scaled down so its long side is exactly max_side, or img if already within.

    Isotropic: the long side is set to max_side and the short side scaled by the same
    factor, so the aspect ratio is preserved to the nearest pixel and nothing is cropped.
    """
    w, h = img.size
    if max(w, h) <= max_side:
        return img
    if w >= h:
        size = (max_side, max(1, round(h * max_side / w)))
    else:
        size = (max(1, round(w * max_side / h)), max_side)
    return img.resize(size, PILImage.LANCZOS)


def build_b64_cache(image_cache):
    """{id(PIL image): base64 JPEG of its source file}, encoded once for the whole run.

    Keyed by object identity because build_prompt() puts the very objects from
    image_cache into its message list. The encoding is the inference pipeline's own
    encode_image(), applied to the original file at full resolution -- no resizing.
    """
    return {id(img): uvip.encode_image(get_image_path(index))
            for index, img in image_cache.items()}


def build_caches(image_cache):
    """({'openai': cache, 'claude': cache}, [indices that had to be clamped]).

    The two caches are the same object-keyed mapping, and share the same base64 string
    for every image within the Anthropic cap -- only the oversized ones are re-encoded,
    so the clamp costs one extra encode per oversized image and changes nothing else.
    """
    full = build_b64_cache(image_cache)
    claude, clamped = dict(full), []
    for index, img in image_cache.items():
        small = clamp_isotropic(img)
        if small is not img:
            claude[id(img)] = encode_pil(small)
            clamped.append((index, img.size, small.size))
    return {'openai': full, 'claude': claude}, clamped


def to_content_blocks(messages, caches, style):
    """build_prompt()'s [str | PIL.Image] list as typed content blocks.

    style 'openai' is the image_url/data-URI form the OpenAI SDK and DeepInfra take;
    'claude' is the base64 image source block the Anthropic SDK takes. Both shapes are
    copied from the corresponding query_* helper in the inference pipeline. Adjacent
    strings are merged so a prompt with 21 ICL examples does not turn into hundreds of
    one-line text blocks.
    """
    b64_cache = caches[style]
    blocks, text = [], []

    def flush():
        if text:
            blocks.append({'type': 'text', 'text': ''.join(text)})
            text.clear()

    for m in messages:
        if isinstance(m, str):
            text.append(m)
            continue
        flush()
        b64 = b64_cache[id(m)]
        if style == 'openai':
            blocks.append({'type': 'image_url',
                           'image_url': {'url': f'data:image/jpeg;base64,{b64}'}})
        else:
            blocks.append({'type': 'image',
                           'source': {'type': 'base64', 'media_type': 'image/jpeg',
                                      'data': b64}})
    flush()
    return blocks


def query_openai_sdk(client, model_id, blocks):
    """OpenAI-compatible chat completions (backends 'openai' and 'deepinfra').

    Newer OpenAI models reject max_tokens, and some reject a non-default temperature, so
    the call degrades through those two parameters -- but only when the error names the
    parameter, so a throttle or a real failure still propagates. Same fallback the
    pipeline's query_openai() uses.
    """
    messages = [{'role': 'user', 'content': blocks}]
    variants = [{'max_tokens': MAX_OUTPUT_TOKENS, 'temperature': TEMPERATURE},
                {'max_completion_tokens': MAX_OUTPUT_TOKENS, 'temperature': TEMPERATURE},
                {'max_completion_tokens': MAX_OUTPUT_TOKENS}]
    for i, kwargs in enumerate(variants):
        try:
            response = client.chat.completions.create(model=model_id, messages=messages,
                                                      **kwargs)
            return (response.choices[0].message.content or '').strip()
        except Exception as exc:
            named = any(p in str(exc) for p in
                        ('max_tokens', 'max_completion_tokens', 'temperature'))
            if i + 1 == len(variants) or not named:
                raise


def query_claude_sdk(client, model_id, blocks):
    """Anthropic SDK (backend 'claude_api').

    claude-opus-4-8 answers `temperature` is deprecated for this model, so temperature is
    dropped on a second try -- but only when the error names it, so a throttle or a real
    failure still propagates. Models that do accept it still get generate_examples.py's
    0.7.
    """
    messages = [{'role': 'user', 'content': blocks}]
    variants = [{}] if model_id in TEMP_REJECTED else [{'temperature': TEMPERATURE}, {}]
    for i, kwargs in enumerate(variants):
        try:
            response = client.messages.create(model=model_id,
                                              max_tokens=MAX_OUTPUT_TOKENS,
                                              messages=messages, **kwargs)
            return response.content[0].text.strip()
        except Exception as exc:
            if i + 1 == len(variants) or 'temperature' not in str(exc):
                raise
            # remembered, so the rest of the run skips the doomed first attempt
            TEMP_REJECTED.add(model_id)


def call_generator(messages, model, caches):
    """Raw text from one generator for one prompt. Backend dispatch only."""
    client, model_id, backend = model['client'], model['model_id'], model['backend']

    if backend == 'gemini':
        # identical to generate_examples.call_VLM: the PIL images go through untouched
        response = client.generate_content(
            messages, generation_config={'temperature': TEMPERATURE,
                                         'max_output_tokens': MAX_OUTPUT_TOKENS})
        return response.text.strip()

    if backend in ('openai', 'deepinfra'):
        return query_openai_sdk(client, model_id,
                                to_content_blocks(messages, caches, 'openai'))

    if backend == 'claude_api':
        return query_claude_sdk(client, model_id,
                                to_content_blocks(messages, caches, 'claude'))

    raise NotImplementedError(f"backend '{backend}' has no multi-image payload here")


def generate_one(messages, model, caches, mock=False):
    """(output dict, raw text), or (None, None) once the retries are used up.

    Mirrors generate_examples.call_VLM: MAX_NUM_ATTEMPTS tries, retry on an exception or
    on JSON that will not parse, give up quietly.
    """
    if mock:
        return mock_output(), 'MOCK'

    for attempt in range(MAX_NUM_ATTEMPTS):
        try:
            raw = call_generator(messages, model, caches)
        except Exception as exc:
            if 'ThrottlingException' in str(exc) or 'rate' in str(exc).lower():
                wait = 2 ** attempt
                print(f'    throttled, retrying in {wait}s '
                      f'({attempt + 1}/{MAX_NUM_ATTEMPTS})', file=sys.stderr)
                time.sleep(wait)
            else:
                print(f'    VLM error: {exc}', file=sys.stderr)
            continue

        output = extract_json(raw)
        if output is None:
            print(f'    json error, retrying ({attempt + 1}/{MAX_NUM_ATTEMPTS})',
                  file=sys.stderr)
            continue
        return output, raw

    return None, None


_MOCK_N = [0]


def mock_output():
    """Plausibly-shaped output for --mock, alternating verdicts so the UI gets both."""
    _MOCK_N[0] += 1
    if _MOCK_N[0] % 4 == 0:
        return {'unsuitable': 'MOCK: the scene has no semantically meaningful '
                              'attributes to build a question on.'}
    return {'question': 'MOCK: which out-of-frame object is more likely?',
            'options': {'A': 'MOCK: the first option', 'B': 'MOCK: the second option'},
            'reasoning': 'MOCK: this is a placeholder, not a real generator output, '
                         'so the answer is A.',
            'correct_answer': 'A'}


# ── outputs on disk ───────────────────────────────────────────────────────────

def model_dir(alias, version):
    return os.path.join(OUTPUT_DIR, VERSION_DIRS[version], alias)


def output_path(alias, image_id, version):
    return os.path.join(model_dir(alias, version),
                        '%s-%d-output.json' % (image_id, QNUM))


def save_output(alias, image_id, output, raw, version):
    with open(output_path(alias, image_id, version), 'w') as f:
        json.dump(output, f, indent=2)
    if SAVE_RAW and raw is not None:
        with open(os.path.join(model_dir(alias, version),
                               '%s-%d-LLM_raw.txt' % (image_id, QNUM)), 'w') as f:
            f.write(raw)


def save_inputs(image_ids, pixmocap_data):
    """The images and captions the models were shown, beside the outputs."""
    images_dir   = os.path.join(OUTPUT_DIR, 'images')
    captions_dir = os.path.join(OUTPUT_DIR, 'captions')
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(captions_dir, exist_ok=True)
    for image_id in image_ids:
        index = int(image_id)
        dst = os.path.join(images_dir, f'{image_id}.png')
        if not os.path.exists(dst):
            shutil.copy(get_image_path(index), dst)
        cap = os.path.join(captions_dir, f'{image_id}.txt')
        if not os.path.exists(cap):
            with open(cap, 'w') as f:
                f.write(pixmocap_data[index]['caption'])


# ── per-model run ─────────────────────────────────────────────────────────────

def run_model(alias, model_id, version, prompts, image_ids, caches, workers, mock,
              overwrite, clamped=()):
    """Generate for every image under one model and one prompt version.

    Returns (n_written, n_failed).
    """
    os.makedirs(model_dir(alias, version), exist_ok=True)
    vlm_name = model_tuple(model_id)
    backend  = effective_backend(model_id)
    tag      = f'{alias} {version}'

    todo = [i for i in image_ids
            if overwrite or not os.path.exists(output_path(alias, i, version))]
    skipped = len(image_ids) - len(todo)
    if not todo:
        print(f'{tag:17s} all {len(image_ids)} already present, nothing to do')
        return 0, 0

    # One client for the whole model: every backend in play is a thread-safe HTTP SDK
    # client (OpenAI, Anthropic, google.generativeai), so there is no boto3 here to
    # worry about sharing.
    model = None if mock else uvip.setup_model(vlm_name)
    written, failed = [], []

    def work(image_id):
        output, raw = generate_one(prompts[image_id], model, caches, mock=mock)
        if output is None:
            failed.append(image_id)
            print(f'  {tag}/{image_id}: no usable output, skipping', file=sys.stderr)
            return
        save_output(alias, image_id, output, raw, version)
        written.append(image_id)

    label = f'{tag} ({"mock" if mock else backend})'
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(tqdm(pool.map(work, todo), total=len(todo), desc=label, unit='img'))

    rejected = model_id in TEMP_REJECTED
    record = {'alias': alias, 'model_id': model_id, 'backend': backend,
              'prompt_version': version, 'mock': bool(mock),
              'temperature': None if rejected else TEMPERATURE,
              'max_output_tokens': MAX_OUTPUT_TOKENS}
    if rejected:
        record['temperature_note'] = (
            f'this model rejects `temperature`, so the request omitted it and ran at the '
            f'API default; generate_examples.py asks for {TEMPERATURE}')
    if backend == 'claude_api' and clamped:
        # provenance on disk: these images could not be sent at full resolution
        record['image_clamp'] = {
            'max_side_px': CLAUDE_MAX_SIDE,
            'reason': 'Anthropic many-image request limit',
            'resize': 'isotropic, aspect ratio preserved, no crop',
            'images': {'%09d' % i: {'from': list(a), 'to': list(b)}
                       for i, a, b in clamped}}
    with open(os.path.join(model_dir(alias, version), '_model.json'), 'w') as f:
        json.dump(record, f, indent=2)

    note = f', {skipped} already present' if skipped else ''
    print(f'{tag:17s} {len(written)} written, {len(failed)} failed{note}')
    return len(written), len(failed)


def main():
    global SAVE_RAW
    aliases = [a for a, _ in MODEL_ALIASES]
    parser = argparse.ArgumentParser(
        description='AI-generate questions for the HumanGen images from several models.')
    parser.add_argument('--models', nargs='+', choices=aliases, default=aliases,
                        help='which generators to run (default: all eight)')
    parser.add_argument('--versions', nargs='+', default=sorted(PROMPT_VERSIONS),
                        choices=sorted(PROMPT_VERSIONS),
                        help='which generator prompt versions to sweep (default: all). '
                             'v1 is prompt_utils, v2 is prompt_utils_v2.')
    parser.add_argument('--random_seed', type=int, default=0,
                        help='seeds the shared prompts: ICL order and A/B flips')
    parser.add_argument('--limit', type=int, default=None,
                        help='only the first N images, for a cheap smoke test')
    parser.add_argument('--workers', type=int, default=4,
                        help='concurrent requests per model')
    parser.add_argument('--save_raw', action='store_true',
                        help='also write each raw model response')
    parser.add_argument('--overwrite', action='store_true',
                        help='regenerate outputs that already exist')
    parser.add_argument('--save_icl', action='store_true',
                        help='also dump the in-context examples, as generate_examples.py does')
    parser.add_argument('--mock', action='store_true',
                        help='write placeholder outputs without calling any API')
    args = parser.parse_args()

    SAVE_RAW = args.save_raw

    # fail before spending anything if a requested model is not reachable this way
    chosen = [(a, m) for a, m in MODEL_ALIASES if a in args.models]
    bad = [(a, effective_backend(m)) for a, m in chosen
           if effective_backend(m) not in SUPPORTED_BACKENDS]
    if bad:
        sys.exit('these models resolve to a backend with no multi-image payload here: '
                 + ', '.join(f'{a} ({b})' for a, b in bad))

    *_, image_to_path = load_HumanGen_data(ignore_status=False)
    image_ids = sorted(image_to_path)
    if args.limit:
        image_ids = image_ids[:args.limit]
    indices = [int(i) for i in image_ids]

    versions = [v for v in sorted(PROMPT_VERSIONS) if v in args.versions]
    print(f'{len(image_ids)} HumanGen images x {len(chosen)} models x '
          f'{len(versions)} prompt versions = '
          f'{len(image_ids) * len(chosen) * len(versions)} generations'
          f'{" (mock)" if args.mock else ""}')
    for a, m in chosen:
        print(f'  {a:13s} {m}  [{effective_backend(m)}]')
    for v in versions:
        _, icl, _ = get_prompt_version(v)
        print(f'  prompt {v}: {len(icl)} ICL examples over '
              f'{len({e["index"] for e in icl})} images '
              f'-> {VERSION_DIRS[v]}/')

    print('loading PixMo-Cap captions...')
    pixmocap_data = load_pixmocap_parquets()
    # pixmocap_data is a list of records, so an image index is a row position in it
    missing = [i for i in indices if not 0 <= i < len(pixmocap_data)]
    if missing:
        sys.exit(f'no caption for {len(missing)} images, e.g. {missing[:3]}')

    print('loading images...')
    # One cache covering the query images and EVERY version's ICL images, so each image
    # is loaded and encoded once no matter how many versions are in the run. Passing the
    # other versions' ICL indices as extra "query" indices is enough, since
    # build_image_cache always unions in the version's own ICL set.
    extra = [e['index'] for v in versions for e in get_prompt_version(v)[1]]
    image_cache = build_image_cache(indices + extra)

    # Prompts are built once per version and reused by every model, so a model-to-model
    # comparison is never confounded by a different ICL order. v1 is seeded exactly as it
    # was when the v1 sweep ran -- seed, then the 40 images in order -- so rerunning
    # reproduces those prompts whether or not v2 is also requested; later versions get
    # their own derived seed.
    prompts = {}
    for version in versions:
        random.seed(args.random_seed if version == 'v1'
                    else f'{args.random_seed}-{version}')
        prompts[version] = {
            image_id: build_prompt(int(image_id), pixmocap_data, image_cache,
                                   version=version)
            for image_id in image_ids}
        n_images = sum(1 for m in next(iter(prompts[version].values()))
                       if not isinstance(m, str))
        print(f'built {len(prompts[version])} {version} prompts, '
              f'{n_images} image messages each')

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    save_inputs(image_ids, pixmocap_data)
    if args.save_icl:
        # per version, or the two ICL dumps would overwrite each other
        for version in versions:
            save_ICL_examples_in_nice_format(
                pixmocap_data, os.path.join(OUTPUT_DIR, VERSION_DIRS[version]),
                version=version)

    # Gemini takes the PIL images directly, so base64 is only needed if some other
    # backend is in the run.
    needs_b64 = any(effective_backend(m) != 'gemini' for _, m in chosen)
    caches, clamped = ({'openai': {}, 'claude': {}}, [])
    if needs_b64 and not args.mock:
        caches, clamped = build_caches(image_cache)
    b64_cache = caches['openai']
    if clamped and any(effective_backend(m) == 'claude_api' for _, m in chosen):
        print(f'{len(clamped)} images exceed the Anthropic many-image cap of '
              f'{CLAUDE_MAX_SIDE}px and are resized isotropically for that backend only:')
        for index, before, after in clamped:
            print(f'  {index:09d}  {before[0]}x{before[1]} -> {after[0]}x{after[1]}')
    if b64_cache:
        # the cache holds every ICL image plus every query image, but one request only
        # carries the ICL set and a single query image
        query_keys = {id(image_cache[i]) for i in indices}
        icl_bytes  = sum(len(v) for k, v in b64_cache.items() if k not in query_keys)
        query_mean = (sum(len(v) for k, v in b64_cache.items() if k in query_keys)
                      / max(1, len(query_keys)))
        print(f'encoded {len(b64_cache)} images at full resolution '
              f'({sum(len(v) for v in b64_cache.values()) / 1e6:.1f} MB of base64 in all, '
              f'~{(icl_bytes + query_mean) / 1e6:.1f} MB per request)')

    totals = [0, 0]
    for version in versions:
        for alias, model_id in chosen:
            written, failed = run_model(alias, model_id, version, prompts[version],
                                        image_ids, caches, args.workers, args.mock,
                                        args.overwrite, clamped=clamped)
            totals[0] += written
            totals[1] += failed

    print(f'\n{totals[0]} outputs written, {totals[1]} failed. Results in {OUTPUT_DIR}')
    print('visualize with: /opt/miniconda3/envs/ai2thor3/bin/python3 '
          'make_aigen_exploration_webui.py')


if __name__ == '__main__':
    main()
