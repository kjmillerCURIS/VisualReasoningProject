#!/usr/bin/env python3
"""
make_aigen_exploration_webui.py

Builds a small static web UI for browsing what generate_aigen_model_exploration.py
produced: one image at a time, with a radio button per generator model.

    left/right arrow keys (or the buttons)   flip between images
    up/down arrow keys (or the radios)       flip between models
    v (or the radios)                        flip between prompt versions

For the selected image, model and prompt version it shows the image, the question, both
options labelled correct and incorrect, and the generator's reasoning. When the model
flagged the image as unsuitable instead of writing a question, it shows the unsuitability
reasoning in its place. The strip of squares under the nav is the whole image set
coloured by that model's verdict, so you can see at a glance where it refused; click a
square to jump to it.

Every model and every version always gets a radio, whether or not it has been generated
yet, and a combination with nothing on disk says so instead of being hidden. That makes a
partial sweep browsable: build the page whenever, and the gaps fill in as they finish.
The human row is the same under either version -- the annotators did not use a prompt.

Writes, into AIGeneratorModelExploration/:
    index.html  style.css  app.js    the UI itself
    data.js     every output baked into one JS object

The data is a plain <script src> rather than a fetch, so index.html works when opened
straight off the disk -- file:// forbids fetch, which would leave the page blank.

Run:
    /opt/miniconda3/envs/ai2thor3/bin/python3 make_aigen_exploration_webui.py
    open AIGeneratorModelExploration/index.html
"""

import os, re, sys, json, argparse, datetime

from data_utils import load_HumanGen_data
from generate_aigen_model_exploration import (OUTPUT_DIR, MODEL_ALIASES, QNUM,
                                              VERSION_DIRS)

# The human annotators get a radio of their own, first, as the reference the generated
# questions are there to be compared against. It is not a model directory -- the
# questions are read straight from the HumanGen source via data_utils.
HUMAN_ALIAS = 'human'

OUT_PATTERN = re.compile(r'^(\d+)-(\d+)-output\.json$')
MAX_RAW     = 20000   # characters of a saved raw response worth embedding


def read_json(path):
    with open(path) as f:
        return json.load(f)


def read_text(path):
    with open(path) as f:
        return f.read().strip()


def collect_images():
    """[{id, file, caption}] for every image in the run, in id order."""
    images_dir   = os.path.join(OUTPUT_DIR, 'images')
    captions_dir = os.path.join(OUTPUT_DIR, 'captions')
    if not os.path.isdir(images_dir):
        sys.exit(f'no images in {images_dir} -- run generate_aigen_model_exploration.py first')

    images = []
    for fname in sorted(os.listdir(images_dir)):
        if not fname.endswith('.png'):
            continue
        image_id = os.path.splitext(fname)[0]
        caption_path = os.path.join(captions_dir, f'{image_id}.txt')
        images.append({
            'id': image_id,
            'file': f'images/{fname}',
            'caption': read_text(caption_path) if os.path.exists(caption_path) else '',
        })
    return images


def question_item(output, qid=None):
    """One question, with its options already split into correct and incorrect.

    The HumanGen files and the generator outputs share this schema, so the same
    unpacking serves both.
    """
    options = output.get('options') or {}
    correct = output.get('correct_answer')
    other   = 'B' if correct == 'A' else 'A'
    return {'id': qid,
            'question': output.get('question', ''),
            'correct_letter': correct,
            'incorrect_letter': other,
            'correct': options.get(correct, ''),
            'incorrect': options.get(other, ''),
            'reasoning': output.get('reasoning', '')}


def entry_for(output, raw):
    """One model's verdict on one image, plus whatever the human review decided.

    Questions live in a list even though a generator only ever writes one, because the
    human annotators wrote up to four on a single image and the UI renders both the
    same way.

    Two fields come from apply_exploration_filter.py rather than from the generator:
    AMBIGUOUS marks a question the review rejected, and ORIG_GENERATED_ANSWER records
    the generator's original letter when the review reassigned the answer. The question
    itself already holds the corrected correct_answer, so question_item() needs no
    special handling -- the flip is respected simply by reading the file.
    """
    if 'unsuitable' in output:
        return {'status': 'unsuitable',
                'unsuitable': output['unsuitable'],
                'raw': raw}

    item = question_item(output)
    orig = output.get('ORIG_GENERATED_ANSWER')
    if orig and orig != output.get('correct_answer'):
        item['flipped_from'] = orig

    status = 'ambiguous' if output.get('AMBIGUOUS') is True else 'suitable'
    return {'status': status, 'questions': [item], 'raw': raw}


def collect_human():
    """({image_id: entry}, meta) for the human-written questions.

    Several images carry more than one, so they are grouped by image and sorted by
    question id. ignore_status=False keeps this to the questions that passed quality
    review, matching every other script that reads this data.
    """
    l3_to_image, _, l3_to_question, _, _ = load_HumanGen_data(ignore_status=False)

    by_image = {}
    for l3_id in sorted(l3_to_question):
        by_image.setdefault(l3_to_image[l3_id], []).append(
            question_item(l3_to_question[l3_id], qid=l3_id))

    outputs = {image_id: {'status': 'suitable', 'questions': items, 'raw': None}
               for image_id, items in by_image.items()}
    meta = {'alias': HUMAN_ALIAS, 'model_id': 'human annotators',
            'backend': 'HumanGen', 'human': True}
    return outputs, meta


def collect_model(alias, version):
    """({image_id: entry}, meta) for one model+version, or (None, None) if absent."""
    mdir = os.path.join(OUTPUT_DIR, VERSION_DIRS[version], alias)
    if not os.path.isdir(mdir):
        return None, None

    meta_path = os.path.join(mdir, '_model.json')
    meta = read_json(meta_path) if os.path.exists(meta_path) else {'alias': alias}

    outputs = {}
    for fname in sorted(os.listdir(mdir)):
        m = OUT_PATTERN.match(fname)
        if not m or int(m.group(2)) != QNUM:
            continue
        image_id = m.group(1)

        raw_path = os.path.join(mdir, f'{image_id}-{QNUM}-LLM_raw.txt')
        raw = None
        if os.path.exists(raw_path):
            raw = read_text(raw_path)
            if len(raw) > MAX_RAW:
                raw = raw[:MAX_RAW] + '\n... [truncated]'

        outputs[image_id] = entry_for(read_json(os.path.join(mdir, fname)), raw)
    return outputs, meta


def report(label, model_outputs, n_images):
    n_un  = sum(1 for e in model_outputs.values() if e['status'] == 'unsuitable')
    n_amb = sum(1 for e in model_outputs.values() if e['status'] == 'ambiguous')
    n_ok  = len(model_outputs) - n_un - n_amb
    n_fl  = sum(1 for e in model_outputs.values()
                for q in (e.get('questions') or []) if q.get('flipped_from'))
    extra = f', {n_amb} ambiguous' if n_amb else ''
    extra += f', {n_fl} flipped' if n_fl else ''
    print(f'  {label:17s} {n_ok:3d} suitable, {n_un:3d} unsuitable, '
          f'{n_images - len(model_outputs):3d} missing{extra}')


def build_data(selected=None, with_human=True):
    """The whole UI payload, with outputs keyed by prompt version then model.

    `selected` limits the generated models to those aliases; the human row is independent
    of that and is dropped only by with_human=False. A model keeps its radio even when a
    version has produced nothing for it yet, so a half-finished sweep is still navigable
    and the empty cells announce themselves.
    """
    images   = collect_images()
    versions = sorted(VERSION_DIRS)
    models, outputs = [], {v: {} for v in versions}

    human_outputs = None
    if with_human:
        human_outputs, hmeta = collect_human()
        models.append({'alias': HUMAN_ALIAS, 'model_id': hmeta['model_id'],
                       'backend': hmeta['backend'], 'mock': False, 'human': True})
        report(HUMAN_ALIAS, human_outputs, len(images))

    for alias, model_id in MODEL_ALIASES:
        if selected is not None and alias not in selected:
            continue
        found, entry_meta = False, {}
        for version in versions:
            model_outputs, meta = collect_model(alias, version)
            if model_outputs is None:
                print(f'  {alias + " " + version:17s} not generated yet')
                continue
            outputs[version][alias] = model_outputs
            entry_meta = entry_meta or meta
            found = True
            report(f'{alias} {version}', model_outputs, len(images))

        # the radio appears either way; without it a missing version would be invisible
        models.append({'alias': alias,
                       'model_id': entry_meta.get('model_id', model_id),
                       'backend': entry_meta.get('backend', ''),
                       'mock': bool(entry_meta.get('mock')), 'human': False,
                       'generated': found})

    # the annotators wrote their questions without any prompt, so the human row is the
    # same under every version rather than absent from all but one
    if human_outputs is not None:
        for version in versions:
            outputs[version][HUMAN_ALIAS] = human_outputs

    if not models:
        sys.exit('nothing to show -- run generate_aigen_model_exploration.py first')

    return {'generated': datetime.datetime.now().strftime('%Y-%m-%d %H:%M'),
            'images': images, 'models': models, 'versions': versions,
            'outputs': outputs}


INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Generator Model Exploration</title>
<link rel="stylesheet" href="style.css">
</head>
<body>
<header class="bar" id="bar">
  <div class="row title-row">
    <h1>Generator model exploration</h1>
    <span class="meta" id="runmeta"></span>
  </div>

  <div class="row" id="versionrow">
    <span class="key">Prompt</span>
    <div class="radios" id="versions"></div>
  </div>

  <div class="row">
    <span class="key">Model</span>
    <div class="radios" id="models"></div>
  </div>

  <div class="row">
    <span class="key">Image</span>
    <div class="nav">
      <button id="prev" title="Previous image (left arrow)">&#8592;</button>
      <span class="counter" id="counter">&nbsp;</span>
      <button id="next" title="Next image (right arrow)">&#8594;</button>
    </div>
    <span class="tally" id="tally"></span>
  </div>

  <div class="strip" id="strip"></div>
</header>

<main>
  <section class="imgcol" id="imgcol">
    <div class="frame"><img id="photo" alt=""></div>
    <div class="imgmeta"><span class="mono" id="imgid"></span></div>
    <details class="fold">
      <summary>PixMo-Cap caption <span class="hint">(shown to the generator)</span></summary>
      <p id="caption"></p>
    </details>
  </section>

  <section class="outcol" id="out"></section>
</main>

<footer>
  <span><kbd>&#8592;</kbd> <kbd>&#8594;</kbd> image</span>
  <span><kbd>&#8593;</kbd> <kbd>&#8595;</kbd> model</span>
  <span><kbd>v</kbd> prompt version</span>
</footer>

<script src="data.js"></script>
<script src="app.js"></script>
</body>
</html>
"""


STYLE_CSS = """/* Generator model exploration -- a review tool, so: quiet neutrals with a slight
   cool bias, one teal accent for selection, and verdict colour used only on verdicts. */

:root {
  --bg:      #f6f7f9;
  --panel:   #ffffff;
  --ink:     #191d23;
  --muted:   #5c6873;
  --line:    #d9dfe5;
  --line-soft:#e8ecf0;
  --accent:  #15697a;
  --accent-ink: #ffffff;
  --ok:      #1c7350;
  --ok-bg:   #e8f4ee;
  --no:      #98393c;
  --no-bg:   #f8eceb;
  --warn:    #875200;
  --warn-bg: #fbf0dd;
  --shadow:  0 1px 2px rgba(20, 30, 40, .07), 0 6px 18px rgba(20, 30, 40, .05);
  --radius:  7px;
}

@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg:      #13171b;
    --panel:   #1b2126;
    --ink:     #e6eaee;
    --muted:   #94a0aa;
    --line:    #2b333a;
    --line-soft:#242b31;
    --accent:  #4ea7ba;
    --accent-ink: #0d1316;
    --ok:      #68c39a;
    --ok-bg:   #16302a;
    --no:      #e39a9c;
    --no-bg:   #33211f;
    --warn:    #e0b36a;
    --warn-bg: #30271a;
    --shadow:  0 1px 2px rgba(0, 0, 0, .4);
  }
}

:root[data-theme="dark"] {
  --bg: #13171b; --panel: #1b2126; --ink: #e6eaee; --muted: #94a0aa;
  --line: #2b333a; --line-soft: #242b31; --accent: #4ea7ba; --accent-ink: #0d1316;
  --ok: #68c39a; --ok-bg: #16302a; --no: #e39a9c; --no-bg: #33211f;
  --warn: #e0b36a; --warn-bg: #30271a; --shadow: 0 1px 2px rgba(0, 0, 0, .4);
}

* { box-sizing: border-box; }

body {
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font: 14px/1.55 ui-sans-serif, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  -webkit-font-smoothing: antialiased;
}

.mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }

/* ── header ─────────────────────────────────────────────────────────────── */

.bar {
  position: sticky; top: 0; z-index: 10;
  background: var(--panel);
  border-bottom: 1px solid var(--line);
  padding: 12px 16px 10px;
  display: flex; flex-direction: column; gap: 9px;
}

.row { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
.title-row { justify-content: space-between; }

h1 {
  margin: 0;
  font-size: 15px; font-weight: 650; letter-spacing: -.1px;
}

.meta, .tally { color: var(--muted); font-size: 12px; }
.tally { font-variant-numeric: tabular-nums; }

.key {
  color: var(--muted);
  font-size: 10.5px; font-weight: 650;
  letter-spacing: .09em; text-transform: uppercase;
  min-width: 46px;
}

.radios { display: flex; gap: 5px; flex-wrap: wrap; }

.radios label {
  display: inline-flex; align-items: center;
  padding: 3px 10px;
  border: 1px solid var(--line);
  border-radius: 999px;
  font-size: 12.5px;
  cursor: pointer;
  user-select: none;
  background: var(--panel);
  transition: background .12s, border-color .12s, color .12s;
}
.radios label:hover { border-color: var(--accent); }
.radios input { position: absolute; opacity: 0; pointer-events: none; }
.radios label.on {
  background: var(--accent); border-color: var(--accent); color: var(--accent-ink);
  font-weight: 600;
}

.nav { display: flex; align-items: center; gap: 4px; }

.nav button {
  width: 27px; height: 25px;
  border: 1px solid var(--line); border-radius: 5px;
  background: var(--panel); color: var(--ink);
  font-size: 13px; cursor: pointer;
}
.nav button:hover { border-color: var(--accent); color: var(--accent); }
.nav button:disabled { opacity: .35; cursor: default; }

.counter {
  min-width: 62px; text-align: center;
  font-size: 12.5px; font-variant-numeric: tabular-nums; color: var(--muted);
}

/* the whole image set, coloured by this model's verdict */
.strip { display: flex; gap: 2px; flex-wrap: wrap; }

.strip i {
  width: 13px; height: 13px;
  border-radius: 2px;
  background: var(--line);
  cursor: pointer;
  display: block;
}
.strip i.suitable   { background: var(--ok); }
.strip i.unsuitable { background: var(--warn); }
.strip i.ambiguous  { background: var(--no); }
.strip i.missing    { background: var(--line); }
.strip i.here { outline: 2px solid var(--ink); outline-offset: 1px; }

/* ── body ───────────────────────────────────────────────────────────────── */

main {
  display: grid;
  grid-template-columns: minmax(300px, 44%) 1fr;
  gap: 18px;
  align-items: start;
  padding: 18px 16px 30px;
  max-width: 1500px;
}

.imgcol { position: sticky; top: 148px; display: flex; flex-direction: column; gap: 8px; }

.frame {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: var(--radius);
  box-shadow: var(--shadow);
  padding: 7px;
  display: flex; justify-content: center;
}

#photo {
  display: block;
  max-width: 100%; max-height: 62vh;
  border-radius: 3px;
  object-fit: contain;
}

.imgmeta { color: var(--muted); font-size: 12px; }

.fold {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: var(--radius);
  padding: 7px 11px;
  font-size: 12.5px;
}
.fold summary { cursor: pointer; color: var(--muted); font-weight: 600; }
.fold p { margin: 8px 0 2px; color: var(--ink); line-height: 1.6; }
.hint { font-weight: 400; }

.outcol { display: flex; flex-direction: column; gap: 11px; min-width: 0; }

.card {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: var(--radius);
  box-shadow: var(--shadow);
  padding: 11px 14px 13px;
}

.card h2 {
  margin: 0 0 6px;
  color: var(--muted);
  font-size: 10.5px; font-weight: 650;
  letter-spacing: .09em; text-transform: uppercase;
}

.card p { margin: 0; line-height: 1.62; }
.question { font-size: 16.5px; line-height: 1.45; font-weight: 500; }

/* reasoning heading inside a question card: reads as h2 does, but set off from the
   options above it */
h3.sub {
  margin: 13px 0 5px;
  color: var(--muted);
  font-size: 10.5px; font-weight: 650;
  letter-spacing: .09em; text-transform: uppercase;
}

.qid { margin-top: 5px; color: var(--muted); font-size: 11px; }

.opts { margin-top: 10px; }

.pill {
  display: inline-flex; align-items: center; gap: 6px;
  padding: 2px 10px; border-radius: 999px;
  font-size: 11.5px; font-weight: 650;
  letter-spacing: .04em; text-transform: uppercase;
}
.pill.suitable   { background: var(--ok-bg);   color: var(--ok); }
.pill.unsuitable { background: var(--warn-bg); color: var(--warn); }
.pill.ambiguous  { background: var(--no-bg);   color: var(--no); }
.pill.missing    { background: var(--no-bg);   color: var(--no); }

/* a review note sits with the question rather than shouting over it */
.reviewnote {
  margin: 0 0 8px; padding: 6px 10px;
  border-left: 3px solid var(--no); border-radius: 4px;
  background: var(--no-bg); color: var(--no);
  font-size: 12.5px; font-weight: 600;
}
.flipnote {
  margin: 9px 0 0; font-size: 12.5px; font-weight: 600; color: var(--warn);
}

.verdict { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
.verdict .who { color: var(--muted); font-size: 12px; }

/* options: the letter the generator assigned, then the text */
.opts { display: flex; flex-direction: column; gap: 7px; }

.opt {
  display: grid; grid-template-columns: auto 1fr; gap: 10px;
  align-items: baseline;
  border: 1px solid var(--line-soft);
  border-left-width: 3px;
  border-radius: 5px;
  padding: 8px 11px;
}
.opt.right { border-left-color: var(--ok);  background: var(--ok-bg); }
.opt.wrong { border-left-color: var(--no);  background: var(--no-bg); }

.opt .tag {
  font-size: 10.5px; font-weight: 700;
  letter-spacing: .06em; text-transform: uppercase;
  white-space: nowrap;
}
.opt.right .tag { color: var(--ok); }
.opt.wrong .tag { color: var(--no); }

.rawfold { font-size: 12px; }
.rawfold pre {
  margin: 8px 0 0;
  padding: 9px 11px;
  background: var(--bg);
  border: 1px solid var(--line-soft);
  border-radius: 5px;
  overflow-x: auto;
  white-space: pre-wrap;
  word-break: break-word;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 11.5px; line-height: 1.5;
}

footer {
  display: flex; gap: 16px;
  padding: 10px 16px 22px;
  color: var(--muted); font-size: 11.5px;
}

kbd {
  border: 1px solid var(--line); border-bottom-width: 2px;
  border-radius: 4px;
  padding: 0 4px;
  font-family: inherit; font-size: 11px;
  background: var(--panel);
}

@media (max-width: 900px) {
  main { grid-template-columns: 1fr; }
  .imgcol { position: static; }
  #photo { max-height: 46vh; }
}
"""


APP_JS = """/* Generator model exploration: one image at a time, one model at a time.
   All state is two indices; render() redraws from them. */

(function () {
  'use strict';

  var D = window.EXPLORATION_DATA;
  var images = D.images, models = D.models, versions = D.versions;

  var el = {
    bar:        document.getElementById('bar'),
    imgcol:     document.getElementById('imgcol'),
    runmeta:    document.getElementById('runmeta'),
    versionrow: document.getElementById('versionrow'),
    versions:   document.getElementById('versions'),
    models:   document.getElementById('models'),
    strip:   document.getElementById('strip'),
    prev:    document.getElementById('prev'),
    next:    document.getElementById('next'),
    counter: document.getElementById('counter'),
    tally:   document.getElementById('tally'),
    photo:   document.getElementById('photo'),
    imgid:   document.getElementById('imgid'),
    caption: document.getElementById('caption'),
    out:     document.getElementById('out')
  };

  var mi = 0, ii = 0, vi = 0;

  /* Remembering where you were is a per-viewer convenience, so localStorage is the
     right home for it -- and it may be unavailable, so nothing depends on it. */
  function remember() {
    try {
      localStorage.setItem('gme.model', models[mi].alias);
      localStorage.setItem('gme.image', images[ii].id);
      localStorage.setItem('gme.version', versions[vi]);
    } catch (e) { /* private window, blocked storage: fine */ }
  }

  function restore() {
    try {
      var m = models.findIndex(function (x) { return x.alias === localStorage.getItem('gme.model'); });
      var i = images.findIndex(function (x) { return x.id === localStorage.getItem('gme.image'); });
      var v = versions.indexOf(localStorage.getItem('gme.version'));
      if (m >= 0) mi = m;
      if (i >= 0) ii = i;
      if (v >= 0) vi = v;
    } catch (e) { /* fall back to the first image of the first model */ }
  }

  function entry(version, alias, imageId) {
    var byModel = D.outputs[version] || {};
    var byImage = byModel[alias] || {};
    return byImage[imageId] || { status: 'missing' };
  }

  function text(tag, cls, s) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    n.textContent = s;          /* textContent, so model output is never parsed as HTML */
    return n;
  }

  function card(heading, body) {
    var c = document.createElement('section');
    c.className = 'card';
    if (heading) c.appendChild(text('h2', null, heading));
    c.appendChild(body);
    return c;
  }

  /* ── header ─────────────────────────────────────────────────────────── */

  function buildVersions() {
    versions.forEach(function (v, k) {
      var label = document.createElement('label');
      label.title = 'generator prompt ' + v;

      var radio = document.createElement('input');
      radio.type = 'radio';
      radio.name = 'version';
      radio.checked = k === vi;
      radio.addEventListener('change', function () { vi = k; render(); });

      label.appendChild(radio);
      label.appendChild(document.createTextNode(v));
      el.versions.appendChild(label);
    });
  }

  function buildModels() {
    el.runmeta.textContent = images.length + ' images \\u00b7 ' + models.length +
                             ' models \\u00b7 ' + versions.length +
                             ' prompt versions \\u00b7 built ' + D.generated;

    models.forEach(function (m, k) {
      var label = document.createElement('label');
      label.title = m.model_id + (m.backend ? '  [' + m.backend + ']' : '');

      var radio = document.createElement('input');
      radio.type = 'radio';
      radio.name = 'model';
      radio.checked = k === mi;
      radio.addEventListener('change', function () { mi = k; render(); });

      label.appendChild(radio);
      label.appendChild(document.createTextNode(m.alias + (m.mock ? ' (mock)' : '')));
      el.models.appendChild(label);
    });
  }

  function buildStrip() {
    images.forEach(function (img, k) {
      var cell = document.createElement('i');
      cell.addEventListener('click', function () { ii = k; render(); });
      el.strip.appendChild(cell);
    });
  }

  /* ── render ─────────────────────────────────────────────────────────── */

  function renderStrip(version, alias) {
    var counts = { suitable: 0, unsuitable: 0, ambiguous: 0, missing: 0 }, nq = 0;
    Array.prototype.forEach.call(el.strip.children, function (cell, k) {
      var e = entry(version, alias, images[k].id), st = e.status;
      counts[st]++;
      nq += (e.questions || []).length;
      cell.className = st + (k === ii ? ' here' : '');
      var n = (e.questions || []).length;
      cell.title = images[k].id + ' \\u2014 ' + st +
                   (n > 1 ? ' (' + n + ' questions)' : '');
    });

    var parts = [];
    if (nq !== counts.suitable + counts.ambiguous) parts.push(nq + ' questions');
    parts.push(counts.suitable + ' suitable');
    if (counts.unsuitable) parts.push(counts.unsuitable + ' unsuitable');
    if (counts.ambiguous) parts.push(counts.ambiguous + ' flagged ambiguous');
    if (counts.missing) parts.push(counts.missing + ' no output');
    el.tally.textContent = parts.join(' \\u00b7 ');
  }

  /* One question as a single card: the question, its two options, its reasoning.
     Kept as one block because an image can carry four human questions, and three
     separate cards each would stop reading as one question. */
  function questionCard(q, k, n, isHuman) {
    var c = document.createElement('section');
    c.className = 'card';
    c.appendChild(text('h2', null,
      n > 1 ? 'Question ' + (k + 1) + ' of ' + n : 'Question'));
    c.appendChild(text('p', 'question', q.question));
    if (q.id) c.appendChild(text('div', 'qid mono', q.id));

    var opts = document.createElement('div');
    opts.className = 'opts';
    [['right', 'Correct', q.correct_letter, q.correct],
     ['wrong', 'Incorrect', q.incorrect_letter, q.incorrect]
    ].forEach(function (o) {
      var row = document.createElement('div');
      row.className = 'opt ' + o[0];
      row.appendChild(text('span', 'tag', o[1] + (o[2] ? ' \\u00b7 ' + o[2] : '')));
      row.appendChild(text('span', null, o[3]));
      opts.appendChild(row);
    });
    c.appendChild(opts);

    if (q.flipped_from) {
      c.appendChild(text('p', 'flipnote',
        '(Kevin flipped the answer \\u2014 the generator originally said '
        + q.flipped_from + ')'));
    }

    c.appendChild(text('h3', 'sub',
      isHuman ? "Annotator's reasoning" : "Generator's reasoning"));
    c.appendChild(text('p', null, q.reasoning));
    return c;
  }

  function renderOutput(e, alias) {
    el.out.textContent = '';

    var isHuman = !!models[mi].human;
    var qs = e.questions || [];

    var pill = e.status === 'unsuitable' ? 'flagged unsuitable'
             : e.status === 'ambiguous'  ? 'excluded from the dataset'
             : e.status === 'missing'    ? 'no output'
             : isHuman ? qs.length + (qs.length === 1 ? ' human question'
                                                      : ' human questions')
             : 'question generated';

    var verdict = document.createElement('div');
    verdict.className = 'verdict';
    verdict.appendChild(text('span', 'pill ' + e.status, pill));
    verdict.appendChild(text('span', 'who', isHuman ? models[mi].model_id
                                                    : alias + ' \\u2014 ' + models[mi].model_id));
    el.out.appendChild(card(null, verdict));

    if (e.status === 'missing') {
      el.out.appendChild(card('Generation missing', text('p', null,
        'Nothing on disk for ' + alias + ' with prompt ' + versions[vi] + ' on this '
        + 'image. Either that combination has not been generated yet, or the model '
        + 'failed to return parseable JSON for it. Rerunning the generator fills it in '
        + '\\u2014 anything already present is skipped.')));
      return;
    }

    if (e.status === 'unsuitable') {
      el.out.appendChild(card('Reason the image was called unsuitable',
                              text('p', null, e.unsuitable)));
    } else if (e.status === 'ambiguous') {
      /* the question is withheld rather than removed: it is still worth being able
         to look at what was rejected, just not presented as if it counted */
      var box = document.createElement('div');
      box.appendChild(text('p', 'reviewnote', 'Kevin flagged as ambiguous'));
      box.appendChild(text('p', null,
        'This question was judged wrong, unanswerable or underdetermined in review, '
        + 'so it is excluded from the dataset and from every accuracy table.'));
      el.out.appendChild(card(null, box));

      var fold = document.createElement('details');
      fold.className = 'fold';
      fold.appendChild(text('summary', null, 'Show the flagged question anyway'));
      var inner = document.createElement('div');
      qs.forEach(function (q, k) {
        inner.appendChild(questionCard(q, k, qs.length, isHuman));
      });
      fold.appendChild(inner);
      el.out.appendChild(fold);
    } else {
      qs.forEach(function (q, k) {
        el.out.appendChild(questionCard(q, k, qs.length, isHuman));
      });
    }

    if (e.raw) {
      var fold = document.createElement('details');
      fold.className = 'fold rawfold';
      fold.appendChild(text('summary', null, 'Raw model response'));
      fold.appendChild(text('pre', null, e.raw));
      el.out.appendChild(fold);
    }
  }

  /* The image column sticks below the header, whose height changes when the prompt
     row is hidden or the verdict strip wraps -- so the offset is measured, not a
     hardcoded guess. */
  function syncStickyTop() {
    el.imgcol.style.top = (el.bar.offsetHeight + 12) + 'px';
  }

  function render() {
    var img = images[ii], alias = models[mi].alias, version = versions[vi];

    /* the annotators wrote their questions without a prompt, so the prompt radios
       say nothing about the human row and would only invite a pointless click */
    el.versionrow.hidden = !!models[mi].human;

    Array.prototype.forEach.call(el.versions.children, function (label, k) {
      label.classList.toggle('on', k === vi);
      label.firstChild.checked = k === vi;
    });
    Array.prototype.forEach.call(el.models.children, function (label, k) {
      label.classList.toggle('on', k === mi);
      label.firstChild.checked = k === mi;
    });

    el.photo.src = img.file;
    el.photo.alt = 'image ' + img.id;
    el.imgid.textContent = img.file;
    el.caption.textContent = img.caption || '(no caption on disk)';
    el.counter.textContent = (ii + 1) + ' / ' + images.length;
    el.prev.disabled = ii === 0;
    el.next.disabled = ii === images.length - 1;

    renderStrip(version, alias);
    renderOutput(entry(version, alias, img.id), alias);
    syncStickyTop();
    remember();
  }

  /* ── input ──────────────────────────────────────────────────────────── */

  function step(d) { ii = Math.min(images.length - 1, Math.max(0, ii + d)); render(); }
  function cycle(d) { mi = (mi + d + models.length) % models.length; render(); }
  function flipVersion(d) { vi = (vi + d + versions.length) % versions.length; render(); }

  el.prev.addEventListener('click', function () { step(-1); });
  el.next.addEventListener('click', function () { step(1); });

  document.addEventListener('keydown', function (ev) {
    if (ev.metaKey || ev.ctrlKey || ev.altKey) return;
    var t = ev.target.tagName;
    if (t === 'INPUT' || t === 'TEXTAREA' || t === 'SELECT') return;

    var moves = { ArrowLeft: function () { step(-1); }, ArrowRight: function () { step(1); },
                  ArrowUp: function () { cycle(-1); }, ArrowDown: function () { cycle(1); },
                  Home: function () { ii = 0; render(); },
                  End: function () { ii = images.length - 1; render(); },
                  v: function () { flipVersion(1); },
                  V: function () { flipVersion(1); } };
    if (moves[ev.key]) { ev.preventDefault(); moves[ev.key](); }
  });

  window.addEventListener('resize', syncStickyTop);

  restore();
  buildVersions();
  buildModels();
  buildStrip();
  render();
})();
"""


def main():
    global OUTPUT_DIR
    parser = argparse.ArgumentParser(
        description='Build the static web UI for the generator model exploration.')
    parser.add_argument('--out_dir', default=OUTPUT_DIR,
                        help='where to write index.html and friends')
    parser.add_argument('--models', nargs='+', default=None,
                        choices=[a for a, _ in MODEL_ALIASES],
                        help='only these generated models, for a partially finished '
                             'sweep (default: every model directory present). The human '
                             'row is unaffected; drop it with --no_human.')
    parser.add_argument('--no_human', action='store_true',
                        help='leave out the human-written HumanGen questions')
    args = parser.parse_args()
    OUTPUT_DIR = args.out_dir

    print(f'reading {OUTPUT_DIR}')
    data = build_data(args.models, with_human=not args.no_human)

    assets = {'index.html': INDEX_HTML,
              'style.css':  STYLE_CSS,
              'app.js':     APP_JS,
              'data.js':    'window.EXPLORATION_DATA = '
                            + json.dumps(data, indent=1) + ';\n'}
    for name, content in assets.items():
        path = os.path.join(OUTPUT_DIR, name)
        with open(path, 'w') as f:
            f.write(content)
        print(f'wrote {path}  ({len(content) / 1000:.1f} kB)')

    print(f'\nopen {os.path.join(OUTPUT_DIR, "index.html")}')


if __name__ == '__main__':
    main()
