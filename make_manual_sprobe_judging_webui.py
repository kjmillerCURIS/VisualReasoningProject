#!/usr/bin/env python3
"""
Build a WebUI for manually judging a subset of S-probe (ListVisualObservations) outputs,
blinded to the LLM-judge's judgements.

Open ManualSProbeJudgingWebUI/index.html in Chrome, click "Select Folder" and grant
read/write access to that same folder; judgements are written straight back into
ManualSProbeJudgingWebUI/manual_judgements.json on every click (File System Access API,
the same arrangement as AnnotationWebUIFull).

Sample (drawn once, then frozen in the output directory):
  * 50 questions uniformly at random from the HumanGen pool, 50 from the AIGen pool,
    both without replacement.
  * The two lists are concatenated and shuffled, so position in the UI is independent
    of HumanGen-vs-AIGen.
  * Each question gets one of the 8 frontier VLMs, uniformly at random, and one of that
    VLM's trial indices, uniformly at random. That is the S-probe output to be judged.

A question is eligible if it has a reasoning-path annotation with at least one "Visual: "
step and all 8 VLMs produced a complete, non-ERROR set of S-probe trials for it (so the
VLM draw is uniform over all 8). Pools: 61 HumanGen, 88 AIGen.

Blinding: the folder you hand to the browser holds no question ID, no source
(HumanGen/AIGen), no VLM name, no trial index and no LLM-judge output -- images included,
which are renamed img_000.png and up. The un-blinding map is written OUTSIDE that folder,
to ManualSProbeJudgingKey/sample_key.json. Join on it when you are done.

Run:
    /opt/miniconda3/envs/ai2thor3/bin/python3 make_manual_sprobe_judging_webui.py
        --rebuild        redraw the sample (refuses if judgements exist, unless --force)
        --seed N         sample seed (default 0)
        --open           open index.html in Google Chrome when done
"""

import argparse
import ast
import datetime
import json
import os
import random
import re
import shutil
import subprocess

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
RESULTS_BASE = os.path.join(SCRIPT_DIR, 'UniversalVLMInferenceResults')
ANNOTATIONS  = os.path.join(SCRIPT_DIR, 'AnnotationWebUIFull', 'annotations.json')
JUDGE_SCRIPT = os.path.join(SCRIPT_DIR, 'evaluate_list_obs_attempts.py')
OUT_DIR      = os.path.join(SCRIPT_DIR, 'ManualSProbeJudgingWebUI')
KEY_DIR      = os.path.join(SCRIPT_DIR, 'ManualSProbeJudgingKey')

UI_DATA    = 'ui_data.json'            # in OUT_DIR: blinded
KEY_FILE   = 'sample_key.json'         # in KEY_DIR: the un-blinding map
JUDGE_FILE = 'manual_judgements.json'  # in OUT_DIR: written by the browser

N_PER_SOURCE  = 50
SOURCES       = ['HumanGen', 'AIGen']
VISUAL_PREFIX = 'Visual: '

# The eight frontier VLMs (analyze_reasoning_paths.HEADLINE_MODELS).
VLMS = [
    'qwen.qwen3-vl-235b-a22b',
    'us.anthropic.claude-sonnet-4-5-20250929-v1:0',
    'claude-opus-4-8',
    'gemini-2.5-pro',
    'gemini-3.1-pro-preview',
    'gemini-robotics-er-2-preview',
    'gemini-3.7-flash',
    'gpt-6-astra',
]


def safe_name(model_id):
    return model_id.split('/')[-1].replace(':', '_')


def now():
    return datetime.datetime.now().isoformat(timespec='seconds')


# ── The judge's prompt template ────────────────────────────────────────────────

def judge_prompt_template():
    """The exact f-string returned by evaluate_list_obs_attempts.make_judge_prompt,
    placeholders left in place. Pulled from the source so it cannot drift."""
    src  = open(JUDGE_SCRIPT).read()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == 'make_judge_prompt':
            for sub in ast.walk(node):
                if isinstance(sub, ast.Return) and isinstance(sub.value, ast.JoinedStr):
                    seg = ast.get_source_segment(src, sub.value)
                    m = re.match(r'^[rfbuRFBU]*("""|\'\'\'|"|\')(.*)\1$', seg, re.S)
                    if m:
                        return m.group(2)
    raise SystemExit(f'could not extract the judge prompt template from {JUDGE_SCRIPT}')


# ── Loading ───────────────────────────────────────────────────────────────────

def load_annotations():
    with open(ANNOTATIONS) as f:
        return json.load(f).get('items', {})


def load_list_obs(source, model_id):
    """{example_id: row}; later lines win, matching evaluate_list_obs_attempts.py."""
    path = os.path.join(RESULTS_BASE, source, 'L3-list-obs', 'full_results',
                        f'{safe_name(model_id)}.jsonl')
    rows = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                rows[r['example_id']] = r
    return rows


def complete(row):
    outs = row.get('outputs') or []
    return ('ERROR' not in row and bool(outs)
            and all(isinstance(o, dict) and o.get('text', '').strip() for o in outs))


def visual_count(steps):
    return sum(1 for s in steps if s.get('description', '').startswith(VISUAL_PREFIX))


# ── Sampling ──────────────────────────────────────────────────────────────────

def build(seed):
    ann  = load_annotations()
    lobs = {src: {m: load_list_obs(src, m) for m in VLMS} for src in SOURCES}

    pools = {}
    for src in SOURCES:
        ids = None
        for m in VLMS:
            ok  = {k for k, r in lobs[src][m].items() if complete(r)}
            ids = ok if ids is None else (ids & ok)
        pools[src] = sorted(k for k in ids
                            if visual_count(ann.get(k, {}).get('steps', [])) > 0)
        print(f'{src}: {len(pools[src])} eligible questions')
        if len(pools[src]) < N_PER_SOURCE:
            raise SystemExit(f'{src} pool has fewer than {N_PER_SOURCE} questions')

    rng = random.Random(seed)
    drawn = []
    for src in SOURCES:
        drawn += [(src, q) for q in rng.sample(pools[src], N_PER_SOURCE)]
    rng.shuffle(drawn)

    img_dir = os.path.join(OUT_DIR, 'images')
    if os.path.isdir(img_dir):
        shutil.rmtree(img_dir)
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(KEY_DIR, exist_ok=True)

    items, key = [], []
    for i, (src, qid) in enumerate(drawn):
        vlm   = rng.choice(VLMS)
        row   = lobs[src][vlm][qid]
        trial = rng.randrange(len(row['outputs']))

        img_rel = f'images/img_{i:03d}.png'
        shutil.copy2(row['image_path'], os.path.join(OUT_DIR, img_rel))

        ex      = row['example']
        correct = ex.get('correct_answer')
        options = [{'label': k, 'text': ex['options'][k], 'correct': k == correct}
                   for k in sorted(ex.get('options', {}))]

        steps, v = [], 0
        for s in ann[qid]['steps']:
            desc = s.get('description', '')
            kind = desc.split(':', 1)[0].strip() if ':' in desc else '?'
            text = desc.split(':', 1)[1].strip() if ':' in desc else desc
            step = {'kind': kind, 'text': text,
                    'explicit': s.get('explicit_in_question', ''),
                    'path': s.get('path_type', ''),
                    'vis_index': None}
            if desc.startswith(VISUAL_PREFIX):
                step['vis_index'] = v
                v += 1
            steps.append(step)

        items.append({
            'i': i,
            'image': img_rel,
            'question': ex.get('question', ''),
            'options': options,
            'generator_reasoning': ex.get('reasoning', ''),
            'steps': steps,
            'n_visual': v,
            'sprobe_output': row['outputs'][trial]['text'],
        })
        key.append({'i': i, 'example_id': qid, 'source': src,
                    'vlm': vlm, 'trial': trial, 'n_visual': v})

    with open(os.path.join(OUT_DIR, UI_DATA), 'w') as f:
        json.dump({'seed': seed, 'created': now(),
                   'judge_prompt_template': judge_prompt_template(),
                   'items': items}, f, indent=1)
    with open(os.path.join(KEY_DIR, KEY_FILE), 'w') as f:
        json.dump({'seed': seed, 'created': now(),
                   'note': 'un-blinding map for ManualSProbeJudgingWebUI/ui_data.json; '
                           'do not open while judging',
                   'key': key}, f, indent=1)

    jpath = os.path.join(OUT_DIR, JUDGE_FILE)
    if not os.path.isfile(jpath):
        with open(jpath, 'w') as f:
            json.dump({'seed': seed, 'updated': now(), 'items': {}}, f, indent=1)

    # a key file from an older build must not sit in the folder handed to the browser
    stale = os.path.join(OUT_DIR, KEY_FILE)
    if os.path.isfile(stale):
        os.remove(stale)

    write_ui()
    print(f'built {OUT_DIR} ({len(items)} items, seed {seed})')


# ── UI files ──────────────────────────────────────────────────────────────────

INDEX_HTML = r'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Manual S-probe Judging</title>
<link rel="stylesheet" href="style.css">
</head>
<body>

<!-- ── Setup overlay ─────────────────────────────────────────────────────── -->
<div id="setup-overlay">
  <div id="setup-box">
    <h1>Manual S-probe judging</h1>
    <p>Select the <code>ManualSProbeJudgingWebUI</code> folder to load the sample and to
       save judgements into <code>manual_judgements.json</code>.</p>
    <button id="select-folder-btn">Select Folder</button>
    <p id="setup-error" class="hidden error-msg"></p>
  </div>
</div>

<!-- ── Main app ──────────────────────────────────────────────────────────── -->
<div id="app" class="hidden">

<div id="shelf">
  <span id="shelf-title">Manual S-probe judging</span>
  <span id="progress"></span>
  <span id="save-status">&nbsp;</span>
  <button id="save-btn">Save</button>
</div>

<details id="prompt-box" open>
  <summary>Prompt template given to the LLM judge</summary>
  <p class="note">Exact template from <code>evaluate_list_obs_attempts.py</code>.
     <code>{steps_block}</code> is the numbered list of this question's
     <em>Visual:</em> steps, <code>{observations_text}</code> is the S-probe output
     below, and <code>{n}</code> is the number of visual steps.</p>
  <pre id="prompt-template"></pre>
</details>

<div id="item">

  <div class="row top">
    <div class="pane image-pane">
      <img id="q-image" alt="question image" title="click to open full size">
    </div>
    <div class="pane">
      <h3>Question</h3>
      <div id="q-text"></div>
      <ul id="q-options"></ul>
      <details id="gen-reasoning-box">
        <summary>Generator reasoning</summary>
        <div id="gen-reasoning"></div>
      </details>
    </div>
  </div>

  <div class="row bottom">
    <div class="pane">
      <h3>Annotated reasoning path</h3>
      <p class="note">For each <em>Visual:</em> step: does the S-probe output mention or
         attempt it? Getting it wrong still counts as an attempt; never engaging with it
         does not.</p>
      <div id="steps"></div>
    </div>
    <div class="pane">
      <h3>S-probe output</h3>
      <pre id="sprobe"></pre>
    </div>
  </div>

</div>

<div id="action-bar">
  <button id="prev-btn">&larr; Prev</button>
  <span id="nav-pos"></span>
  <button id="unjudged-btn">Next unjudged</button>
  <button id="next-btn">Next &rarr;</button>
</div>

</div><!-- /app -->

<script src="app.js"></script>
</body>
</html>
'''

STYLE_CSS = r''':root {
  --ink:        #1c1d21;
  --ink-soft:   #5c5f69;
  --line:       #d8d9de;
  --bg:         #f4f4f2;
  --card:       #ffffff;
  --accent:     #2f5d8a;
  --yes:        #2d6a4f;
  --no:         #9c3024;
  --vis-bg:     #eef3f8;
  --vis-edge:   #2f5d8a;
  --knw-bg:     #f3f0ea;
  --knw-edge:   #a08a5b;
}
* { box-sizing: border-box; }
body {
  margin: 0; padding: 0 20px 90px;
  font: 15px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
  color: var(--ink); background: var(--bg);
}
.hidden { display: none !important; }
h3 { margin: 0 0 8px; font-size: 13px; letter-spacing: .07em; text-transform: uppercase;
     color: var(--ink-soft); font-weight: 600; }
code { font-size: .92em; background: #eceef1; padding: 1px 4px; border-radius: 3px; }
.note { margin: 0 0 10px; font-size: 13px; color: var(--ink-soft); }

/* setup overlay */
#setup-overlay {
  position: fixed; inset: 0; z-index: 50; background: var(--bg);
  display: flex; align-items: center; justify-content: center;
}
#setup-box {
  background: var(--card); border: 1px solid var(--line); border-radius: 8px;
  padding: 28px 32px; max-width: 520px; text-align: center;
}
#setup-box h1 { margin: 0 0 10px; font-size: 20px; }
#setup-box p { color: var(--ink-soft); font-size: 14px; }
#select-folder-btn {
  font: inherit; font-size: 15px; margin-top: 8px; padding: 8px 20px; cursor: pointer;
  background: var(--accent); color: #fff; border: none; border-radius: 5px;
}
.error-msg { color: var(--no); font-weight: 600; }

/* shelf */
#shelf {
  position: sticky; top: 0; z-index: 20; display: flex; align-items: baseline; gap: 18px;
  margin: 0 -20px 14px; padding: 10px 20px;
  background: var(--card); border-bottom: 1px solid var(--line);
}
#shelf-title { font-weight: 600; }
#progress { font-size: 13px; color: var(--ink-soft); font-variant-numeric: tabular-nums; }
#save-status { margin-left: auto; font-size: 12px; color: var(--ink-soft);
               font-variant-numeric: tabular-nums; }
#save-status.err { color: var(--no); font-weight: 600; }
#save-btn {
  font: inherit; font-size: 13px; padding: 3px 12px; cursor: pointer;
  background: var(--card); color: var(--ink);
  border: 1px solid var(--line); border-radius: 5px;
}
#save-btn:hover { border-color: var(--accent); color: var(--accent); }

/* prompt template */
#prompt-box {
  background: var(--card); border: 1px solid var(--line); border-radius: 6px;
  padding: 10px 14px; margin-bottom: 16px;
}
#prompt-box > summary { cursor: pointer; font-weight: 600; font-size: 14px; }
#prompt-template {
  margin: 0; max-height: 300px; overflow: auto; white-space: pre-wrap;
  font: 12px/1.45 ui-monospace, SFMono-Regular, Menlo, monospace;
  background: #fbfbfa; border: 1px solid var(--line); border-radius: 4px; padding: 10px;
}

/* layout */
.row { display: flex; gap: 16px; align-items: stretch; margin-bottom: 16px; }
.row.top .image-pane { flex: 0 0 38%; }
.row.bottom > .pane { flex: 1 1 50%; min-width: 0; }
.row.top > .pane:last-child { flex: 1 1 auto; min-width: 0; }
.pane {
  background: var(--card); border: 1px solid var(--line); border-radius: 6px; padding: 14px;
}
.image-pane { display: flex; align-items: flex-start; justify-content: center; }
#q-image { max-width: 100%; max-height: 420px; border-radius: 4px; cursor: zoom-in; }

#q-text { font-size: 16px; margin-bottom: 10px; }
#q-options { margin: 0 0 12px; padding-left: 0; list-style: none; }
#q-options li { padding: 3px 0; }
#q-options .lbl { font-weight: 600; margin-right: 6px; }
#q-options .tag { margin-left: 8px; font-size: 11px; letter-spacing: .06em;
                  text-transform: uppercase; color: var(--yes); }

#gen-reasoning-box > summary { cursor: pointer; font-size: 13px; color: var(--accent); }
#gen-reasoning { margin-top: 8px; font-size: 14px; color: var(--ink-soft); }

/* steps */
.step {
  border-left: 3px solid var(--line); background: #fafafa;
  padding: 9px 11px; margin-bottom: 9px; border-radius: 0 4px 4px 0;
}
.step.vis { border-left-color: var(--vis-edge); background: var(--vis-bg); }
.step.knw { border-left-color: var(--knw-edge); background: var(--knw-bg); }
.step-head { font-size: 11px; letter-spacing: .06em; text-transform: uppercase;
             color: var(--ink-soft); margin-bottom: 4px; }
.step-head .kind { font-weight: 700; color: var(--ink); }
.step-text { font-size: 14px; }
.radios { margin-top: 8px; display: flex; gap: 14px; font-size: 13px; }
.radios label { cursor: pointer; display: inline-flex; align-items: center; gap: 4px; }
.radios label.on-yes { color: var(--yes); font-weight: 700; }
.radios label.on-no  { color: var(--no);  font-weight: 700; }

#sprobe {
  margin: 0; white-space: pre-wrap; font: 13px/1.5 ui-monospace, SFMono-Regular, Menlo, monospace;
  max-height: 560px; overflow: auto;
}

/* action bar */
#action-bar {
  position: fixed; left: 0; right: 0; bottom: 0; z-index: 20;
  display: flex; align-items: center; justify-content: center; gap: 16px;
  padding: 10px; background: var(--card); border-top: 1px solid var(--line);
}
#action-bar button {
  font: inherit; font-size: 14px; padding: 6px 14px; cursor: pointer;
  background: var(--card); color: var(--ink);
  border: 1px solid var(--line); border-radius: 5px;
}
#action-bar button:hover:not(:disabled) { border-color: var(--accent); color: var(--accent); }
#action-bar button:disabled { opacity: .4; cursor: default; }
#nav-pos { font-size: 13px; color: var(--ink-soft); font-variant-numeric: tabular-nums;
           min-width: 150px; text-align: center; }
#nav-pos .done { color: var(--yes); font-weight: 600; }

@media (max-width: 1000px) {
  .row { flex-wrap: wrap; }
  .row.top .image-pane, .row.bottom > .pane { flex: 1 1 100%; }
}
'''

APP_JS = r'''"use strict";

// Judgements are written straight into the folder you pick, with the File System Access
// API -- so this page works opened as a file://, with no server. Chrome only.

let dirHandle  = null;
let imgDirHandle = null;
let data       = null;                 // ui_data.json
let judgements = { items: {} };        // manual_judgements.json
let idx        = 0;
let saveTimer  = null;
let imgUrl     = null;                 // blob URL of the image on screen

const $ = id => document.getElementById(id);

// ── Folder selection ──────────────────────────────────────────────────────────
$('select-folder-btn').addEventListener('click', async () => {
  if (!window.showDirectoryPicker) {
    setupError('This browser has no File System Access API — use Google Chrome.');
    return;
  }
  try {
    dirHandle = await window.showDirectoryPicker({ mode: 'readwrite' });
    await init();
  } catch (e) {
    if (e.name !== 'AbortError') setupError('Could not open folder: ' + e.message);
  }
});

function setupError(msg) {
  $('setup-error').textContent = msg;
  $('setup-error').classList.remove('hidden');
}

async function readJson(name) {
  const f = await (await dirHandle.getFileHandle(name)).getFile();
  return JSON.parse(await f.text());
}

// ── Init ──────────────────────────────────────────────────────────────────────
async function init() {
  try {
    data = await readJson('ui_data.json');
  } catch (e) {
    setupError('Could not load ui_data.json — is this the ManualSProbeJudgingWebUI '
               + 'folder? (' + e.message + ')');
    return;
  }
  try {
    imgDirHandle = await dirHandle.getDirectoryHandle('images');
  } catch (e) {
    setupError('Could not find the images/ subdirectory: ' + e.message);
    return;
  }
  try {
    judgements = await readJson('manual_judgements.json');
  } catch {
    judgements = {};
  }
  if (!judgements.items) judgements.items = {};
  judgements.seed = data.seed;

  $('setup-overlay').classList.add('hidden');
  $('app').classList.remove('hidden');
  $('prompt-template').textContent = data.judge_prompt_template;

  // ?i=N (1-based) opens that item; otherwise start at the first unjudged one
  const want = parseInt(new URLSearchParams(location.search).get('i'), 10);
  if (want >= 1 && want <= data.items.length) {
    idx = want - 1;
  } else {
    const firstOpen = data.items.findIndex(it => !isDone(it));
    idx = firstOpen >= 0 ? firstOpen : 0;
  }
  await render();

  document.addEventListener('keydown', async e => {
    if (e.target.tagName === 'TEXTAREA' || e.target.tagName === 'INPUT') return;
    if (e.key === 'ArrowLeft')  { e.preventDefault(); await go(idx - 1); }
    if (e.key === 'ArrowRight') { e.preventDefault(); await go(idx + 1); }
  });
  $('prev-btn').onclick = () => go(idx - 1);
  $('next-btn').onclick = () => go(idx + 1);
  $('save-btn').onclick = () => save(0);
  $('unjudged-btn').onclick = async () => {
    const n = data.items.length;
    for (let k = 1; k <= n; k++) {
      const j = (idx + k) % n;
      if (!isDone(data.items[j])) { await go(j); return; }
    }
    setStatus('all items judged');
  };
}

// ── Judgement state ───────────────────────────────────────────────────────────
function answersFor(item) {
  const rec = judgements.items[String(item.i)];
  const a = (rec && Array.isArray(rec.answers)) ? rec.answers.slice() : [];
  while (a.length < item.n_visual) a.push('blank');
  return a.slice(0, item.n_visual);
}

function isDone(item) {
  return answersFor(item).every(v => v === 'yes' || v === 'no');
}

function setAnswer(item, v, value) {
  const a = answersFor(item);
  a[v] = value;
  judgements.items[String(item.i)] = { answers: a, updated: new Date().toISOString() };
  updateProgress();
  save();
}

// ── Save ──────────────────────────────────────────────────────────────────────
function save(delay = 150) {
  clearTimeout(saveTimer);
  saveTimer = setTimeout(async () => {
    if (!dirHandle) return;
    try {
      judgements.updated = new Date().toISOString();
      const fh = await dirHandle.getFileHandle('manual_judgements.json', { create: true });
      const w  = await fh.createWritable();
      await w.write(JSON.stringify(judgements, null, 1));
      await w.close();
      setStatus('saved ' + new Date().toLocaleTimeString());
    } catch (e) {
      setStatus('NOT SAVED: ' + e.message, true);
      console.error('Save failed:', e);
    }
  }, delay);
}

function setStatus(msg, err) {
  const el = $('save-status');
  el.textContent = msg;
  el.classList.toggle('err', !!err);
}

// ── Render ────────────────────────────────────────────────────────────────────
async function go(j) {
  if (j < 0 || j >= data.items.length) return;
  idx = j;
  await render();
  window.scrollTo({ top: 0 });
}

function updateProgress() {
  const done = data.items.filter(isDone).length;
  $('progress').textContent = `${done} / ${data.items.length} judged`;
  const cur = isDone(data.items[idx]) ? ' <span class="done">&#10003;</span>' : '';
  $('nav-pos').innerHTML = `item ${idx + 1} of ${data.items.length}${cur}`;
}

async function render() {
  const it = data.items[idx];

  const base = it.image.split('/').pop();
  try {
    const f   = await (await imgDirHandle.getFileHandle(base)).getFile();
    const url = URL.createObjectURL(f);
    if (imgUrl) URL.revokeObjectURL(imgUrl);
    imgUrl = url;
    $('q-image').src = url;
  } catch (e) {
    $('q-image').removeAttribute('src');
    console.error('Could not load ' + base, e);
  }
  $('q-image').onclick = () => { if (imgUrl) window.open(imgUrl, '_blank'); };

  $('q-text').textContent = it.question;

  const ul = $('q-options');
  ul.innerHTML = '';
  it.options.forEach(o => {
    const li = document.createElement('li');
    li.innerHTML = `<span class="lbl">${o.label}.</span>`;
    li.appendChild(document.createTextNode(o.text));
    if (o.correct) {
      const t = document.createElement('span');
      t.className = 'tag';
      t.textContent = 'correct';
      li.appendChild(t);
    }
    ul.appendChild(li);
  });

  $('gen-reasoning').textContent = it.generator_reasoning;
  $('gen-reasoning-box').open = false;
  $('sprobe').textContent = it.sprobe_output;

  const box = $('steps');
  box.innerHTML = '';
  const answers = answersFor(it);
  it.steps.forEach((s, si) => {
    const div  = document.createElement('div');
    const kind = (s.kind || '').toLowerCase();
    div.className = 'step' + (kind === 'visual' ? ' vis' : kind === 'knowledge' ? ' knw' : '');

    const head = document.createElement('div');
    head.className = 'step-head';
    const bits = [`<span class="kind">${s.kind}</span>`];
    if (s.path)     bits.push(s.path.replace('_', ' ').toLowerCase());
    if (s.explicit) bits.push('explicit: ' + s.explicit.replace('_', ' ').toLowerCase());
    head.innerHTML = `step ${si + 1} &middot; ` + bits.join(' &middot; ');
    div.appendChild(head);

    const txt = document.createElement('div');
    txt.className = 'step-text';
    txt.textContent = s.text;
    div.appendChild(txt);

    if (s.vis_index !== null && s.vis_index !== undefined) {
      const v = s.vis_index;
      const radios = document.createElement('div');
      radios.className = 'radios';
      ['Yes', 'No', 'Blank'].forEach(opt => {
        const value = opt.toLowerCase();
        const label = document.createElement('label');
        const input = document.createElement('input');
        input.type    = 'radio';
        input.name    = `item${it.i}_v${v}`;
        input.value   = value;
        input.checked = answers[v] === value;
        input.onchange = () => {
          setAnswer(it, v, value);
          [...radios.children].forEach(l => l.className = '');
          label.className = value === 'yes' ? 'on-yes' : value === 'no' ? 'on-no' : '';
        };
        label.appendChild(input);
        label.appendChild(document.createTextNode(opt));
        if (answers[v] === value && value !== 'blank') {
          label.className = value === 'yes' ? 'on-yes' : 'on-no';
        }
        radios.appendChild(label);
      });
      div.appendChild(radios);
    }
    box.appendChild(div);
  });

  $('prev-btn').disabled = idx === 0;
  $('next-btn').disabled = idx === data.items.length - 1;
  updateProgress();
}
'''


def write_ui():
    os.makedirs(OUT_DIR, exist_ok=True)
    for name, text in (('index.html', INDEX_HTML),
                       ('style.css',  STYLE_CSS),
                       ('app.js',     APP_JS)):
        with open(os.path.join(OUT_DIR, name), 'w') as f:
            f.write(text)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--rebuild', action='store_true', help='redraw the sample')
    ap.add_argument('--force', action='store_true',
                    help='allow --rebuild to discard existing judgements')
    ap.add_argument('--open', action='store_true',
                    help='open index.html in Google Chrome when done')
    args = ap.parse_args()

    # an earlier layout kept the key file inside OUT_DIR; it must not sit in the folder
    # handed to the browser
    stale = os.path.join(OUT_DIR, KEY_FILE)
    if os.path.isfile(stale):
        os.makedirs(KEY_DIR, exist_ok=True)
        os.replace(stale, os.path.join(KEY_DIR, KEY_FILE))
        print(f'moved {KEY_FILE} out of the judging folder -> {KEY_DIR}')

    index  = os.path.join(OUT_DIR, 'index.html')
    have   = os.path.isfile(os.path.join(OUT_DIR, UI_DATA))
    jpath  = os.path.join(OUT_DIR, JUDGE_FILE)
    judged = 0
    if os.path.isfile(jpath):
        with open(jpath) as f:
            judged = len(json.load(f).get('items', {}))

    if args.rebuild and judged and not args.force:
        raise SystemExit(f'{jpath} already holds {judged} judged item(s); '
                         're-run with --force to redraw and orphan them')

    if args.rebuild or not have:
        build(args.seed)
    else:
        write_ui()   # keep the UI files in sync with this script; sample untouched
        print(f'using the existing sample in {OUT_DIR} ({judged} item(s) judged so far)\n'
              f'  --rebuild to redraw it')

    print(f'\nopen in Chrome:  {index}\n'
          f'  then "Select Folder" -> {OUT_DIR} -> Allow (read/write)\n'
          f'judgements:      {jpath}\n'
          f'un-blinding map: {os.path.join(KEY_DIR, KEY_FILE)}')

    if args.open:
        subprocess.run(['open', '-a', 'Google Chrome', index], check=False)


if __name__ == '__main__':
    main()
