#!/usr/bin/env python3
"""
make_exploration_filter_webui.py

Builds a blind review UI for every question in AIGeneratorModelExploration, so each one
can be marked ambiguous and/or have its correct answer reassigned.

BLIND AND POOLED
    All three prompt versions and all eight generating models are thrown into one pile
    and shuffled into a fixed, deterministic order (SHUFFLE_SEED). The page never shows
    which model or which prompt wrote a question -- only the image, the question, the two
    options and which one is currently marked correct. The generator's reasoning is
    present but collapsed, since reading it first would anchor the judgement.

WHAT IT WRITES
    AIGeneratorModelExploration/filter.json, rewritten on every checkbox and radio
    click, keyed by l3_id:

        {"AIGenModelExploration-L3-000010420-astra-v1-0": {"ambiguous": true},
         "AIGenModelExploration-L3-000112571-qwen-v2-0":  {"new_answer": "B"},
         ...}

    A question with no marks is absent from the file entirely, so un-checking a box or
    putting an answer back removes it again -- the file always states the current
    verdict rather than accumulating history.

    Writing happens through the File System Access API (Chrome/Edge), the same mechanism
    the L1/L2 review UI uses: you pick the AIGeneratorModelExploration folder once per
    session and the page writes into it directly. Any existing filter.json is loaded on
    pick, so a session can be resumed.

NOT REVIEWABLE
    Two opus4.8 v2 questions offer three options and so cannot have an A/B answer
    reassigned. They are still shown and can still be marked ambiguous; the answer radios
    are disabled with a note.

Run:
    /opt/miniconda3/envs/ai2thor3/bin/python3 make_exploration_filter_webui.py
    then open AIGeneratorModelExploration/filter.html in Chrome or Edge
"""

import os, re, sys, json, random, argparse

from data_utils import AIGEN_EXPLORATION_VERSION_DIRS
from generate_aigen_model_exploration import OUTPUT_DIR, QNUM

SHUFFLE_SEED = 20261108      # fixed, so the order is the same every rebuild
OUT_PATTERN  = re.compile(r'^(\d+)-(\d+)-output\.json$')


def collect_questions():
    """Every suitable question across all versions and models, as flat review items.

    Reads the raw files rather than going through load_AIGenModelExploration, because
    the review has to show what is actually on disk -- including the odd malformed one
    the loader would repair or drop.
    """
    items = []
    for version, vdir in sorted(AIGEN_EXPLORATION_VERSION_DIRS.items()):
        base = os.path.join(OUTPUT_DIR, vdir)
        if not os.path.isdir(base):
            continue
        for model in sorted(os.listdir(base)):
            mdir = os.path.join(base, model)
            if not os.path.isdir(mdir):
                continue
            for fname in sorted(os.listdir(mdir)):
                m = OUT_PATTERN.match(fname)
                if not m or int(m.group(2)) != QNUM:
                    continue
                image_id = m.group(1)
                with open(os.path.join(mdir, fname)) as f:
                    q = json.load(f)
                if 'unsuitable' in q:
                    continue            # nothing to judge

                options = q.get('options') or {}
                letters = sorted(k for k in options if len(k) == 1 and k.isalpha())
                items.append({
                    'id':       f'AIGenModelExploration-L3-{image_id}-{model}-{version}-{QNUM}',
                    'image':    f'images/{image_id}.png',
                    'question': q.get('question', ''),
                    'letters':  letters,
                    'options':  {k: options[k] for k in letters},
                    'correct':  q.get('correct_answer'),
                    'reasoning': q.get('reasoning', ''),
                    # two-option questions are the only ones whose answer can be
                    # reassigned; the rest are shown but their radios are disabled
                    'reassignable': letters == ['A', 'B'] and q.get('correct_answer') in ('A', 'B'),
                })

    rng = random.Random(SHUFFLE_SEED)
    rng.shuffle(items)
    return items


FILTER_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Question Review</title>
<link rel="stylesheet" href="filter_style.css">
</head>
<body>
<header class="bar">
  <div class="row">
    <h1>Question review</h1>
    <span class="meta" id="meta"></span>
    <span class="spacer"></span>
    <button id="pick" class="primary">Choose folder to save into</button>
    <span class="status" id="status">not saving yet</span>
  </div>
  <div class="row">
    <div class="nav">
      <button id="prev" title="Previous (left arrow)">&#8592;</button>
      <span class="counter" id="counter">&nbsp;</span>
      <button id="next" title="Next (right arrow)">&#8594;</button>
    </div>
    <button id="unrev">Jump to first unreviewed</button>
    <span class="tally" id="tally"></span>
  </div>
  <div class="progress"><div id="bar"></div></div>
</header>

<main>
  <section class="imgcol">
    <div class="frame"><img id="photo" alt=""></div>
  </section>

  <section class="outcol">
    <section class="card">
      <h2>Question</h2>
      <p class="question" id="question"></p>
    </section>

    <section class="card">
      <h2>Which answer is correct?</h2>
      <div class="opts" id="opts"></div>
      <p class="note" id="optnote"></p>
    </section>

    <section class="card flagcard">
      <label class="flag">
        <input type="checkbox" id="ambiguous">
        <span>Mark as <strong>ambiguous</strong> &#8212; wrong, unanswerable, or genuinely
          underdetermined <span class="kbd-hint">(<kbd>a</kbd>)</span></span>
      </label>
    </section>

    <details class="fold">
      <summary>Generator's reasoning <span class="hint">(collapsed on purpose &#8212;
        it can anchor your judgement)</span></summary>
      <p id="reasoning"></p>
    </details>
  </section>
</main>

<footer>
  <span><kbd>&#8592;</kbd> <kbd>&#8594;</kbd> move</span>
  <span><kbd>a</kbd> ambiguous</span>
  <span><kbd>1</kbd> / <kbd>2</kbd> set correct answer</span>
</footer>

<script src="filter_questions.js"></script>
<script src="filter_app.js"></script>
</body>
</html>
"""


FILTER_CSS = """/* Review tool: the image and the question are the content, everything else is
   chrome. Verdict colours only on the verdict controls. */

:root {
  --bg:#f6f7f9; --panel:#fff; --ink:#191d23; --muted:#5c6873;
  --line:#d9dfe5; --line-soft:#e8ecf0;
  --accent:#15697a; --accent-ink:#fff;
  --ok:#1c7350; --ok-bg:#e8f4ee;
  --warn:#8a5000; --warn-bg:#fbf0dd;
  --no:#98393c;
  --shadow:0 1px 2px rgba(20,30,40,.07), 0 6px 18px rgba(20,30,40,.05);
  --radius:7px;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg:#13171b; --panel:#1b2126; --ink:#e6eaee; --muted:#94a0aa;
    --line:#2b333a; --line-soft:#242b31;
    --accent:#4ea7ba; --accent-ink:#0d1316;
    --ok:#68c39a; --ok-bg:#16302a;
    --warn:#e0b36a; --warn-bg:#30271a;
    --no:#e39a9c; --shadow:0 1px 2px rgba(0,0,0,.4);
  }
}
:root[data-theme="dark"] {
  --bg:#13171b; --panel:#1b2126; --ink:#e6eaee; --muted:#94a0aa;
  --line:#2b333a; --line-soft:#242b31; --accent:#4ea7ba; --accent-ink:#0d1316;
  --ok:#68c39a; --ok-bg:#16302a; --warn:#e0b36a; --warn-bg:#30271a;
  --no:#e39a9c; --shadow:0 1px 2px rgba(0,0,0,.4);
}

* { box-sizing:border-box; }
body {
  margin:0; background:var(--bg); color:var(--ink);
  font:14px/1.55 ui-sans-serif,-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
  -webkit-font-smoothing:antialiased;
}

.bar {
  position:sticky; top:0; z-index:10; background:var(--panel);
  border-bottom:1px solid var(--line); padding:11px 16px 0;
  display:flex; flex-direction:column; gap:9px;
}
.row { display:flex; align-items:center; gap:10px; flex-wrap:wrap; }
.spacer { flex:1; }
h1 { margin:0; font-size:15px; font-weight:650; letter-spacing:-.1px; }
.meta,.tally { color:var(--muted); font-size:12px; font-variant-numeric:tabular-nums; }

button {
  border:1px solid var(--line); border-radius:5px; background:var(--panel);
  color:var(--ink); font:inherit; font-size:12.5px; padding:4px 10px; cursor:pointer;
}
button:hover { border-color:var(--accent); color:var(--accent); }
button:disabled { opacity:.35; cursor:default; }
button.primary { background:var(--accent); border-color:var(--accent); color:var(--accent-ink); font-weight:600; }
button.primary:hover { opacity:.9; color:var(--accent-ink); }

.status { font-size:12px; color:var(--no); }
.status.on { color:var(--ok); }

.nav { display:flex; align-items:center; gap:4px; }
.nav button { width:27px; height:25px; padding:0; }
.counter { min-width:86px; text-align:center; font-size:12.5px; color:var(--muted);
           font-variant-numeric:tabular-nums; }

.progress { height:3px; background:var(--line-soft); margin:0 -16px; }
#bar { height:3px; width:0; background:var(--accent); transition:width .15s; }

main {
  display:grid; grid-template-columns:minmax(300px,46%) 1fr; gap:18px;
  align-items:start; padding:18px 16px 30px; max-width:1500px;
}
.imgcol { position:sticky; top:132px; }
.frame {
  background:var(--panel); border:1px solid var(--line); border-radius:var(--radius);
  box-shadow:var(--shadow); padding:7px; display:flex; justify-content:center;
}
#photo { display:block; max-width:100%; max-height:70vh; border-radius:3px; object-fit:contain; }

.outcol { display:flex; flex-direction:column; gap:11px; min-width:0; }
.card {
  background:var(--panel); border:1px solid var(--line); border-radius:var(--radius);
  box-shadow:var(--shadow); padding:11px 14px 13px;
}
.card h2 {
  margin:0 0 7px; color:var(--muted); font-size:10.5px; font-weight:650;
  letter-spacing:.09em; text-transform:uppercase;
}
.question { margin:0; font-size:17px; line-height:1.45; font-weight:500; }

.opts { display:flex; flex-direction:column; gap:7px; }
.opt {
  display:grid; grid-template-columns:auto auto 1fr; gap:10px; align-items:baseline;
  border:1px solid var(--line-soft); border-left-width:3px; border-radius:5px;
  padding:9px 11px; cursor:pointer;
}
.opt:hover { border-color:var(--accent); }
.opt.chosen { border-left-color:var(--ok); background:var(--ok-bg); }
.opt.changed.chosen { border-left-color:var(--warn); background:var(--warn-bg); }
.opt input { margin:0; }
.opt .tag { font-size:10.5px; font-weight:700; letter-spacing:.06em; text-transform:uppercase;
            white-space:nowrap; color:var(--muted); }
.opt.chosen .tag { color:var(--ok); }
.opt.changed.chosen .tag { color:var(--warn); }
.note { margin:8px 0 0; font-size:12px; color:var(--warn); }

.flagcard { padding:11px 14px; }
.flag { display:flex; align-items:flex-start; gap:9px; cursor:pointer; line-height:1.45; }
.flag input { margin-top:3px; }
.kbd-hint { color:var(--muted); }

.fold {
  background:var(--panel); border:1px solid var(--line); border-radius:var(--radius);
  padding:8px 12px; font-size:13px;
}
.fold summary { cursor:pointer; color:var(--muted); font-weight:600; }
.fold p { margin:9px 0 2px; line-height:1.6; }
.hint { font-weight:400; }

footer { display:flex; gap:16px; padding:8px 16px 22px; color:var(--muted); font-size:11.5px; }
kbd { border:1px solid var(--line); border-bottom-width:2px; border-radius:4px;
      padding:0 4px; font:inherit; font-size:11px; background:var(--panel); }

@media (max-width:900px) {
  main { grid-template-columns:1fr; }
  .imgcol { position:static; }
  #photo { max-height:45vh; }
}
"""


FILTER_JS = """/* Blind question review. State lives in `marks`, which is exactly what gets
   written to filter.json: a question with no verdict has no entry at all. */

(function () {
  'use strict';

  var Q = window.FILTER_QUESTIONS;
  var el = {};
  ['meta','pick','status','prev','next','counter','unrev','tally','bar',
   'photo','question','opts','optnote','ambiguous','reasoning'
  ].forEach(function (k) { el[k] = document.getElementById(k); });

  var i = 0;
  var marks = {};          // id -> {ambiguous?:true, new_answer?:'A'|'B'}
  var dirHandle = null, fileHandle = null;
  var writeQueued = false, writing = false;

  /* ── persistence ──────────────────────────────────────────────────────
     The File System Access API lets the page write into a folder the user
     picks. Without it (or before picking) the review still works, it just
     cannot save -- which the status line says plainly rather than failing
     silently. */

  function supported() { return typeof window.showDirectoryPicker === 'function'; }

  async function pickFolder() {
    if (!supported()) {
      setStatus('this browser cannot save \\u2014 use Chrome or Edge', false);
      return;
    }
    try {
      dirHandle = await window.showDirectoryPicker({ mode: 'readwrite' });
      fileHandle = await dirHandle.getFileHandle('filter.json', { create: true });

      var existing = await fileHandle.getFile();
      var text = (await existing.text()).trim();
      if (text) {
        try {
          marks = JSON.parse(text);
          setStatus('saving to filter.json \\u2014 ' + Object.keys(marks).length +
                    ' marks loaded', true);
        } catch (e) {
          setStatus('filter.json exists but is not valid JSON \\u2014 not saving', false);
          fileHandle = null; return;
        }
      } else {
        setStatus('saving to filter.json', true);
      }
      el.pick.textContent = 'Folder chosen';
      render();
    } catch (e) {
      /* the user dismissed the picker, or denied permission */
      if (e && e.name !== 'AbortError') setStatus('could not open folder: ' + e.message, false);
    }
  }

  function setStatus(msg, ok) {
    el.status.textContent = msg;
    el.status.className = 'status' + (ok ? ' on' : '');
  }

  /* Coalesced writes: clicking quickly through questions should not queue up a
     write per keystroke, and two writes must never overlap. */
  async function save() {
    if (!fileHandle) return;
    if (writing) { writeQueued = true; return; }
    writing = true;
    try {
      var w = await fileHandle.createWritable();
      await w.write(JSON.stringify(marks, null, 1) + '\\n');
      await w.close();
    } catch (e) {
      setStatus('write failed: ' + e.message, false);
    }
    writing = false;
    if (writeQueued) { writeQueued = false; await save(); }
  }

  /* ── marks ────────────────────────────────────────────────────────────── */

  function markOf(id) { return marks[id] || {}; }

  function setMark(id, key, value) {
    var m = Object.assign({}, marks[id]);
    if (value === null || value === undefined || value === false) delete m[key];
    else m[key] = value;
    if (Object.keys(m).length) marks[id] = m;
    else delete marks[id];          // no verdict -> no entry
    save();
  }

  function reviewed(q) {
    var m = markOf(q.id);
    return m.ambiguous === true || typeof m.new_answer === 'string';
  }

  /* ── render ───────────────────────────────────────────────────────────── */

  function text(tag, cls, s) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    n.textContent = s;
    return n;
  }

  function renderOptions(q) {
    el.opts.textContent = '';
    var m = markOf(q.id);
    var chosen = m.new_answer || q.correct;

    q.letters.forEach(function (L, k) {
      var row = document.createElement('label');
      row.className = 'opt' + (L === chosen ? ' chosen' : '') +
                      (m.new_answer && L === chosen ? ' changed' : '');

      var radio = document.createElement('input');
      radio.type = 'radio';
      radio.name = 'answer';
      radio.checked = L === chosen;
      radio.disabled = !q.reassignable;
      radio.addEventListener('change', function () { chooseAnswer(L); });

      row.appendChild(radio);
      row.appendChild(text('span', 'tag', 'option ' + L + (k === 0 ? '' : '')));
      row.appendChild(text('span', null, q.options[L]));
      el.opts.appendChild(row);
    });

    el.optnote.textContent = q.reassignable ? ''
      : 'This question has ' + q.letters.length + ' options, so its answer cannot be '
        + 'reassigned here. You can still mark it ambiguous.';
  }

  function chooseAnswer(L) {
    var q = Q[i];
    if (!q.reassignable) return;
    /* back to the generator's own answer means there is no reassignment at all */
    setMark(q.id, 'new_answer', L === q.correct ? null : L);
    render();
  }

  function toggleAmbiguous() {
    var q = Q[i];
    setMark(q.id, 'ambiguous', !markOf(q.id).ambiguous ? true : null);
    render();
  }

  function render() {
    var q = Q[i];

    el.photo.src = q.image;
    el.photo.alt = 'question image';
    el.question.textContent = q.question;
    el.reasoning.textContent = q.reasoning || '(none recorded)';
    renderOptions(q);
    el.ambiguous.checked = markOf(q.id).ambiguous === true;

    el.counter.textContent = (i + 1) + ' / ' + Q.length;
    el.prev.disabled = i === 0;
    el.next.disabled = i === Q.length - 1;
    el.bar.style.width = (100 * (i + 1) / Q.length) + '%';

    var amb = 0, flip = 0, done = 0;
    Q.forEach(function (x) {
      var m = markOf(x.id);
      if (m.ambiguous) amb++;
      if (m.new_answer) flip++;
      if (reviewed(x)) done++;
    });
    el.tally.textContent = amb + ' ambiguous \\u00b7 ' + flip + ' reassigned \\u00b7 '
                         + done + ' marked';
    el.meta.textContent = Q.length + ' questions, blind and shuffled';
  }

  /* ── navigation ───────────────────────────────────────────────────────── */

  function go(n) { i = Math.min(Q.length - 1, Math.max(0, n)); render(); }

  el.prev.addEventListener('click', function () { go(i - 1); });
  el.next.addEventListener('click', function () { go(i + 1); });
  el.pick.addEventListener('click', pickFolder);
  el.ambiguous.addEventListener('change', toggleAmbiguous);
  el.unrev.addEventListener('click', function () {
    for (var k = 0; k < Q.length; k++) {
      var j = (i + 1 + k) % Q.length;
      if (!reviewed(Q[j])) { go(j); return; }
    }
    setStatus('every question has a mark', true);
  });

  document.addEventListener('keydown', function (ev) {
    if (ev.metaKey || ev.ctrlKey || ev.altKey) return;
    var t = ev.target.tagName;
    if (t === 'INPUT' || t === 'TEXTAREA' || t === 'SELECT') {
      if (ev.key !== 'ArrowLeft' && ev.key !== 'ArrowRight') return;
    }
    var q = Q[i];
    var acts = {
      ArrowLeft:  function () { go(i - 1); },
      ArrowRight: function () { go(i + 1); },
      a: toggleAmbiguous, A: toggleAmbiguous,
      1: function () { if (q.letters[0]) chooseAnswer(q.letters[0]); },
      2: function () { if (q.letters[1]) chooseAnswer(q.letters[1]); }
    };
    if (acts[ev.key]) { ev.preventDefault(); acts[ev.key](); }
  });

  if (!supported()) setStatus('this browser cannot save \\u2014 use Chrome or Edge', false);
  render();
})();
"""


def main():
    parser = argparse.ArgumentParser(
        description='Build the blind question-review UI for AIGeneratorModelExploration.')
    parser.add_argument('--out_dir', default=OUTPUT_DIR)
    args = parser.parse_args()

    items = collect_questions()
    if not items:
        sys.exit(f'no questions found under {args.out_dir}')

    n_fixed = sum(1 for q in items if not q['reassignable'])
    print(f'{len(items)} questions, shuffled with seed {SHUFFLE_SEED}')
    print(f'  {n_fixed} cannot have their answer reassigned (not two-option)')
    print('  blind: the page never shows the generating model or prompt version')

    assets = {
        'filter.html':          FILTER_HTML,
        'filter_style.css':     FILTER_CSS,
        'filter_app.js':        FILTER_JS,
        'filter_questions.js': 'window.FILTER_QUESTIONS = '
                               + json.dumps(items, indent=1) + ';\n',
    }
    for name, content in assets.items():
        path = os.path.join(args.out_dir, name)
        with open(path, 'w') as f:
            f.write(content)
        print(f'wrote {path}  ({len(content) / 1000:.1f} kB)')

    existing = os.path.join(args.out_dir, 'filter.json')
    if os.path.exists(existing):
        with open(existing) as f:
            n = len(json.load(f))
        print(f'\nexisting filter.json kept ({n} marks) -- the page will load it')
    print(f'\nopen {os.path.join(args.out_dir, "filter.html")} in Chrome or Edge,')
    print(f'then click "Choose folder to save into" and pick {os.path.basename(args.out_dir)}')


if __name__ == '__main__':
    main()
