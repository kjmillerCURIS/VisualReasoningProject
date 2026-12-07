#!/usr/bin/env python3
"""
make_hard_question_webui.py

A single self-contained HTML page for reviewing the questions the human study
subjects got WRONG -- the ones where a majority of the subjects who saw a question
missed it. Questions seen by only one subject are skipped: one person's miss says
nothing about the question.

    per subject   credit averaged over that subject's rows (a few (subject, question)
                  pairs appear twice in the CSV, so a subject's score can be 0.5)
    per question  uniform mean over the subjects who saw it -- every subject counts
                  once regardless of how many questions they answered, so this is
                  NOT the senate weighting used for the accuracy tables; here the
                  question is the thing being judged, not the participant
    MAJORITY      mean < 0.5           (more subjects wrong than right)
    SPLIT         mean == 0.5          (a dead heat, always n = 2 in this data)

The page inlines every image as a data URI, so it is one file that opens from disk
with no server and no network. Images are ~50 KB each, so it lands around 1-2 MB.

    python3 make_hard_question_webui.py                  # AIGen, the default
    python3 make_hard_question_webui.py --dataset HumanGen
    python3 make_hard_question_webui.py --include-split   # add the 50/50 ties
"""

import argparse
import base64
import collections
import csv
import html
import json
import mimetypes
import os
import statistics

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
HUMAN_CSV  = os.path.join(SCRIPT_DIR, 'HumanStudyResults', 'r1_human_response_records.csv')
RESULTS    = os.path.join(SCRIPT_DIR, 'UniversalVLMInferenceResults')
OUT_DIR    = os.path.join(SCRIPT_DIR, 'HardQuestionReviewUI')

# the eight VLMs of the paper's tables, in the paper's row order
MODELS = [('qwen.qwen3-vl-235b-a22b',                   'Qwen3-VL 235B'),
          ('us.anthropic.claude-sonnet-4-5-20250929-v1:0', 'Claude Sonnet 4.5'),
          ('claude-opus-4-8',                           'Claude Opus 4.8'),
          ('gemini-2.5-pro',                            'Gemini 2.5 Pro'),
          ('gemini-3.1-pro-preview',                    'Gemini 3.1 Pro'),
          ('gemini-robotics-er-2-preview',              'Gemini Robotics ER2'),
          ('gemini-3.7-flash',                          'Gemini 3.7 Flash'),
          ('gpt-6-astra',                               'GPT-6 Astra')]


def safe_name(model_id):
    return model_id.split('/')[-1].replace(':', '_')


# ── Data ─────────────────────────────────────────────────────────────────────────

def human_rows(dataset):
    """{question_id: {participant: [row, ...]}} -- duplicate rows kept."""
    out = collections.defaultdict(lambda: collections.defaultdict(list))
    with open(HUMAN_CSV) as f:
        for r in csv.DictReader(f):
            if r['dataset'] == dataset:
                out[r['question_id']][r['participant_id']].append(r)
    return out


def vlm_results(dataset):
    """({question_id: example}, {question_id: {model_id: agg_credit}}, {qid: image_path})."""
    examples, credits, images = {}, collections.defaultdict(dict), {}
    for model_id, _ in MODELS:
        path = os.path.join(RESULTS, dataset, 'L3', 'full_results', safe_name(model_id) + '.jsonl')
        if not os.path.isfile(path):
            continue
        with open(path) as f:
            for line in f:
                d = json.loads(line)
                qid = d['example_id']
                examples.setdefault(qid, d.get('example') or {})
                images.setdefault(qid, d.get('image_path'))
                credits[qid][model_id] = d.get('agg_credit')
    return examples, credits, images


def select(rows, include_split):
    """[(mean, qid, {participant: credit}), ...] worst first."""
    out = []
    for qid, people in rows.items():
        if len(people) < 2:                       # one subject is not a majority
            continue
        scores = {p: statistics.mean(int(r['credit']) for r in rs)
                  for p, rs in people.items()}
        mean = statistics.mean(scores.values())
        if mean < 0.5 or (include_split and mean == 0.5):
            out.append((mean, qid, scores))
    return sorted(out, key=lambda t: (t[0], t[1]))


def tally(rows):
    """How the subjects split, over every question at least one subject answered.

    `half_or_more_wrong` is the headline number: questions where the subjects who saw
    it were at least as often wrong as right (mean credit <= 0.5). It is the strict
    majority-wrong set plus the dead heats, and it ignores questions only one subject
    saw, where there is no majority to speak of.
    """
    t = collections.Counter()
    for qid, people in rows.items():
        t['questions'] += 1
        if len(people) < 2:
            t['solo'] += 1
            continue
        t['multi'] += 1
        mean = statistics.mean(statistics.mean(int(r['credit']) for r in rs)
                               for rs in people.values())
        if mean < 0.5:
            t['majority_wrong'] += 1
        elif mean == 0.5:
            t['split'] += 1
        if mean <= 0.5:
            t['half_or_more_wrong'] += 1
        if mean == 0.0:
            t['unanimously_wrong'] += 1
    return t


def print_tally(dataset, rows):
    t   = tally(rows)
    pct = lambda n: f'{100 * n / t["multi"]:.1f}%' if t['multi'] else '-'
    print(f'{dataset} L3, scored by human study subject')
    print(f'  {t["questions"]:4d} questions at least one subject answered')
    print(f'  {t["solo"]:4d} seen by only one subject (skipped -- no majority to have)')
    print(f'  {t["multi"]:4d} seen by two or more subjects')
    print(f'  {t["half_or_more_wrong"]:4d} where HALF OR MORE of the subjects got it '
          f'wrong  ({pct(t["half_or_more_wrong"])} of those)')
    print(f'       {t["majority_wrong"]:4d} a strict majority wrong (under half correct)')
    print(f'       {t["split"]:4d} split exactly 50/50')
    print(f'       {t["unanimously_wrong"]:4d} of them missed by every subject who saw it')


def data_uri(path):
    """The image as a data: URI, or None if it is not there."""
    if not path or not os.path.isfile(path):
        return None
    kind = mimetypes.guess_type(path)[0] or 'image/png'
    with open(path, 'rb') as f:
        return f'data:{kind};base64,' + base64.b64encode(f.read()).decode('ascii')


# ── Page ─────────────────────────────────────────────────────────────────────────

CSS = """
:root {
  --bg:#f6f6f4; --card:#ffffff; --ink:#15161a; --dim:#64666f; --line:#dedfe3;
  --right:#17733f; --right-bg:#e4f2e9; --wrong:#a3232b; --wrong-bg:#f8e6e7;
  --flag:#8a5a00; --flag-bg:#fbf0d9; --accent:#2f4f7a;
}
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --bg:#15161a; --card:#1e2026; --ink:#e9e9ec; --dim:#9b9da6; --line:#32353d;
  --right:#5fcf90; --right-bg:#17331f; --wrong:#f08b92; --wrong-bg:#3a1c1f;
  --flag:#e8bc63; --flag-bg:#3a2e14; --accent:#9dbbe4;
} }
:root[data-theme="dark"] {
  --bg:#15161a; --card:#1e2026; --ink:#e9e9ec; --dim:#9b9da6; --line:#32353d;
  --right:#5fcf90; --right-bg:#17331f; --wrong:#f08b92; --wrong-bg:#3a1c1f;
  --flag:#e8bc63; --flag-bg:#3a2e14; --accent:#9dbbe4;
}
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink);
  font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif; }
.wrap { max-width:1100px; margin:0 auto; padding:0 16px 80px; }
header { position:sticky; top:0; z-index:5; background:var(--bg);
  border-bottom:1px solid var(--line); padding:14px 0 10px; margin-bottom:22px; }
h1 { font-size:19px; margin:0 0 4px; letter-spacing:-.01em; }
.sub { color:var(--dim); font-size:13px; }
.bar { display:flex; gap:8px; align-items:center; flex-wrap:wrap; margin-top:10px; }
button { font:inherit; font-size:13px; padding:5px 11px; border-radius:6px; cursor:pointer;
  border:1px solid var(--line); background:var(--card); color:var(--ink); }
button[aria-pressed="true"] { background:var(--accent); border-color:var(--accent); color:var(--bg); }
button:focus-visible { outline:2px solid var(--accent); outline-offset:2px; }
.spacer { flex:1; }
.card { background:var(--card); border:1px solid var(--line); border-radius:10px;
  padding:18px; margin-bottom:20px; scroll-margin-top:110px; }
.card:target, .card.cur { border-color:var(--accent); }
.top { display:flex; gap:10px; align-items:baseline; flex-wrap:wrap; margin-bottom:12px; }
.qid { font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:12.5px; color:var(--dim); }
.pill { font-size:11.5px; font-weight:600; letter-spacing:.04em; text-transform:uppercase;
  padding:2px 8px; border-radius:999px; }
.pill.maj { background:var(--wrong-bg); color:var(--wrong); }
.pill.split { background:var(--flag-bg); color:var(--flag); }
.pill.allvlm { background:var(--right-bg); color:var(--right); }
.body { display:grid; grid-template-columns:minmax(0,380px) minmax(0,1fr); gap:20px; align-items:start; }
.shot { margin:0; }
.shot img { width:100%; height:auto; border-radius:7px; border:1px solid var(--line);
  background:#fff; cursor:zoom-in; display:block; }
.shot img.zoom { cursor:zoom-out; }
.shot figcaption { font-size:11.5px; color:var(--dim); margin-top:6px; word-break:break-all; }
.q { font-size:16px; font-weight:600; margin:0 0 12px; text-wrap:balance; }
ol.opts { list-style:none; margin:0 0 16px; padding:0; display:flex; flex-direction:column; gap:6px; }
ol.opts li { border:1px solid var(--line); border-radius:7px; padding:8px 11px; font-size:14.5px; }
ol.opts li.ref { border-color:var(--right); background:var(--right-bg); }
ol.opts .key { font-weight:700; margin-right:7px; }
ol.opts .tag { float:right; font-size:11px; font-weight:600; text-transform:uppercase;
  letter-spacing:.04em; color:var(--right); }
.block { margin-bottom:14px; }
.block h3 { font-size:11.5px; text-transform:uppercase; letter-spacing:.06em;
  color:var(--dim); margin:0 0 7px; font-weight:600; }
.chips { display:flex; gap:6px; flex-wrap:wrap; }
.chip { font-size:12.5px; padding:3px 9px; border-radius:6px; border:1px solid var(--line);
  font-variant-numeric:tabular-nums; }
.chip.ok { color:var(--right); border-color:var(--right); background:var(--right-bg); }
.chip.no { color:var(--wrong); border-color:var(--wrong); background:var(--wrong-bg); }
.chip.na { color:var(--dim); }
.chip b { font-weight:600; }
details { border-top:1px solid var(--line); padding-top:11px; margin-top:4px; }
summary { cursor:pointer; font-size:12.5px; color:var(--dim); }
details p { margin:9px 0 0; font-size:14px; color:var(--ink); }
.missing { color:var(--dim); font-size:13px; font-style:italic; }
@media (max-width:760px) { .body { grid-template-columns:minmax(0,1fr); } }
"""

JS = """
const cards = [...document.querySelectorAll('.card')];
const root  = document.documentElement;

function show(kind, on) {
  document.querySelectorAll('.card[data-kind="' + kind + '"]').forEach(c => {
    c.hidden = !on;
  });
  count();
}
function count() {
  const n = cards.filter(c => !c.hidden).length;
  document.getElementById('shown').textContent = n + (n === 1 ? ' question' : ' questions');
}
document.querySelectorAll('[data-filter]').forEach(b => {
  b.addEventListener('click', () => {
    const on = b.getAttribute('aria-pressed') !== 'true';
    b.setAttribute('aria-pressed', on);
    show(b.dataset.filter, on);
  });
});

const theme = document.getElementById('theme');
if (theme) theme.addEventListener('click', () => {
  const dark = matchMedia('(prefers-color-scheme: dark)').matches;
  const now  = root.dataset.theme || (dark ? 'dark' : 'light');
  root.dataset.theme = now === 'dark' ? 'light' : 'dark';
});

// click an image to see it at full size
document.querySelectorAll('.shot img').forEach(img => {
  img.addEventListener('click', () => {
    const z = img.classList.toggle('zoom');
    img.style.maxWidth = z ? 'none' : '';
    img.style.width    = z ? 'min(96vw, ' + (img.naturalWidth || 1200) + 'px)' : '';
  });
});

// j / k walk the visible cards
let at = -1;
function go(step) {
  const vis = cards.filter(c => !c.hidden);
  if (!vis.length) return;
  at = Math.max(0, Math.min(vis.length - 1, (at < 0 ? 0 : at + step)));
  cards.forEach(c => c.classList.remove('cur'));
  vis[at].classList.add('cur');
  vis[at].scrollIntoView({ block: 'start', behavior: 'smooth' });
}
addEventListener('keydown', e => {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.key === 'j') { e.preventDefault(); go(1); }
  if (e.key === 'k') { e.preventDefault(); go(-1); }
});
count();
"""


def chip(cls, text):
    return f'<span class="chip {cls}">{text}</span>'


def render_card(mean, qid, scores, people, example, credits, img):
    e = html.escape
    kind    = 'maj' if mean < 0.5 else 'split'
    n_right = sum(1 for v in scores.values() if v >= 1)
    n       = len(scores)

    refs = {r['reference_answer'] for rs in people.values() for r in rs}
    refs.add(example.get('correct_answer'))
    refs.discard(None)

    opts = []
    for key, text in (example.get('options') or {}).items():
        is_ref = key in refs
        tag = '<span class="tag">reference</span>' if is_ref else ''
        opts.append(f'<li class="{"ref" if is_ref else ""}">{tag}'
                    f'<span class="key">{e(key)}</span>{e(text)}</li>')

    picks = []
    for p in sorted(people):
        got  = scores[p]
        answ = '/'.join(r['predicted_answer'] for r in people[p])
        cls  = 'ok' if got >= 1 else ('no' if got <= 0 else 'na')
        picks.append(chip(cls, f'<b>{e(p)}</b> &rarr; {e(answ)}'))

    models, n_ok, n_seen = [], 0, 0
    for model_id, label in MODELS:
        c = credits.get(model_id)
        if c is None:
            models.append(chip('na', f'{e(label)} &middot; no pred'))
            continue
        n_seen += 1
        n_ok   += c == 1
        models.append(chip('ok' if c == 1 else 'no', e(label)))

    pills = [f'<span class="pill {kind}">'
             f'{"majority wrong" if kind == "maj" else "split 50/50"}</span>']
    if n_seen and n_ok == n_seen:
        pills.append('<span class="pill allvlm">all VLMs right</span>')

    shot = (f'<img src="{img}" alt="the image for {e(qid)}" loading="lazy">'
            if img else '<p class="missing">image not found on disk</p>')

    reasoning = ''
    if example.get('reasoning'):
        reasoning = ('<details><summary>Question generator&rsquo;s stated reasoning</summary>'
                     f'<p>{e(example["reasoning"])}</p></details>')

    return f"""<article class="card" id="{e(qid)}" data-kind="{kind}">
  <div class="top">
    <span class="qid">{e(qid)}</span>
    {''.join(pills)}
    <span class="sub">{n_right}/{n} subjects correct &middot; {n_ok}/{n_seen or 0} VLMs correct</span>
  </div>
  <div class="body">
    <figure class="shot">{shot}<figcaption>{e(os.path.basename(IMG_PATHS.get(qid) or ''))}</figcaption></figure>
    <div>
      <p class="q">{e(example.get('question', '(question text not found)'))}</p>
      <ol class="opts">{''.join(opts)}</ol>
      <div class="block"><h3>What the subjects answered</h3><div class="chips">{''.join(picks)}</div></div>
      <div class="block"><h3>The eight VLMs</h3><div class="chips">{''.join(models)}</div></div>
      {reasoning}
    </div>
  </div>
</article>"""


IMG_PATHS = {}


def build(dataset, include_split):
    global IMG_PATHS
    rows = human_rows(dataset)
    examples, credits, IMG_PATHS = vlm_results(dataset)
    chosen = select(rows, include_split)

    cards = [render_card(mean, qid, scores, rows[qid], examples.get(qid, {}),
                         credits.get(qid, {}), data_uri(IMG_PATHS.get(qid)))
             for mean, qid, scores in chosen]

    n_multi = sum(1 for people in rows.values() if len(people) >= 2)
    n_solo  = len(rows) - n_multi
    n_maj   = sum(1 for m, _, _ in chosen if m < 0.5)
    n_split = len(chosen) - n_maj

    split_btn = ('<button data-filter="split" aria-pressed="true">'
                 f'50/50 splits ({n_split})</button>' if include_split else '')

    return f"""<!doctype html>
<html lang="en" data-theme="">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(dataset)} &mdash; questions the subjects missed</title>
<style>{CSS}</style>
</head>
<body>
<div class="wrap">
<header>
  <h1>{html.escape(dataset)} L3 &mdash; questions a majority of subjects got wrong</h1>
  <p class="sub">{n_maj} of {n_multi} {html.escape(dataset)} questions seen by two or more
     subjects. {n_solo} question{'' if n_solo == 1 else 's'} seen by only one subject
     {'is' if n_solo == 1 else 'are'} excluded. Worst first; ties broken by id.</p>
  <div class="bar">
    <button data-filter="maj" aria-pressed="true">Majority wrong ({n_maj})</button>
    {split_btn}
    <span class="spacer"></span>
    <span class="sub" id="shown"></span>
    <button id="theme">Theme</button>
  </div>
</header>
{''.join(cards)}
</div>
<script>{JS}</script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', default='AIGen', choices=['AIGen', 'HumanGen'])
    ap.add_argument('--include-split', action='store_true',
                    help='also show the questions the subjects split 50/50 on')
    ap.add_argument('--out', default=None, help='output .html (default: HardQuestionReviewUI/)')
    args = ap.parse_args()

    print_tally(args.dataset, human_rows(args.dataset))
    print()

    page = build(args.dataset, args.include_split)
    out  = args.out or os.path.join(OUT_DIR, f'{args.dataset.lower()}_missed.html')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w') as f:
        f.write(page)
    print(f'{out}  ({len(page) / 1e6:.1f} MB)')


if __name__ == '__main__':
    main()
