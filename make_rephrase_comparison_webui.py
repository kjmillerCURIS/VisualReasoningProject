#!/usr/bin/env python3
"""
make_rephrase_comparison_webui.py

One self-contained HTML page for inspecting what the rephraser did: every HumanGen L3
question with its AI rephrasing beside it, and the image above both.

    WHY A DIFF
    The rephrasings are meant to preserve meaning exactly, and the failure that matters
    is not a malformed question -- rephrase_humangen_with_ai.py already rejects those --
    but a SEMANTIC drift that reads fine: a spatial relation reversed, a hedge dropped,
    an option made more specific than the original. Those are hard to see by reading two
    paragraphs in sequence and easy to see when the changed words are marked, so each
    pair is word-diffed: removed words struck through on the left, added words
    highlighted on the right.

    WHAT EACH CARD SHOWS
      * the photograph, inlined as a data URI
      * original question and options | rephrased question and options
      * the correct option marked on BOTH sides -- it is the same letter by construction,
        and the loader refuses to load a set where it is not
      * attempts used, and any warning the rephraser recorded
      * the author's `reasoning`, collapsed, labelled as withheld from the rephraser,
        since it is the best yardstick for whether meaning survived

    The filters pick out the cards worth a careful look: the ones the rephraser flagged,
    the ones that needed more than one attempt, and the ones where the wording barely
    moved. Questions not yet rephrased appear as a stub so nothing is silently absent.

    python3 make_rephrase_comparison_webui.py
    python3 make_rephrase_comparison_webui.py --out /tmp/compare.html
"""

import argparse
import base64
import difflib
import html
import json
import mimetypes
import io
import os
import re

from PIL import Image

from data_utils import (SCRIPT_DIR, HUMANGEN_REPHRASED_DIR, REPHRASED_SUFFIX,
                        load_HumanGen_data,
                        load_HumanGenRephrasedWithAI_exclusions)

OUT_DIR  = os.path.join(SCRIPT_DIR, 'RephraseReviewUI')
META_DIR = os.path.join(HUMANGEN_REPHRASED_DIR, 'meta')


# ── Data ─────────────────────────────────────────────────────────────────────────

def rephrased_and_meta(image_id, qnum):
    """(question, meta) for one original, each None if its file is not there.

    Read straight off disk rather than through load_HumanGenRephrasedWithAI_data,
    because this page has to render the questions that are MISSING or that failed every
    attempt, which the loader by design does not return.
    """
    q_path = os.path.join(HUMANGEN_REPHRASED_DIR, f'{image_id}-{qnum}-output.json')
    m_path = os.path.join(META_DIR, f'{image_id}-{qnum}-meta.json')
    question = meta = None
    if os.path.isfile(q_path):
        with open(q_path) as f:
            question = json.load(f)
    if os.path.isfile(m_path):
        with open(m_path) as f:
            meta = json.load(f)
    return question, meta


def data_uri(path, max_px=None, quality=82):
    """The image as a data: URI, downscaled to `max_px` on its long side.

    The HumanGen set includes panoramas several thousand pixels wide, and inlining them
    untouched puts the page past 50 MB, which a browser opens slowly and scrolls worse.
    Downscaling to a review-sized copy and re-encoding as JPEG brings that down by an
    order of magnitude; the figcaption links the untouched file on disk for when the
    full resolution actually matters. max_px=None inlines the original bytes.
    """
    if not path or not os.path.isfile(path):
        return None
    if max_px is None:
        kind = mimetypes.guess_type(path)[0] or 'image/png'
        with open(path, 'rb') as f:
            return f'data:{kind};base64,' + base64.b64encode(f.read()).decode('ascii')

    with Image.open(path) as img:
        img = img.convert('RGB')
        if max(img.size) > max_px:
            scale = max_px / max(img.size)
            img = img.resize((max(1, round(img.width * scale)),
                              max(1, round(img.height * scale))), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format='JPEG', quality=quality, optimize=True)
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')


# ── Word diff ────────────────────────────────────────────────────────────────────

TOKEN_RE = re.compile(r'\s+|\w+|[^\w\s]')


def tokens(text):
    return TOKEN_RE.findall(text or '')


def diff_pair(old, new):
    """(old_html, new_html) with the changed words marked on each side.

    Compared on words rather than characters so the marks fall on whole words, and
    whitespace runs are carried through unmarked so a changed word does not drag the
    space beside it into the highlight.
    """
    a, b = tokens(old), tokens(new)
    key  = lambda t: t.lower() if t.strip() else t
    sm   = difflib.SequenceMatcher(a=[key(t) for t in a], b=[key(t) for t in b])
    left, right = [], []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        old_txt = html.escape(''.join(a[i1:i2]))
        new_txt = html.escape(''.join(b[j1:j2]))
        if tag == 'equal':
            left.append(old_txt)
            right.append(new_txt)
        else:
            if old_txt.strip():
                left.append(f'<del>{old_txt}</del>')
            else:
                left.append(old_txt)
            if new_txt.strip():
                right.append(f'<ins>{new_txt}</ins>')
            else:
                right.append(new_txt)
    return ''.join(left), ''.join(right)


def similarity(old, new):
    """Word-level ratio, 1.0 meaning the wording did not move at all."""
    key = lambda t: t.lower() if t.strip() else t
    return difflib.SequenceMatcher(a=[key(t) for t in tokens(old)],
                                   b=[key(t) for t in tokens(new)]).ratio()


# ── Page ─────────────────────────────────────────────────────────────────────────

CSS = """
:root {
  --bg:#f7f7f5; --card:#fff; --ink:#15161a; --dim:#63656e; --line:#dcdde1;
  --ok:#17733f; --ok-bg:#e5f3ea; --del:#9c2a31; --del-bg:#fbe9ea;
  --ins:#1c5f8a; --ins-bg:#e2eff8; --warn:#8a5a00; --warn-bg:#fbf1da; --accent:#2f4f7a;
}
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --bg:#15161a; --card:#1e2026; --ink:#e9e9ec; --dim:#9a9ca5; --line:#33363e;
  --ok:#5fcf90; --ok-bg:#16321e; --del:#f0909a; --del-bg:#3b1c20;
  --ins:#8ec5ec; --ins-bg:#16303f; --warn:#e8bc63; --warn-bg:#3a2e14; --accent:#9dbbe4;
} }
:root[data-theme="dark"] {
  --bg:#15161a; --card:#1e2026; --ink:#e9e9ec; --dim:#9a9ca5; --line:#33363e;
  --ok:#5fcf90; --ok-bg:#16321e; --del:#f0909a; --del-bg:#3b1c20;
  --ins:#8ec5ec; --ins-bg:#16303f; --warn:#e8bc63; --warn-bg:#3a2e14; --accent:#9dbbe4;
}
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink);
  font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif; }
.wrap { max-width:1180px; margin:0 auto; padding:0 16px 80px; }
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
  padding:18px; margin-bottom:20px; scroll-margin-top:118px; }
.card.cur { border-color:var(--accent); }
.card.stub { border-style:dashed; }
.top { display:flex; gap:10px; align-items:baseline; flex-wrap:wrap; margin-bottom:14px; }
.qid { font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:12.5px; color:var(--dim); }
.pill { font-size:11.5px; font-weight:600; letter-spacing:.04em; text-transform:uppercase;
  padding:2px 8px; border-radius:999px; }
.pill.warn { background:var(--warn-bg); color:var(--warn); }
.pill.retry { background:var(--ins-bg); color:var(--ins); }
.pill.miss { background:var(--del-bg); color:var(--del); }
.pill.excl { background:var(--del-bg); color:var(--del); }
/* An excluded card collapses to its header: the judgement has been made, so it is kept
   on the page for the record but costs one line instead of a screen. <details> does the
   collapsing natively -- no JS, and the browser's own disclosure arrow. */
.card.excluded { border-style:dashed; }
.card > details { margin-top:0; }
summary.top { font-size:inherit; color:inherit; margin-bottom:0; }
details[open] > summary.top { margin-bottom:14px; }
.card.excluded:not(:has(details[open])) { opacity:.68; }
.body { display:grid; grid-template-columns:minmax(0,340px) minmax(0,1fr); gap:20px; align-items:start; }
.shot { margin:0; }
.shot img { width:100%; height:auto; border-radius:7px; border:1px solid var(--line);
  background:#fff; cursor:zoom-in; display:block; }
.shot figcaption { font-size:11.5px; color:var(--dim); margin-top:6px; }
.pair { display:grid; grid-template-columns:1fr 1fr; gap:18px; }
.col h3 { font-size:11.5px; text-transform:uppercase; letter-spacing:.06em;
  color:var(--dim); margin:0 0 9px; font-weight:600; }
.col h3 em { text-transform:none; letter-spacing:0; font-style:normal; font-weight:400; }
.q { font-size:15.5px; font-weight:600; margin:0 0 11px; }
ol.opts { list-style:none; margin:0; padding:0; display:flex; flex-direction:column; gap:6px; }
ol.opts li { border:1px solid var(--line); border-radius:7px; padding:7px 10px; font-size:14px; }
ol.opts li.ok { border-color:var(--ok); background:var(--ok-bg); }
ol.opts .key { font-weight:700; margin-right:6px; }
ol.opts .tag { float:right; font-size:10.5px; font-weight:600; text-transform:uppercase;
  letter-spacing:.04em; color:var(--ok); }
del { background:var(--del-bg); color:var(--del); text-decoration:line-through;
  text-decoration-thickness:1px; border-radius:3px; padding:0 1px; }
ins { background:var(--ins-bg); color:var(--ins); text-decoration:none;
  border-radius:3px; padding:0 1px; }
body.nodiff del { background:none; color:inherit; text-decoration:none; }
body.nodiff ins { background:none; color:inherit; }
.foot { margin-top:14px; border-top:1px solid var(--line); padding-top:11px;
  display:flex; gap:14px; flex-wrap:wrap; font-size:12.5px; color:var(--dim); }
details { margin-top:10px; }
summary { cursor:pointer; font-size:12.5px; color:var(--dim); }
details p { margin:8px 0 0; font-size:14px; }
details .withheld { color:var(--dim); font-size:12px; margin-bottom:4px; }
.missing { color:var(--dim); font-style:italic; font-size:14px; }
@media (max-width:860px) { .body, .pair { grid-template-columns:minmax(0,1fr); } }
"""

JS = """
const cards = [...document.querySelectorAll('.card')];
const root  = document.documentElement;

function count() {
  const n = cards.filter(c => !c.hidden).length;
  document.getElementById('shown').textContent = n + ' of ' + cards.length + ' shown';
}
document.querySelectorAll('[data-filter]').forEach(b => {
  b.addEventListener('click', () => {
    const want = b.dataset.filter;
    const on   = b.getAttribute('aria-pressed') !== 'true';
    document.querySelectorAll('[data-filter]').forEach(o =>
      o.setAttribute('aria-pressed', o === b ? on : false));
    cards.forEach(c => { c.hidden = on && c.dataset[want] !== '1'; });
    at = -1;
    count();
  });
});

const diff = document.getElementById('diff');
diff.addEventListener('click', () => {
  const on = diff.getAttribute('aria-pressed') !== 'true';
  diff.setAttribute('aria-pressed', on);
  document.body.classList.toggle('nodiff', !on);
});

document.getElementById('theme').addEventListener('click', () => {
  const dark = matchMedia('(prefers-color-scheme: dark)').matches;
  const now  = root.dataset.theme || (dark ? 'dark' : 'light');
  root.dataset.theme = now === 'dark' ? 'light' : 'dark';
});

document.querySelectorAll('.shot img').forEach(img => {
  img.addEventListener('click', () => {
    const z = img.classList.toggle('zoom');
    img.style.maxWidth = z ? 'none' : '';
    img.style.width    = z ? 'min(96vw, ' + (img.naturalWidth || 1200) + 'px)' : '';
  });
});

let at = -1;
function go(step) {
  const vis = cards.filter(c => !c.hidden);
  if (!vis.length) return;
  at = Math.max(0, Math.min(vis.length - 1, at < 0 ? 0 : at + step));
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


def option_list(options, correct, diffed):
    out = []
    for key in ('A', 'B'):
        tag = '<span class="tag">correct</span>' if key == correct else ''
        out.append(f'<li class="{"ok" if key == correct else ""}">{tag}'
                   f'<span class="key">{key}</span>{diffed[key]}</li>')
    return '<ol class="opts">' + ''.join(out) + '</ol>'


def render_card(l3_id, original, new, meta, img, img_path, excluded=False):
    e = html.escape
    rid = f'{l3_id}-{REPHRASED_SUFFIX}'
    img_name = os.path.basename(img_path)

    shot = (f'<img src="{img}" alt="image for {e(l3_id)}" loading="lazy">'
            if img else '<p class="missing">image not found</p>')
    figure = (f'<figure class="shot">{shot}'
              f'<figcaption><a href="file://{e(img_path)}">{e(img_name)}</a>'
              f' &mdash; full resolution on disk</figcaption></figure>')

    reasoning = ''
    if original.get('reasoning'):
        reasoning = ('<details><summary>Author&rsquo;s reasoning for the original'
                     '</summary><p class="withheld">Withheld from the rephraser &mdash; '
                     'shown here only as a yardstick for whether the meaning survived.'
                     f'</p><p>{e(original["reasoning"])}</p></details>')

    if new is None:
        failed = bool(meta and meta.get('failed'))
        note = (f'every one of {meta["attempts_used"]} attempts was rejected'
                if failed else 'not rephrased yet')
        return f"""<article class="card stub" id="{e(l3_id)}" data-missing="1">
  <div class="top"><span class="qid">{e(l3_id)}</span>
    <span class="pill miss">{e(note)}</span></div>
  <div class="body">{figure}
    <div><div class="col"><h3>Original</h3>
      <p class="q">{e(original['question'])}</p>
      {option_list(original['options'], original['correct_answer'],
                   {k: e(v) for k, v in original['options'].items()})}
      {reasoning}</div></div>
  </div>
</article>"""

    q_old, q_new = diff_pair(original['question'], new['question'])
    a_old, a_new = diff_pair(original['options']['A'], new['options']['A'])
    b_old, b_new = diff_pair(original['options']['B'], new['options']['B'])
    sim = similarity(original['question'] + ' ' + original['options']['A'] + ' '
                     + original['options']['B'],
                     new['question'] + ' ' + new['options']['A'] + ' '
                     + new['options']['B'])

    warnings = (meta or {}).get('warnings') or []
    attempts = (meta or {}).get('attempts_used', 1)
    pills = []
    if warnings:
        pills.append(f'<span class="pill warn">{e(", ".join(warnings))}</span>')
    if attempts > 1:
        pills.append(f'<span class="pill retry">{attempts} attempts</span>')

    if excluded:
        pills.insert(0, '<span class="pill excl">excluded &mdash; meaning changed</span>')

    data_attrs = (f' data-warned="{1 if warnings else 0}"'
                  f' data-retried="{1 if attempts > 1 else 0}"'
                  f' data-close="{1 if sim >= 0.75 else 0}"'
                  f' data-excluded="{1 if excluded else 0}"')

    # the header is the <summary> on an excluded card and a plain div otherwise, so one
    # body serves both and the collapsed state needs no second template
    head = f"""
    <span class="qid">{e(rid)}</span>
    {''.join(pills)}
    <span class="sub">correct answer {e(original['correct_answer'])} on both sides
      &middot; {100 * sim:.0f}% of the wording unchanged</span>"""
    open_tag  = ('<details><summary class="top">' if excluded else '<div class="top">')
    close_tag = ('</summary>' if excluded else '</div>')
    tail      = '</details>' if excluded else ''

    return f"""<article class="card{' excluded' if excluded else ''}" id="{e(l3_id)}"{data_attrs}>
  {open_tag}{head}
  {close_tag}
  <div class="body">
    {figure}
    <div>
      <div class="pair">
        <div class="col"><h3>Original <em>&mdash; written by a person</em></h3>
          <p class="q">{q_old}</p>
          {option_list(original['options'], original['correct_answer'],
                       {'A': a_old, 'B': b_old})}
        </div>
        <div class="col"><h3>Rephrased <em>&mdash; {e((meta or {}).get('rephrased_by', 'AI'))}</em></h3>
          <p class="q">{q_new}</p>
          {option_list(new['options'], new['correct_answer'], {'A': a_new, 'B': b_new})}
        </div>
      </div>
      {reasoning}
    </div>
  </div>
  {tail}
</article>"""


def build(max_px=1200):
    _, _, l3_to_question, _, image_to_path = load_HumanGen_data()
    # the hand-written exclusion list, read from the same file the loader reads, so the
    # page and the analysis can never disagree about which rephrasings are out
    excluded_ids = {q[:-len('-' + REPHRASED_SUFFIX)]
                    for q in load_HumanGenRephrasedWithAI_exclusions()}
    cards = []
    n_done = n_warn = n_retry = n_close = n_missing = n_excluded = 0

    for l3_id in sorted(l3_to_question):
        _, _, image_id, qnum = l3_id.split('-')
        original   = l3_to_question[l3_id]
        new, meta  = rephrased_and_meta(image_id, qnum)
        image_path = image_to_path[image_id]
        excluded   = l3_id in excluded_ids

        if new is None:
            n_missing += 1
        elif excluded:
            n_excluded += 1
        else:
            # an excluded rephrasing is out of the analysis, so it is also out of the
            # counts the filters advertise -- otherwise 'flagged (3)' could include a
            # card that no longer matters
            n_done += 1
            if (meta or {}).get('warnings'):
                n_warn += 1
            if (meta or {}).get('attempts_used', 1) > 1:
                n_retry += 1
            if similarity(original['question'], new['question']) >= 0.75:
                n_close += 1

        cards.append(render_card(l3_id, original, new, meta,
                                 data_uri(image_path, max_px=max_px), image_path,
                                 excluded=excluded))

    excl_note = (f', {n_excluded} excluded by hand for changed meaning (collapsed below)'
                 if n_excluded else '')

    model = 'the rephraser'
    for l3_id in sorted(l3_to_question):
        _, _, image_id, qnum = l3_id.split('-')
        _, meta = rephrased_and_meta(image_id, qnum)
        if meta and meta.get('rephrased_by'):
            model = meta['rephrased_by']
            break

    stub = (f'<button data-filter="missing" aria-pressed="false">'
            f'not rephrased ({n_missing})</button>' if n_missing else '')
    excl = (f'<button data-filter="excluded" aria-pressed="false">'
            f'excluded ({n_excluded})</button>' if n_excluded else '')

    return f"""<!doctype html>
<html lang="en" data-theme="">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>HumanGen rephrasings</title>
<style>{CSS}</style>
</head>
<body class="nodiff">
<div class="wrap">
<header>
  <h1>HumanGen L3 &mdash; original vs. {html.escape(model)} rephrasing</h1>
  <p class="sub">{n_done} of {len(l3_to_question)} questions rephrased and kept{excl_note}.
     The rephraser saw the question, the two options and which option is correct
     &mdash; no image, no caption, no author&rsquo;s reasoning. Press <strong>Diff</strong>
     to mark what changed: struck-through words were dropped, highlighted words were
     added. Images are downscaled review copies; the caption links the original file.</p>
  <div class="bar">
    <button data-filter="warned" aria-pressed="false">flagged ({n_warn})</button>
    <button data-filter="retried" aria-pressed="false">needed retries ({n_retry})</button>
    <button data-filter="close" aria-pressed="false">barely reworded ({n_close})</button>
    {stub}{excl}
    <span class="spacer"></span>
    <span class="sub" id="shown"></span>
    <button id="diff" aria-pressed="false">Diff</button>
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
    ap.add_argument('--out', default=os.path.join(OUT_DIR, 'humangen_rephrased.html'))
    ap.add_argument('--max-px', type=int, default=1200,
                    help='long side of the inlined image copies (default 1200); '
                         '0 inlines the untouched originals')
    args = ap.parse_args()

    page = build(max_px=args.max_px or None)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        f.write(page)
    print(f'{args.out}  ({len(page) / 1e6:.1f} MB)')


if __name__ == '__main__':
    main()
