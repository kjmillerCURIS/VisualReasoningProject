#!/usr/bin/env python3
"""Builds annotation viewer HTML with embedded images, visual observations, and judge results."""
import json, base64, os, sys, io

WEBUI_DIR    = '/Users/kevinmiller/ai2thor3/kevinsExampleGeneration/AnnotationWebUI'
RESULTS_BASE = '/Users/kevinmiller/ai2thor3/kevinsExampleGeneration/UniversalVLMInferenceResults'
OUT_PATH     = '/Users/kevinmiller/ai2thor3/kevinsExampleGeneration/annotation_viewer.html'

# VLMs to include (key, display label, jsonl filename stem)
# Excludes moonshot and claude-opus-4-1
VLM_LIST = [
    ('gemini-2.5-pro',      'Gemini 2.5 Pro',      'gemini-2.5-pro'),
    ('gemini-3.1-pro',      'Gemini 3.1 Pro',      'gemini-3.1-pro-preview'),
    ('gemini-3.7-flash',    'Gemini 3.7 Flash',    'gemini-3.7-flash'),
    ('gemini-robotics-er2', 'Gemini Robotics ER2', 'gemini-robotics-er-2-preview'),
    ('claude-haiku-4-5',    'Claude Haiku 4.5',    'us.anthropic.claude-haiku-4-5-20251001-v1_0'),
    ('claude-sonnet-4-5',   'Claude Sonnet 4.5',   'us.anthropic.claude-sonnet-4-5-20250929-v1_0'),
    ('claude-opus-4-8',     'Claude Opus 4.8',     'claude-opus-4-8'),
    ('gemma-3-4b',          'Gemma-3 4B',          'google.gemma-3-4b-it'),
    ('gemma-3-12b',         'Gemma-3 12B',         'google.gemma-3-12b-it'),
    ('gemma-3-27b',         'Gemma-3 27B',         'google.gemma-3-27b-it'),
    ('qwen3-vl-235b',       'Qwen3-VL 235B',       'qwen.qwen3-vl-235b-a22b'),
    ('llama3-2-11b',        'Llama3.2 11B',        'us.meta.llama3-2-11b-instruct-v1_0'),
    ('llama4-scout',        'Llama4 Scout',        'us.meta.llama4-scout-17b-instruct-v1_0'),
    ('llama4-maverick',     'Llama4 Maverick',     'us.meta.llama4-maverick-17b-instruct-v1_0'),
]


def load_list_obs_results(source):
    """Load ListVisualObservations trial outputs for all L3 questions of given source."""
    out = {}  # l3_id -> {vlm_key -> [{text}, ...]}
    results_dir = os.path.join(RESULTS_BASE, source, 'L3-list-obs', 'full_results')
    for vlm_key, _, fname in VLM_LIST:
        fpath = os.path.join(results_dir, f'{fname}.jsonl')
        if not os.path.exists(fpath):
            continue
        with open(fpath) as f:
            for line in f:
                d = json.loads(line)
                l3_id = d.get('example_id')
                if not l3_id:
                    continue
                out.setdefault(l3_id, {})[vlm_key] = [
                    {'text': o.get('text', '')}
                    for o in d.get('outputs', [])
                ]
    return out


def load_judge_results(source):
    """Load observation-judge trial outputs (S-probe) for all L3 questions of given source."""
    out = {}  # l3_id -> {vlm_key -> [{reasoning, attempted} | 'ERROR', ...]}
    results_dir = os.path.join(RESULTS_BASE, source, 'L3-list-obs-eval', 'full_results')
    for vlm_key, _, fname in VLM_LIST:
        fpath = os.path.join(results_dir, f'{fname}.jsonl')
        if not os.path.exists(fpath):
            continue
        with open(fpath) as f:
            for line in f:
                d = json.loads(line)
                l3_id = d.get('example_id')
                if not l3_id:
                    continue
                out.setdefault(l3_id, {})[vlm_key] = [
                    (o if o == 'ERROR'
                     else {'reasoning': o.get('reasoning', ''), 'attempted': o.get('attempted', [])})
                    for o in d.get('outputs', [])
                ]
    return out


print('Loading ListVisualObservations results...')
hg_lvo = load_list_obs_results('HumanGen')
ai_lvo = load_list_obs_results('AIGen')
print(f'  HumanGen: {len(hg_lvo)} entries  AIGen: {len(ai_lvo)} entries')

print('Loading observation-judge results...')
hg_judge = load_judge_results('HumanGen')
ai_judge = load_judge_results('AIGen')
print(f'  HumanGen: {len(hg_judge)} entries  AIGen: {len(ai_judge)} entries')

with open(os.path.join(WEBUI_DIR, 'annotations.json')) as f:
    annotations = json.load(f)
with open(os.path.join(WEBUI_DIR, 'data.json')) as f:
    data = json.load(f)

question_lookup = {}
for src in ['HumanGen', 'AIGen']:
    for img_id, qs in data[src]['by_image'].items():
        for q in qs:
            question_lookup[q['id']] = q

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False
    print('PIL not available, using raw image bytes')

def encode_image(img_path, max_px=180):
    if not os.path.exists(img_path):
        return ''
    if HAS_PIL:
        img = Image.open(img_path).convert('RGB')
        img.thumbnail((max_px, max_px))
        buf = io.BytesIO()
        img.save(buf, format='JPEG', quality=65)
        return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()
    else:
        with open(img_path, 'rb') as f:
            b64 = base64.b64encode(f.read()).decode()
        ext = os.path.splitext(img_path)[1].lower()
        mime = 'image/jpeg' if ext in ('.jpg', '.jpeg') else 'image/png'
        return f'data:{mime};base64,{b64}'

entries = []
for l3_id in annotations['sampled_order']:
    q = question_lookup.get(l3_id)
    if not q:
        print(f'  WARNING: question not found for {l3_id}')
        continue
    ann       = annotations['items'].get(l3_id, {'steps': []})
    src       = 'HumanGen' if l3_id.startswith('HumanGen') else 'AIGen'
    lvo_lut   = hg_lvo   if src == 'HumanGen' else ai_lvo
    judge_lut = hg_judge if src == 'HumanGen' else ai_judge
    img_base  = q.get('image_base', '')
    img_uri   = encode_image(os.path.join(WEBUI_DIR, 'images', img_base)) if img_base else ''
    entries.append({
        'id':        l3_id,
        'source':    src,
        'image':     img_uri,
        'question':  q['question'],
        'correct':   q['correct'],
        'incorrect': q['incorrect'],
        'reasoning': q['reasoning'],
        'steps':     ann.get('steps', []),
        'list_obs':  lvo_lut.get(l3_id, {}),
        'judge':     judge_lut.get(l3_id, {}),
    })

print(f'Built {len(entries)} entries, writing HTML...')

entries_json  = json.dumps(entries,  ensure_ascii=False, indent=2)
vlm_meta_json = json.dumps([{'key': k, 'label': l} for k, l, _ in VLM_LIST])

HTML = f'''<title>Reasoning Step Annotations</title>
<style>
/* ── Tokens ── */
:root {{
  --bg:        #F4F6FA;
  --surf:      #FFFFFF;
  --border:    #D8DCE8;
  --text:      #191C26;
  --muted:     #62677A;
  --accent:    #2850CC;
  --main-col:  #2850CC;
  --aux-col:   #7250B8;
  --nothing-col:    #B83232;
  --some-col:       #C07010;
  --everything-col: #27763F;
  --correct-bg:  #EAF7EF;
  --incorrect-bg:#FEF0EF;
  --correct-border: #B6DFC4;
  --incorrect-border: #F4C0BB;
  --nav-h: 56px;
  --radius: 4px;
}}
@media (prefers-color-scheme: dark) {{
  :root {{
    --bg:      #111318;
    --surf:    #1A1D23;
    --border:  #28303C;
    --text:    #E4E8F4;
    --muted:   #8890A4;
    --correct-bg:  #1A2E22;
    --incorrect-bg:#2E1A1A;
    --correct-border: #2D5438;
    --incorrect-border: #5A2828;
  }}
}}
:root[data-theme="light"] {{
  --bg:#F4F6FA; --surf:#FFFFFF; --border:#D8DCE8; --text:#191C26; --muted:#62677A;
  --correct-bg:#EAF7EF; --incorrect-bg:#FEF0EF;
  --correct-border:#B6DFC4; --incorrect-border:#F4C0BB;
}}
:root[data-theme="dark"] {{
  --bg:#111318; --surf:#1A1D23; --border:#28303C; --text:#E4E8F4; --muted:#8890A4;
  --correct-bg:#1A2E22; --incorrect-bg:#2E1A1A;
  --correct-border:#2D5438; --incorrect-border:#5A2828;
}}

* {{ box-sizing: border-box; margin: 0; padding: 0; }}

body {{
  font-family: system-ui, -apple-system, 'Segoe UI', sans-serif;
  font-size: 14px; line-height: 1.6;
  background: var(--bg); color: var(--text);
  padding-top: var(--nav-h);
}}

/* ── Nav ── */
#nav {{
  position: fixed; top: 0; left: 0; right: 0; height: var(--nav-h);
  background: var(--surf); border-bottom: 1px solid var(--border);
  display: flex; align-items: center; gap: 0;
  z-index: 100; box-shadow: 0 1px 4px rgba(0,0,0,.06);
}}
#nav-title {{
  padding: 0 20px; font-weight: 700; font-size: 15px;
  letter-spacing: -.01em; white-space: nowrap; flex-shrink: 0;
}}
#nav-title .ro-badge {{
  display: inline-block; font-size: 10px; font-weight: 700;
  letter-spacing: .06em; text-transform: uppercase;
  background: #F0F2F8; color: var(--muted);
  border: 1px solid var(--border);
  padding: 1px 6px; border-radius: 3px;
  vertical-align: middle; margin-left: 8px; margin-top: -2px;
}}
#nav-spacer {{ flex: 1; }}
#nav-pos {{
  font-size: 13px; color: var(--muted); white-space: nowrap;
  padding: 0 16px; font-variant-numeric: tabular-nums;
}}
.nav-btn {{
  height: var(--nav-h); padding: 0 18px;
  background: none; border: none; border-left: 1px solid var(--border);
  font-size: 18px; cursor: pointer; color: var(--text);
  transition: background .12s;
}}
.nav-btn:first-of-type {{ border-left: none; border-right: 1px solid var(--border); }}
.nav-btn:hover {{ background: var(--bg); }}
.nav-btn:disabled {{ color: var(--border); cursor: default; background: none; }}
#theme-btn {{
  height: var(--nav-h); padding: 0 16px;
  background: none; border: none; border-left: 1px solid var(--border);
  font-size: 14px; cursor: pointer; color: var(--muted);
}}
#theme-btn:hover {{ color: var(--text); }}

/* ── Content ── */
#content {{ max-width: 860px; margin: 0 auto; padding: 20px 20px 60px; }}

/* ── Instructions ── */
#instructions {{
  background: var(--surf); border: 1px solid var(--border);
  border-radius: var(--radius); margin-bottom: 20px; overflow: hidden;
}}
#instructions summary {{
  display: flex; align-items: center; gap: 8px;
  padding: 12px 16px; font-size: 12px; font-weight: 700;
  text-transform: uppercase; letter-spacing: .07em; color: var(--muted);
  cursor: pointer; list-style: none; user-select: none;
}}
#instructions summary::before {{
  content: '▶'; font-size: 9px; transition: transform .15s;
}}
#instructions[open] summary::before {{ transform: rotate(90deg); }}
#instructions summary::-webkit-details-marker {{ display: none; }}
#instructions-body {{
  padding: 4px 16px 16px; font-size: 13px; color: var(--muted);
  line-height: 1.7; border-top: 1px solid var(--border);
}}
#instructions-body ul {{ margin-left: 18px; margin-top: 6px; }}
#instructions-body li {{ margin-bottom: 4px; }}
#instructions-body strong {{ color: var(--text); font-weight: 600; }}
.kw {{ font-family: ui-monospace,"SF Mono",Consolas,monospace; font-size: 11px;
       background: var(--bg); border: 1px solid var(--border);
       padding: 1px 5px; border-radius: 3px; }}

/* ── Question card ── */
.q-card {{
  background: var(--surf); border: 1px solid var(--border);
  border-radius: var(--radius); margin-bottom: 16px; overflow: hidden;
}}
.q-header {{
  display: flex; gap: 0;
  border-bottom: 1px solid var(--border);
}}
.q-image-col {{
  flex-shrink: 0; padding: 16px;
  border-right: 1px solid var(--border);
  display: flex; flex-direction: column; align-items: center; gap: 8px;
}}
.q-image-col img {{
  max-width: 160px; max-height: 160px; object-fit: contain;
  display: block; cursor: zoom-in; border-radius: 2px;
}}
.source-badge {{
  font-size: 10px; font-weight: 700; letter-spacing: .06em;
  text-transform: uppercase; padding: 2px 8px; border-radius: 3px;
}}
.source-HumanGen {{ background: #EBF1FF; color: #2850CC; }}
.source-AIGen    {{ background: #F0EAF8; color: #7250B8; }}
:root[data-theme="dark"] .source-HumanGen {{ background: #1A2240; color: #6B94F8; }}
:root[data-theme="dark"] .source-AIGen    {{ background: #261A3A; color: #A87EEC; }}
@media(prefers-color-scheme:dark) {{
  .source-HumanGen {{ background: #1A2240; color: #6B94F8; }}
  .source-AIGen    {{ background: #261A3A; color: #A87EEC; }}
}}
.q-info-col {{ flex: 1; padding: 16px; min-width: 0; }}
.q-text {{ font-size: 15px; font-weight: 600; line-height: 1.5; margin-bottom: 12px; }}
.option-row {{
  display: flex; align-items: baseline; gap: 8px;
  padding: 8px 12px; border-radius: var(--radius); margin-bottom: 6px;
  font-size: 13px; border: 1px solid;
}}
.option-row.correct   {{ background: var(--correct-bg);   border-color: var(--correct-border); }}
.option-row.incorrect {{ background: var(--incorrect-bg); border-color: var(--incorrect-border); }}
.option-label {{ font-size: 10px; font-weight: 700; text-transform: uppercase;
                 letter-spacing: .06em; white-space: nowrap; flex-shrink: 0; }}
.option-row.correct   .option-label {{ color: var(--everything-col); }}
.option-row.incorrect .option-label {{ color: var(--nothing-col); }}
.toggle-row {{ display: flex; gap: 6px; margin-top: 12px; flex-wrap: wrap; }}
.toggle-btn {{
  font-size: 11px; padding: 3px 10px; border-radius: 3px; cursor: pointer;
  background: var(--bg); border: 1px solid var(--border); color: var(--muted);
  font-weight: 500;
}}
.toggle-btn:hover {{ color: var(--text); border-color: var(--muted); }}
.hidden-panel {{
  display: none; padding: 10px 12px; margin-top: 8px;
  background: var(--bg); border-radius: var(--radius);
  font-size: 13px; line-height: 1.6; color: var(--muted);
}}
.id-panel {{
  display: none; font-family: ui-monospace,"SF Mono",Consolas,monospace;
  font-size: 11px; color: var(--muted); margin-top: 6px;
}}

/* ── Steps ── */
.steps-section {{ padding: 16px; border-top: 1px solid var(--border); }}
.steps-header {{
  font-size: 11px; font-weight: 700; text-transform: uppercase;
  letter-spacing: .08em; color: var(--muted); margin-bottom: 12px;
}}
.steps-empty {{
  font-size: 13px; color: var(--muted); font-style: italic;
}}
.step-row {{
  display: flex; gap: 12px; align-items: flex-start;
  padding: 10px 0 10px 14px;
  border-left: 3px solid; margin-bottom: 6px;
}}
.step-row.main {{ border-color: var(--main-col); }}
.step-row.aux  {{ border-color: var(--aux-col); }}
.step-num {{
  flex-shrink: 0; width: 20px; height: 20px; border-radius: 50%;
  font-size: 11px; font-weight: 700;
  display: flex; align-items: center; justify-content: center;
  margin-top: 1px;
}}
.step-row.main .step-num {{ background: var(--main-col); color: #fff; }}
.step-row.aux  .step-num {{ background: var(--aux-col);  color: #fff; }}
.step-body {{ flex: 1; min-width: 0; }}
.step-desc {{ font-size: 14px; line-height: 1.5; margin-bottom: 6px; }}
.chips {{ display: flex; gap: 5px; flex-wrap: wrap; }}
.chip {{
  font-size: 10px; font-weight: 700; letter-spacing: .04em;
  padding: 2px 7px; border-radius: 3px; white-space: nowrap;
}}
.chip-explicit-nothing    {{ background: #FDEAEA; color: var(--nothing-col); border: 1px solid #F4C0BB; }}
.chip-explicit-some       {{ background: #FEF3E0; color: var(--some-col);    border: 1px solid #F0D080; }}
.chip-explicit-everything {{ background: #E8F7EE; color: var(--everything-col); border: 1px solid #B0D8BE; }}
.chip-explicit-blank      {{ background: var(--bg); color: var(--muted); border: 1px solid var(--border); }}
.chip-main {{ background: #E8EDFC; color: var(--main-col); border: 1px solid #C0CCEE; }}
.chip-aux  {{ background: #F0EAF8; color: var(--aux-col);  border: 1px solid #CCBDE0; }}
:root[data-theme="dark"] .chip-explicit-nothing    {{ background: #2E1A1A; border-color: #5A2828; }}
:root[data-theme="dark"] .chip-explicit-some       {{ background: #2A2010; border-color: #5A4410; }}
:root[data-theme="dark"] .chip-explicit-everything {{ background: #182A1E; border-color: #2D5438; }}
:root[data-theme="dark"] .chip-explicit-blank      {{ background: var(--bg); }}
:root[data-theme="dark"] .chip-main {{ background: #182040; border-color: #2A3870; }}
:root[data-theme="dark"] .chip-aux  {{ background: #20183A; border-color: #3A2A60; }}
@media(prefers-color-scheme:dark) {{
  .chip-explicit-nothing    {{ background: #2E1A1A; border-color: #5A2828; }}
  .chip-explicit-some       {{ background: #2A2010; border-color: #5A4410; }}
  .chip-explicit-everything {{ background: #182A1E; border-color: #2D5438; }}
  .chip-explicit-blank      {{ background: var(--bg); }}
  .chip-main {{ background: #182040; border-color: #2A3870; }}
  .chip-aux  {{ background: #20183A; border-color: #3A2A60; }}
}}
.chip-comment {{
  background: var(--bg); color: var(--muted);
  border: 1px solid var(--border); font-style: normal;
  max-width: 340px; white-space: normal; line-height: 1.3;
}}
.chip-kw {{
  background: #FFF8E6; color: #8B6000; border: 1px solid #E8D080;
  font-style: italic;
}}
:root[data-theme="dark"] .chip-kw {{ background: #251C00; color: #D4A020; border-color: #4A3A00; }}
@media(prefers-color-scheme:dark) {{ .chip-kw {{ background: #251C00; color: #D4A020; border-color: #4A3A00; }} }}

/* ── S-probe (observation-judge verdict) chips ── */
.chip-probe-yes {{ background: #E8F7EE; color: var(--everything-col); border: 1px solid #B0D8BE; }}
.chip-probe-no  {{ background: #FDEAEA; color: var(--nothing-col);    border: 1px solid #F4C0BB; }}
:root[data-theme="dark"] .chip-probe-yes {{ background: #182A1E; border-color: #2D5438; }}
:root[data-theme="dark"] .chip-probe-no  {{ background: #2E1A1A; border-color: #5A2828; }}
@media(prefers-color-scheme:dark) {{
  .chip-probe-yes {{ background: #182A1E; border-color: #2D5438; }}
  .chip-probe-no  {{ background: #2E1A1A; border-color: #5A2828; }}
}}

/* ── Observations / judge section ── */
.vlm-section {{
  padding: 16px; border-top: 1px solid var(--border);
}}
.vlm-section-header {{
  font-size: 11px; font-weight: 700; text-transform: uppercase;
  letter-spacing: .08em; color: var(--muted); margin-bottom: 10px;
}}
.vlm-controls {{
  display: flex; flex-direction: column; gap: 6px; margin-bottom: 12px;
}}
.vlm-pill-group {{
  display: flex; flex-wrap: wrap; gap: 4px;
}}
.vlm-pill input[type="radio"] {{ position: absolute; opacity: 0; width: 0; height: 0; }}
.vlm-pill label {{
  display: inline-block; padding: 3px 9px; border-radius: 3px;
  font-size: 11px; font-weight: 600; cursor: pointer;
  background: var(--bg); border: 1px solid var(--border); color: var(--muted);
  user-select: none; transition: background .1s, color .1s, border-color .1s;
}}
.vlm-pill label:hover {{ color: var(--text); border-color: var(--muted); }}
.vlm-pill input[type="radio"]:checked + label {{
  background: var(--accent); color: #fff; border-color: var(--accent);
}}
.vlm-pill.disabled label {{ opacity: 0.4; cursor: default; }}
.vlm-pill.disabled label:hover {{ color: var(--muted); border-color: var(--border); }}
.vlm-no-data {{
  font-size: 13px; color: var(--muted); font-style: italic;
}}
.lvo-sub-header {{
  font-size: 10px; font-weight: 700; text-transform: uppercase;
  letter-spacing: .06em; color: var(--muted);
  margin: 12px 0 5px;
}}
.lvo-text {{
  font-size: 13px; line-height: 1.6; color: var(--muted);
  white-space: pre-wrap; word-wrap: break-word;
  overflow-y: auto; max-height: 300px;
  background: var(--bg); border: 1px solid var(--border);
  border-radius: var(--radius); padding: 12px;
}}

/* ── Lightbox ── */
#lightbox {{
  display: none; position: fixed; inset: 0; z-index: 500;
  background: rgba(0,0,0,.8); align-items: center; justify-content: center;
  cursor: zoom-out;
}}
#lightbox.open {{ display: flex; }}
#lightbox img {{ max-width: 90vw; max-height: 90vh; object-fit: contain; }}
</style>

<!-- Nav -->
<div id="nav">
  <button class="nav-btn" id="prev-btn" onclick="go(-1)" disabled>&#8592;</button>
  <div id="nav-title">
    Reasoning Steps <span class="ro-badge">read-only</span>
  </div>
  <div id="nav-spacer"></div>
  <div id="nav-pos"></div>
  <button class="nav-btn" id="next-btn" onclick="go(1)">&#8594;</button>
  <button id="theme-btn" onclick="toggleTheme()" title="Toggle theme">◐</button>
</div>

<!-- Content -->
<div id="content">

  <!-- Instructions (open by default) -->
  <details id="instructions" open>
    <summary>Instructions for annotating</summary>
    <div id="instructions-body">
      <ul>
        <li>Make a list of the required reasoning steps, as decomposed as possible without sounding overly programmatic.
          <ul>
            <li>"the door is locked and the sun is setting" → two separate steps.</li>
            <li>"the duck has a hat" + "the other duck has a hat" → "both ducks have hats".</li>
          </ul>
        </li>
        <li>For each step, annotate whether things in that step are explicitly mentioned in the question/options:
          <ul>
            <li><strong>NOTHING</strong> — nothing in that step is mentioned.</li>
            <li><strong>SOME_THINGS</strong> — some things are mentioned but not all.</li>
            <li><strong>EVERYTHING</strong> — all things are mentioned.</li>
          </ul>
        </li>
        <li>Annotate whether each step is on a <strong>main path</strong> or <strong>auxiliary path</strong>.
          <ul>
            <li>If there's only one path, it's the main path.</li>
            <li>If there are two paths, pick the one sufficient on its own as main; the other is auxiliary.</li>
            <li>If both are sufficient on their own, the shorter one is main.</li>
            <li>If neither is sufficient on its own, they're one path — main.</li>
          </ul>
        </li>
        <li>Special comment keywords: <span class="kw">SYNTHESIS_STEP</span> for final synthesizing steps (may downweight in count); <span class="kw">OBVIOUS_KNOWLEDGE</span> for easy commonsense word-association steps; <span class="kw">RELATIONSHIP_RECOGNITION</span> for steps that just state a relationship implied by the previous step.</li>
      </ul>
    </div>
  </details>

  <!-- Question card injected here -->
  <div id="q-mount"></div>

</div>

<!-- Lightbox -->
<div id="lightbox" onclick="closeLightbox()">
  <img id="lightbox-img" src="" alt="full size" />
</div>

<script>
const ENTRIES  = {entries_json};
const VLM_META = {vlm_meta_json};

let idx = 0;
let showReasoning = false;
let showId = false;
let lvoKey   = null;
let lvoTrial = 0;

const SPECIAL_KWS = ['SYNTHESIS_STEP','OBVIOUS_KNOWLEDGE','RELATIONSHIP_RECOGNITION'];

function esc(s) {{
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}}

function explicitClass(v) {{
  if (v === 'NOTHING')     return 'chip-explicit-nothing';
  if (v === 'SOME_THINGS') return 'chip-explicit-some';
  if (v === 'EVERYTHING')  return 'chip-explicit-everything';
  return 'chip-explicit-blank';
}}
function explicitLabel(v) {{ return v || '—'; }}

function commentChips(comment) {{
  if (!comment) return '';
  const parts = comment.split(/\\s+/);
  let kws = [], rest = [];
  for (const p of parts) {{
    if (SPECIAL_KWS.includes(p)) kws.push(p);
    else rest.push(p);
  }}
  let html = '';
  for (const kw of kws) html += `<span class="chip chip-kw">${{esc(kw)}}</span>`;
  const remaining = rest.join(' ').trim();
  if (remaining) html += `<span class="chip chip-comment">${{esc(remaining)}}</span>`;
  return html;
}}

// The judge trial ({{reasoning, attempted}}) for the current VLM + trial selection,
// or null if unavailable / errored.
function currentJudgeTrial() {{
  const e = ENTRIES[idx];
  if (!lvoKey) return null;
  const trials = e.judge && e.judge[lvoKey];
  if (!trials) return null;
  const t = trials[lvoTrial];
  if (!t || t === 'ERROR' || !Array.isArray(t.attempted)) return null;
  return t;
}}

function isVisualStep(s) {{
  return (s.description || '').startsWith('Visual: ');
}}

function renderSteps() {{
  const e = ENTRIES[idx];
  const judge = currentJudgeTrial();
  const attempted = judge ? judge.attempted : null;
  let visualIdx = 0;

  const html = e.steps.length === 0
    ? '<p class="steps-empty">No steps annotated.</p>'
    : e.steps.map((s, i) => {{
        const pathCls  = s.path_type === 'AUX_PATH' ? 'aux' : 'main';
        const pathChip = s.path_type === 'AUX_PATH'
          ? '<span class="chip chip-aux">AUX PATH</span>'
          : '<span class="chip chip-main">MAIN PATH</span>';

        let probeChip = '';
        if (isVisualStep(s)) {{
          const a = (attempted && visualIdx < attempted.length) ? attempted[visualIdx] : null;
          visualIdx++;
          if (a === 'yes')      probeChip = '<span class="chip chip-probe-yes">S-probe: YES attempted</span>';
          else if (a === 'no')  probeChip = '<span class="chip chip-probe-no">S-probe: NOT attempted</span>';
        }}

        return `
        <div class="step-row ${{pathCls}}">
          <div class="step-num">${{i+1}}</div>
          <div class="step-body">
            <div class="step-desc">${{esc(s.description)}}</div>
            <div class="chips">
              <span class="chip ${{explicitClass(s.explicit_in_question)}}">${{esc(explicitLabel(s.explicit_in_question))}}</span>
              ${{pathChip}}
              ${{probeChip}}
              ${{commentChips(s.comment)}}
            </div>
          </div>
        </div>`;
      }}).join('');

  document.getElementById('steps-mount').innerHTML = html;
}}

function renderLvo() {{
  const e        = ENTRIES[idx];
  const result   = document.getElementById('lvo-result');
  const judgeEl  = document.getElementById('judge-result');
  const controls = document.getElementById('lvo-controls');
  if (!result) return;

  const availModels = VLM_META.filter(m => e.list_obs && e.list_obs[m.key] && e.list_obs[m.key].length > 0);

  if (controls) {{
    if (availModels.length === 0) {{
      controls.innerHTML = '';
    }} else {{
      const modelPills = availModels.map(m =>
        `<span class="vlm-pill">` +
        `<input type="radio" name="lvo-model" id="lvo-m-${{m.key}}" value="${{m.key}}"` +
        ` ${{lvoKey === m.key ? 'checked' : ''}} onchange="setLvoModel('${{m.key}}')" >` +
        `<label for="lvo-m-${{m.key}}">${{esc(m.label)}}</label></span>`
      ).join('');
      const trialPills = [0,1,2,3].map(t =>
        `<span class="vlm-pill">` +
        `<input type="radio" name="lvo-trial" id="lvo-t-${{t}}" value="${{t}}"` +
        ` ${{lvoTrial === t ? 'checked' : ''}} onchange="setLvoTrial(${{t}})" >` +
        `<label for="lvo-t-${{t}}">Trial ${{t+1}}</label></span>`
      ).join('');
      controls.innerHTML =
        `<div class="vlm-pill-group">${{modelPills}}</div>` +
        `<div class="vlm-pill-group">${{trialPills}}</div>`;
    }}
  }}

  // Observations
  if (!lvoKey || !e.list_obs || !e.list_obs[lvoKey]) {{
    result.innerHTML = '<p class="vlm-no-data">No observations available.</p>';
  }} else {{
    const t = e.list_obs[lvoKey][lvoTrial] || e.list_obs[lvoKey][0];
    result.innerHTML = `<div class="lvo-text">${{esc(t.text)}}</div>`;
  }}

  // Observation-judge reasoning
  if (judgeEl) {{
    const jt = currentJudgeTrial();
    if (jt) {{
      judgeEl.innerHTML = `<div class="lvo-text">${{esc(jt.reasoning)}}</div>`;
    }} else {{
      const jtrials = e.judge && e.judge[lvoKey];
      const raw = jtrials ? jtrials[lvoTrial] : null;
      judgeEl.innerHTML = raw === 'ERROR'
        ? '<p class="vlm-no-data">Judge errored on this trial.</p>'
        : '<p class="vlm-no-data">No judge output for this selection.</p>';
    }}
  }}

  // Step badges depend on the same selection.
  renderSteps();
}}

function setLvoModel(key) {{
  lvoKey = key;
  renderLvo();
}}

function setLvoTrial(t) {{
  lvoTrial = t;
  renderLvo();
}}

function render() {{
  const e = ENTRIES[idx];
  showReasoning = false; showId = false;

  const lvoAvail = VLM_META.filter(m => e.list_obs && e.list_obs[m.key] && e.list_obs[m.key].length > 0);
  lvoKey   = lvoAvail.length > 0 ? lvoAvail[0].key : null;
  lvoTrial = 0;

  const mainCount = e.steps.filter(s => (s.path_type || 'MAIN_PATH') === 'MAIN_PATH').length;
  const auxCount  = e.steps.filter(s => s.path_type === 'AUX_PATH').length;
  const stepCountLabel = auxCount > 0
    ? `MAIN_PATH = ${{mainCount}}, AUX_PATH = ${{auxCount}}`
    : `MAIN_PATH = ${{mainCount}}`;

  const imgHtml = e.image
    ? `<img src="${{e.image}}" onclick="openLightbox('${{e.image}}')" title="Click to enlarge" />`
    : '';

  document.getElementById('q-mount').innerHTML = `
    <div class="q-card">
      <div class="q-header">
        <div class="q-image-col">
          ${{imgHtml}}
          <span class="source-badge source-${{e.source}}">${{esc(e.source)}}</span>
        </div>
        <div class="q-info-col">
          <div class="q-text">${{esc(e.question)}}</div>
          <div class="option-row correct">
            <span class="option-label">Correct</span>
            <span>${{esc(e.correct)}}</span>
          </div>
          <div class="option-row incorrect">
            <span class="option-label">Incorrect</span>
            <span>${{esc(e.incorrect)}}</span>
          </div>
          <div class="toggle-row">
            <button class="toggle-btn" id="reasoning-btn" onclick="togglePanel('reasoning')">Show reasoning</button>
            <button class="toggle-btn" id="id-btn" onclick="togglePanel('id')">Show L3 ID</button>
          </div>
          <div class="hidden-panel" id="reasoning-panel">${{esc(e.reasoning)}}</div>
          <div class="id-panel" id="id-panel">${{esc(e.id)}}</div>
        </div>
      </div>
      <div class="steps-section">
        <div class="steps-header">Reasoning steps (${{stepCountLabel}})</div>
        <div id="steps-mount"></div>
      </div>
      <div class="vlm-section">
        <div class="vlm-section-header">List Visual Observations &amp; S-probe judge</div>
        <div class="vlm-controls" id="lvo-controls"></div>
        <div class="lvo-sub-header">Observations</div>
        <div id="lvo-result"></div>
        <div class="lvo-sub-header">Observation-judge reasoning</div>
        <div id="judge-result"></div>
      </div>
    </div>`;

  document.getElementById('nav-pos').textContent = `${{idx + 1}} / ${{ENTRIES.length}}`;
  document.getElementById('prev-btn').disabled = idx === 0;
  document.getElementById('next-btn').disabled = idx === ENTRIES.length - 1;

  renderSteps();
  renderLvo();
}}

function go(dir) {{
  idx = Math.max(0, Math.min(ENTRIES.length - 1, idx + dir));
  render();
  window.scrollTo(0, 0);
}}

function togglePanel(which) {{
  if (which === 'reasoning') {{
    showReasoning = !showReasoning;
    document.getElementById('reasoning-panel').style.display = showReasoning ? 'block' : 'none';
    document.getElementById('reasoning-btn').textContent = showReasoning ? 'Hide reasoning' : 'Show reasoning';
  }} else {{
    showId = !showId;
    document.getElementById('id-panel').style.display = showId ? 'block' : 'none';
    document.getElementById('id-btn').textContent = showId ? 'Hide L3 ID' : 'Show L3 ID';
  }}
}}

function openLightbox(src) {{
  document.getElementById('lightbox-img').src = src;
  document.getElementById('lightbox').classList.add('open');
}}
function closeLightbox() {{
  document.getElementById('lightbox').classList.remove('open');
}}
document.addEventListener('keydown', e => {{
  if (e.key === 'ArrowLeft')  go(-1);
  if (e.key === 'ArrowRight') go(1);
  if (e.key === 'Escape')     closeLightbox();
}});

let currentTheme = null;
function toggleTheme() {{
  if (!currentTheme) {{
    const mq = window.matchMedia('(prefers-color-scheme: dark)');
    currentTheme = mq.matches ? 'dark' : 'light';
  }}
  currentTheme = currentTheme === 'dark' ? 'light' : 'dark';
  document.documentElement.setAttribute('data-theme', currentTheme);
}}

render();
</script>
'''

with open(OUT_PATH, 'w') as f:
    f.write(HTML)
print(f'Written to {OUT_PATH}')
print(f'Total entries: {len(entries)}')
