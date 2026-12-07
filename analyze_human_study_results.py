"""
analyze_human_study_results.py

Reads every human_outputs-seed*-*-*.json in HumanStudyResults/ and prints a
CSV-style table comparing human accuracy vs. Gemini 2.5 Pro accuracy across
four question subsets: HumanGen L3, HumanGen L1+2, AIGen L3, AIGen L1+2.

Flip flag does NOT affect scoring: pred is always stored as the original
option key ('A'/'B'), regardless of display order.
"""
import os
import sys
import glob
import json

sys.path.insert(0, os.path.dirname(__file__))
from data_utils import (load_HumanGen_data, load_AIGen_data,
                        load_HumanGen_vlm_outputs, load_AIGen_vlm_outputs)

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR  = os.path.join(SCRIPT_DIR, 'HumanStudyResults')
GEMINI_MODEL = 'gemini-2.5-pro'

# ── Load all question data ────────────────────────────────────────────────────
(_, _, hg_l3_q, hg_l12_q, _) = load_HumanGen_data(ignore_status=False)
(_, _, ai_l3_q, ai_l12_q, _) = load_AIGen_data(ignore_status=False)

# ── Load Gemini outputs ───────────────────────────────────────────────────────
hg_l3_gem,  hg_l12_gem  = load_HumanGen_vlm_outputs(GEMINI_MODEL)
ai_l3_gem,  ai_l12_gem  = load_AIGen_vlm_outputs(GEMINI_MODEL)

def correct_answer(qid):
    if qid.startswith('HumanGen-L3-'):
        return hg_l3_q[qid]['correct_answer']
    if qid.startswith('HumanGen-L'):
        return hg_l12_q[qid]['correct_answer']
    if qid.startswith('AIGen-L3-'):
        return ai_l3_q[qid]['correct_answer']
    if qid.startswith('AIGen-L'):
        return ai_l12_q[qid]['correct_answer']
    raise KeyError(f'Unknown question id format: {qid}')

def gemini_credit(qid):
    """Returns agg_credit or None if not found / errored."""
    if qid.startswith('HumanGen-L3-'):
        out = hg_l3_gem
    elif qid.startswith('HumanGen-L'):
        out = hg_l12_gem
    elif qid.startswith('AIGen-L3-'):
        out = ai_l3_gem
    elif qid.startswith('AIGen-L'):
        out = ai_l12_gem
    else:
        return None
    if qid not in out:
        return None
    entry = out[qid]
    if '_status' in entry and entry['_status']:
        return None
    return entry['agg_credit']

def acc_str(n_correct, n_total):
    if n_total == 0:
        return '"—"'
    pct = 100.0 * n_correct / n_total
    return f'"{pct:.0f}% ({n_correct}/{n_total})"'

# ── Process each file ─────────────────────────────────────────────────────────
files = sorted(glob.glob(os.path.join(RESULTS_DIR, 'human_outputs-seed*-*-*.json')))

if not files:
    print(f'No matching files found in {RESULTS_DIR}')
    sys.exit(0)

SUBSETS = ['HumanGen L3', 'HumanGen L1+2', 'AIGen L3', 'AIGen L1+2']

def classify(qid):
    if qid.startswith('HumanGen-L3-'):  return 'HumanGen L3'
    if qid.startswith('HumanGen-L'):    return 'HumanGen L1+2'
    if qid.startswith('AIGen-L3-'):     return 'AIGen L3'
    if qid.startswith('AIGen-L'):       return 'AIGen L1+2'
    return None

# Header
header_cols = ['"File"'] + [f'"{s}"' for s in SUBSETS]
print(','.join(header_cols))

total_h_correct = {s: 0   for s in SUBSETS}
total_h_total   = {s: 0   for s in SUBSETS}
total_g_credit  = {s: 0.0 for s in SUBSETS}
total_g_valid   = {s: 0   for s in SUBSETS}

for fpath in files:
    basename = os.path.basename(fpath)
    outputs  = json.load(open(fpath))

    # Bucket questions
    buckets = {s: [] for s in SUBSETS}
    for qid in outputs:
        s = classify(qid)
        if s:
            buckets[s].append(qid)

    cells = []
    for s in SUBSETS:
        ids = buckets[s]

        # Human accuracy
        n_h = sum(1 for qid in ids if outputs[qid]['pred'] == correct_answer(qid))
        human_str = f'{round(100*n_h/len(ids))}% ({n_h}/{len(ids)})' if ids else '—'
        total_h_correct[s] += n_h
        total_h_total[s]   += len(ids)

        # Gemini accuracy (exclude missing/errored)
        valid = [(qid, c) for qid in ids if (c := gemini_credit(qid)) is not None]
        n_g = sum(c for _, c in valid)
        n_g_str = f'{n_g:.2f}'.rstrip('0').rstrip('.')
        gemini_str = f'{round(100*n_g/len(valid))}% ({n_g_str}/{len(valid)})' if valid else '—'
        total_g_credit[s] += n_g
        total_g_valid[s]  += len(valid)

        cells.append(f'"{human_str} [G-2.5-Pro {gemini_str}]"')

    print(','.join([f'"{basename}"'] + cells))

    def print_missed(label, missed, q_lookup):
        if not missed:
            return
        print(f'  Missed {label} ({len(missed)}):')
        for qid in missed:
            q = q_lookup[qid]
            print(f'    {qid}: {q["question"]}')
            for k, v in q['options'].items():
                print(f'      {k}: {v}')

    print_missed('HumanGen L3', [qid for qid in buckets['HumanGen L3']
                                  if outputs[qid]['pred'] != correct_answer(qid)], hg_l3_q)
    print_missed('AIGen L3',    [qid for qid in buckets['AIGen L3']
                                  if outputs[qid]['pred'] != correct_answer(qid)], ai_l3_q)
    print()

# ── Aggregate row ─────────────────────────────────────────────────────────────
agg_cells = []
for s in SUBSETS:
    nh, nt = total_h_correct[s], total_h_total[s]
    human_str  = f'{round(100*nh/nt)}% ({nh}/{nt})' if nt else '—'
    ng, nv = total_g_credit[s], total_g_valid[s]
    ng_str     = f'{ng:.2f}'.rstrip('0').rstrip('.')
    gemini_str = f'{round(100*ng/nv)}% ({ng_str}/{nv})' if nv else '—'
    agg_cells.append(f'"{human_str} [G-2.5-Pro {gemini_str}]"')
print(','.join(['"TOTAL"'] + agg_cells))
