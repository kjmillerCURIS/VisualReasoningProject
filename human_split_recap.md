# Human Subject Dataset Split — Recap

## Overview

`split_datasets_for_human_subjects.py` builds six `HumanSubject-<split_id>/` folders,
each ready to be opened in the web UI by a human subject.  Run it from this directory:

```
python3 split_datasets_for_human_subjects.py
```

---

## Key Concepts

| Term | Meaning |
|------|---------|
| `image_id` | Identifies an image (e.g. `000716349`) |
| `l3_id` | Identifies an L3 (complex) question |
| `l12_id` | Identifies an L1 or L2 (sub-) question |
| `l3_to_image` | `dict[l3_id -> image_id]` |
| `l3_to_l12s` | `dict[l3_id -> list[l12_id]]` |

---

## Part 1: Generators

### `split_pair_generator(num_l3s_per_pair, l3_to_image)`
Yields lists of `num_l3s_per_pair` L3 IDs with no repeated images per batch.
Cycles through all IDs before reshuffling (non-overlapping over time).
Falls back to an arbitrary pick only if image-conflict is unavoidable.

### `split_ids_generator(K, N3, N12, l3_to_image, l3_to_l12s)`
Yields `K` splits (K must be even), each `{'L3': [...N3 ids...], 'L12': [...≤N12 ids...]}`.

Splits are paired: within each pair the two subjects get disjoint halves of a shared
`2*N3` L3 pool, and each subject's L12s come from the *other* subject's L3s.
This guarantees **no subject ever sees both an L3 and its associated L1/L2s**.

L12 sampling: round-robin across buckets (one per paired L3) until N12 reached,
or all available if total ≤ N12.

---

## Part 2: Data Loaders

### Hardcoded globals
- `KEPT_PIXMOCAP_PATHS` — four `kept_pixmocap.json` files under `FullAIGenData/`
- `HUMAN_GEN_DIRS` — five `outputs_kevin_v1_*/human_generated` folders

### `load_AIGen_data()`
Loads from `KEPT_PIXMOCAP_PATHS` + `FullAIGenData/examples_5_12/`.

| ID format | Example |
|-----------|---------|
| l3_id | `AIGen-L3-000716349-0` |
| l12_id | `AIGen-L1-000716349-0-3` |

Returns 153 L3s and 1219 L12s (all L3s have L12s).

### `load_HumanGen_data()`
Loads from `HUMAN_GEN_DIRS`. Each folder contains `<image_id>-<qnum>-output.json`
(L3) and `<image_id>-<qnum>-output-L1L2.json` (L12s). Images live in `all_images/`.

| ID format | Example |
|-----------|---------|
| l3_id | `HumanGen-L3-000021762-0` |
| l12_id | `HumanGen-L2-000021762-0-1` |

Returns 47 L3s and 375 L12s (all L3s have L12s).

---

## Part 2: Split Generation

### Parameters
| | AI-generated | Human-generated | Per subject total |
|--|--|--|--|
| L3 questions | 20 | 10 | **30** |
| L12 questions | 60 | 30 | **90** |
| **Total** | 80 | 40 | **120** |

K = 6 subjects. Split IDs: `0-0`, `0-1`, `1-0`, `1-1`, `2-0`, `2-1`.

Questions are shuffled randomly within each split. Each split gets 60 unique images.

### Output per split
```
HumanSubject-<split_id>/
  questions-<split_id>.json   # 120 shuffled questions
  images-<split_id>/          # all referenced images
  app.js
  index.html
  style.css
```

Question JSON entry format:
```json
{
  "id":         "AIGen-L3-000716349-0",
  "image_base": "000716349.png",
  "question":   "...",
  "options":    { "A": "...", "B": "..." },
  "flip":       true
}
```
`flip` is randomly sampled and only affects display order in the UI.

---

## Part 2: WebUI Modifications

### `images-*` directory
`app.js` now scans for any directory matching `images-*` (same pattern as `questions-*.json`),
instead of the hardcoded `images/` name.

### Break screens
After every 20 questions, the UI shows a full-screen break page (purple gradient background)
telling the subject to stand up and stretch. A "Let's Keep Going" button resumes the task.
Breaks trigger at question boundaries 20, 40, 60, 80, 100 (i.e. when `currentIdx % 20 === 0`
after the Next button is clicked).

---

## Utility: `overlapGen_visualizer.py`

For every image that has human-generated questions, the corresponding AI-generated question
(in `../generated/suitable/<image_id>-0-output.json` relative to the `human_generated` dir)
hasn't been manually reviewed. This script visualizes all of them for quick review.

```bash
python3 overlapGen_visualizer.py --vis-dir <output_dir>
```

Produces one PNG per unique image (image on left, full question JSON on right — including
`correct_answer` and `reasoning`) plus a `paths.json` listing all source json absolute paths.
Covers all 5 `HUMAN_GEN_DIRS`; deduplicates images that appear in multiple human-gen folders.
Found **30 unique images** across the 5 dirs.

---

## Utility: `visualize_l1l2_stats.py`

Histograms of L1+L2 counts per L3, plus an interactive category sampler.

```bash
python3 visualize_l1l2_stats.py
```

**What it does:**

1. **AIGen histogram** — one bar per unique L1+L2 count value; bin width = 1.
2. **HumanGen histogram** — same, but L3s sharing an image are fractionally weighted
   (`weight = 1 / n_l3s_for_that_image`) so each image contributes equally.
3. **Interactive loop** — after the plot window is closed:
   - `AI` → sample a random AIGen L3 and print a category breakdown table
   - `Human` → same for HumanGen
   - `quit` → exit

The category table shows all 15 possible categories in fixed sorted order (zeroes shown
as `—`), with raw count and percentage. Column headers are the category names.

All 15 categories: `action`, `color`, `counting`, `emotion`, `fine_grained`,
`functional`, `interactional`, `localization`, `object_recognition`, `ocr`,
`orientation`, `scene_state`, `social/emotional`, `spatial`, `texture_material`.

---

## Refactor: `data_utils.py`

Path globals and data loaders extracted from `split_datasets_for_human_subjects.py` into a
standalone `data_utils.py` so multiple scripts can import them without circular dependencies.

**Exports:** `SCRIPT_DIR`, `FULLAI_BASE`, `KEPT_PIXMOCAP_PATHS`, `HUMAN_GEN_DIRS`,
`load_AIGen_data()`, `load_HumanGen_data()`

`split_datasets_for_human_subjects.py` now imports from `data_utils` and re-exports the
loader functions, so existing imports from other scripts continue to work unchanged.

---

## Utility: `universal_vlm_inference_pipeline.py`

Runs VLM inference over any combination of dataset and question level.

```bash
python3 universal_vlm_inference_pipeline.py <question_source> <level> <num_workers> [flags]
# question_source:   HumanGen | AIGen
# level:             L3 | L12
# num_workers:       number of parallel worker processes
# --mock:            use RNG instead of real VLMs (for debugging)
# --no-moonshot:     skip moonshotai.kimi-k2.5 (it is slow)
# --L1L2-oracle:     replace image with ground-truth L1/L2 QA context (L3 only)
# --L1L2-oracle-img: add ground-truth L1/L2 QA context alongside the image (L3 only)
```

**Evaluation modes:**

| Command | Image | Caption | L1/L2 context | Output dir | Basename suffix |
|---------|-------|---------|---------------|------------|-----------------|
| `... L3` | ✓ | — | — | `L3/` | *(none)* |
| `... L12` | ✓ | — | — | `L12/` | *(none)* |
| `... L3 --L1L2-oracle` | — | — | ✓ | `L3-oracle/` | `-oracle` |
| `... L3 --L1L2-oracle-img` | ✓ | — | ✓ | `L3-oracle-img/` | `-oracle-img` |
| `... L3 --L1L2-oracle-cap` | — | ✓ | ✓ | `L3-oracle-cap/` | `-oracle-cap` |
| `... L3 --L1L2-oracle-img-cap` | ✓ | ✓ | ✓ | `L3-oracle-img-cap/` | `-oracle-img-cap` |

The four oracle flags are mutually exclusive and only valid with `level=L3`.

**Oracle prompt format:**
L1/L2 QA pairs are shuffled independently per trial and rendered as:
```
Question: <question text>
Correct Answer: <correct option text>
Incorrect Answer: <incorrect option text>
```
For `--L1L2-oracle-img-cap`, a caption line is inserted before the L1/L2 block:
```
Here is a detailed caption for the image: "<PixMo-Cap caption>".
```
The full oracle text ends with `Based on the above, answer this question:` followed by the L3 question + options.
For image modes, the image is the first content block (same order as regular runs).
NOT_CRITICAL / LOW_QUALITY L1/L2 questions are excluded.
Captions are loaded from the PixMo-Cap parquets via `load_pixmocap_captions()` in `data_utils.py`.

**Output directory:** `UniversalVLMInferenceResults/<question_source>/<level_dir>/`
(`-MOCK` suffix appended when `--mock` is used)

**Multiprocessing design:**
- One `Pool(processes=num_workers)` per model, created with an `initializer` that calls
  `setup_model()` once per worker process — clients are never recreated between batches.
- Tasks are dispatched in batches of `SAVE_FREQ_PER_WORKER × num_workers` (default: 3×N).
- After each batch completes, results are appended to the model's `.jsonl` file before
  the next batch starts — a single results file per model, no sharding needed.
- Already-cached results (present in the `.jsonl`) are skipped on re-runs.

**Output per model:** `full_results/<safe_model_name>[<suffix>].jsonl` — one JSON object per line,
keyed by `example_id` (the L3 or L12 id string).

After all models finish: a grid heatmap and `acc_table.csv` are written to the result directory.
Per-example image visualizations are also generated for non-oracle runs.

---

---

## Analysis: A/B Category Analysis

Script: `ab_analysis.py` (scratchpad)

For each category, split L3s (Gemini 2.5 Pro) into:
- **Group A**: L3s with ≥1 L1/L2 of that category
- **Group B**: L3s with no L1/L2s of that category

Computes image-weighted L3 accuracy in each group. HumanGen rows with n_A ≤ 5 or n_B ≤ 5 are filtered.

**Key HumanGen results (Gemini 2.5 Pro):**

| Category | Acc_A | n_A | Acc_B | n_B |
|----------|-------|-----|-------|-----|
| Scene State | 70.4% | 27 | 29.6% | 20 |
| Interactional | 80.0% | 10 | 50.0% | 37 |
| Counting | 45.0% | 13 | 66.0% | 34 |
| Fine-Grained | ~30% | ~15 | ~65% | ~32 |

**Interpretation caveat:** A/B is a *selection effect*, not a causal one — L3s with scene_state L1/2s are simply different kinds of images than those without.

**Time-of-day sub-analysis:**
- 14 questions contain "early morning" or "late afternoon"
- 36% weighted L3 accuracy (very low)
- Almost all have orientation + scene_state + spatial in category vectors
- These dominate the orientation group-A pool (12/18 orientation-A questions are TOD)
- Gemini inconsistently answers TOD questions (same question → different credits across evaluations)

---

## Analysis: Potemkin Regression

Script: `potemkin_finder.py`

**Setup:**
- Near-perfect stratum S: L3s where avg L1/L2 accuracy ≥ 95%
- Response (soft label): `potemkin_score = 1 - agg_credit` (0 = correctly answered, 1 = full potemkin)
- Features: one of three featurizations of the L1/L2 category vector — presence, proportion, or count
- Image weighting: each L3 weighted by `1 / (total L3s for its image)` to prevent images with many L3s from dominating
- Model: `SoftLabelLogisticRegression` — a custom sklearn-compatible wrapper around `LogisticRegression` that handles soft labels via the duplication trick (each example split into a hard-label-1 copy and a hard-label-0 copy weighted by `y_soft` and `1 - y_soft`)
- Regularization: C tuned via leave-one-image-out cross-validation (`GridSearchCV` + `LeaveOneGroupOut`, 76 log-spaced candidates from 1e-6 to 1e9)
- CV metric: Brier score (MSE of predicted probability vs. soft label; predicting 0.5 for a 0.5 label scores as perfect)
- Weights L2-normalized before heatmap display

**HumanGen Brier scores and |S| by model (proportion features):**

| Model | \|S\| | Best C | Brier MSE |
|-------|-------|--------|-----------|
| Qwen3-VL 235B | 30 | 1e+04 | 0.1884 |
| Gemma-3 12B | 12 | 1e+08 | 0.1425 |
| Llama3.2 11B | 15 | 2.51e+07 | 0.1794 |
| Llama4 Scout | 17 | 2.51e+03 | 0.1942 |
| Llama4 Maverick | 19 | 6.31e+03 | 0.1651 |
| Claude Haiku 4.5 | 15 | 251 | 0.1881 |
| Claude Sonnet 4.5 | 19 | 1e+08 | 0.1785 |
| Claude Opus 4.1 | 19 | 0.251 | 0.2461 |
| Gemini 2.5 Pro | 28 | 1e+05 | 0.1833 |
| Nemotron 12B | 0 | — | — |
| Palmyra 7B | 0 | — | — |
| Pixtral Large | 0 | — | — |
| Nova Pro | 0 | — | — |
| Nova 2 Pro | 0 | — | — |

Models with \|S\| = 0 never achieve near-perfect L1/L2 accuracy — they're excluded from the heatmap. Models with \|S\| < 10 (Gemma-3 4B, Gemma-3 27B) are also excluded.

**Key observations:**
- Claude Opus collapses to a near-null model (C = 0.25, all weights ~0) — with only 19 L3s across 17 images, LOIO-CV has ~1–2 examples per test fold and no generalizable pattern is found
- Sign patterns are broadly consistent within each model across featurization types (presence / proportion / count)
- Sign patterns are **inconsistent across models** for several categories: `color`, `interactional`, `localization`, `orientation`, `texture_material` flip sign between Gemini and Qwen
- `fine_grained` is the most consistent positive predictor (more Potemkin) across models with sufficient data
- `object_recognition` and `scene_state` tend to be negative (anti-Potemkin) but magnitude varies
- The category labels are noisy enough that results should be treated as exploratory

**Heatmap outputs:** `potemkin_heatmap_HumanGen_{presence,proportion,count}.png`
— columns = VLMs with \|S\| ≥ 10, rows = categories, cells = L2-normalized logistic regression weights; red = anti-Potemkin, blue = pro-Potemkin, purple = near-zero

**Featurization comparison — LOIO Brier MSE by model (lower = better):**

| Model | presence | proportion | count | best |
|-------|----------|------------|-------|------|
| Qwen3-VL 235B | 0.1478 | 0.1884 | **0.1456** | count |
| Gemma-3 12B | **0.1296** | 0.1425 | 0.2038 | presence |
| Llama3.2 11B | 0.1728 | 0.1794 | **0.1724** | count |
| Llama4 Scout | 0.1953 | 0.1942 | **0.1787** | count |
| Llama4 Maverick | **0.1327** | 0.1651 | 0.1540 | presence |
| Claude Haiku 4.5 | 0.1887 | **0.1881** | 0.1884 | proportion |
| Claude Sonnet 4.5 | 0.1516 | 0.1785 | **0.0750** | count |
| Claude Opus 4.1 | **0.2267** | 0.2461 | 0.2461 | presence |
| Gemini 2.5 Pro | 0.1474 | 0.1833 | **0.1026** | count |
| **avg** | **0.166** | **0.185** | **0.163** | |

Count wins most often (5/9) and has the best average, driven mainly by large gains on Claude Sonnet and Gemini. Presence wins 3/9. Proportion is consistently worst. Count is worse than presence for Gemma-3 12B and Claude Opus, so there is no universal winner.

---

## Analysis: Power Analysis

Script: `power_analysis.py` (scratchpad)

**Question:** How many total HumanGen L3s do we need to power the potemkin OLS regression?

**Assumptions:**
- Near-perfect fraction stays at ~60% (28/47 current)
- True effect sizes = current OLS estimates (conservative: we observed them in a noisy small-n sample)
- Non-centrality scales as λ(n) = t_obs × √(n / n_obs)
- α=0.05, target power=80%

**Results — n needed for 80% power:**

| Predictor | t_obs | Power now | n_near_perfect needed | Total L3s needed | Additional needed |
|-----------|-------|-----------|----------------------|-----------------|-------------------|
| scene_state | −2.71 | 70% | 34 | **58** | +11 |
| spatial | −2.29 | 56% | 45 | **76** | +29 |
| object_recognition | −2.01 | 46% | 57 | **96** | +49 |
| fine_grained | +1.86 | 40% | 67 | **113** | +66 |

**Power curve for 4 key predictors:**

| Total L3s | scene_state | fine_grained | spatial | object_rec |
|-----------|-------------|--------------|---------|------------|
| 47 (now) | 70% | 40% | 56% | 46% |
| 68 | 87% | 57% | 75% | 64% |
| 101 | 97% | 76% | 91% | 82% |
| 135 | 99% | 87% | 97% | 92% |

**Headline:** ~100 total HumanGen L3s (roughly +53 more) yields ~60 near-perfect L3s in the regression, powering all four most-promising predictors at ≥76%. To robustly power all four at ≥90%, aim for ~135 total L3s (+88 more, ~80 near-perfect in regression).

Note: "total L3s" = all HumanGen L3s; the regression is fit only on the near-perfect subset (~60% of total). So 100 total → ~60 regression observations; 135 total → ~80 regression observations.

Predictors with |t_obs| < 1.5 (action, color, counting, emotion, texture_material, orientation, social/emotional) would require n > 200–500 even if effects are real — likely noise or true nulls.

---

---

## Utility: `analyze_human_study_results.py`

Reads every `human_outputs-seed*-*-*.json` in `HumanStudyResults/` and prints a CSV-style table comparing human vs. Gemini 2.5 Pro accuracy across four question subsets.

```bash
python3 analyze_human_study_results.py
```

**Output:** one header row + one row per file, all cells quoted for easy spreadsheet paste.

**Columns:** File, HumanGen L3, HumanGen L1+2, AIGen L3, AIGen L1+2

**Cell format:** `{human_pct}% ({h_num}/{h_denom}) [G-2.5-Pro {gemini_pct}% ({g_num}/{g_denom})]`

**Scoring:**
- Human: binary (pred == correct_answer); flip flag is irrelevant — pred is always stored as original option key ('A'/'B')
- Gemini: partial credit (sum of agg_credit); Gemini errors excluded from denominator but NOT from human denominator
- No reweighting or class balancing

**Sample output (seed1111 splits):**

| File | HumanGen L3 | HumanGen L1+2 | AIGen L3 | AIGen L1+2 |
|------|-------------|---------------|----------|------------|
| seed1111-1-1 | 90% (9/10) [G: 38% (3.75/10)] | 97% (29/30) [G: 91% (27.25/30)] | 80% (16/20) [G: 100% (20/20)] | 100% (60/60) [G: 100% (60/60)] |
| seed1111-2-0 | 80% (8/10) [G: 72% (7.25/10)] | 90% (26/29) [G: 97% (28/29)] | 80% (16/20) [G: 100% (20/20)] | 93% (54/58) [G: 97% (56.5/58)] |

**Key observations:**
- Both humans score 80% on HumanGen L3 and AIGen L3 — the two datasets are similarly hard for humans
- Gemini dominates on AIGen L3 (100%) but struggles on HumanGen L3 (38–72%)
- L1/L2 questions are easier for both humans (~90–97%) and Gemini (~91–100%)

---

## Utility: `fetch_question.py`

Fetches the **full** question dict (including `correct_answer`, `reasoning`, `category`, etc.)
directly from the original source files — not from the sanitised `questions-*.json` in `HumanStudyWebUIs/`.

```bash
python3 fetch_question.py <question_id>
```

Also importable:

```python
from fetch_question import fetch_question
q = fetch_question('AIGen-L3-000582694-0')
```

**Return value depends on ID type:**
- **L3 ID** → `(l3_dict, {l12_id: l12_dict, ...})` — the L3 question plus all associated L1/L2s keyed by their IDs
- **L12 ID** → `l12_dict`

When called from the terminal, L3 IDs print a tree showing the L3 question followed by each associated L1/L2 with its ID. L12 IDs just pretty-print the dict.

Supports all six ID types:

| Example ID | Source file |
|------------|-------------|
| `AIGen-L3-<img>-0` | `FullAIGenData/outputs_*/generated/suitable/<img>-0-output.json` |
| `AIGen-L<1\|2>-<img>-0-<idx>` | `FullAIGenData/examples_5_12/*__<img>/level1_2_questions.json` |
| `HumanGen-L3-<img>-<qnum>` | `outputs_kevin_v1_*/human_generated/<img>-<qnum>-output.json` |
| `HumanGen-L<1\|2>-<img>-<qnum>-<idx>` | `outputs_kevin_v1_*/human_generated/<img>-<qnum>-output-L1L2.json` |

---

## UI: Dataset Browser (`dataset_browser/index.html`)

Visual improvements made to the full dataset browser:

- **Option label colors:** "Correct:" label is bright green (`#00c853`, bold); "Incorrect:" is bright red (`#ff1744`, semibold); "Reasoning:" is dark slate (`#111827`, medium weight).
- **Sticky column headers:** Rather than a `<thead>` that disappears on scroll, column headers are embedded directly inside the sticky `#shelf` element as a second row (`#col-headers`). The shelf is a flex column: `#shelf-top` (mode label + toggle button) above `#col-headers` (dark slate row of fixed-width `.ch` header spans). This ensures the headers remain visible without any `top` offset calculations.
  - Column widths: id=220px, img=160px, q=220px, correct=160px, incorrect=160px, reasoning=flex:1.

---

## Utility: `generate_mini_browser.py` + `mini_dataset_browser/`

Generates a self-contained copy of the dataset browser showing only 5 HumanGen + 5 AIGen examples.

```bash
python3 generate_mini_browser.py
```

Samples images at random (seed=99 for HumanGen, seed=42 for AIGen) with no repeated images.
Copies images and writes `data.js` into `mini_dataset_browser/`, then copies `index.html` from `dataset_browser/`.

**Current selections:**

| Source | Image IDs |
|--------|-----------|
| HumanGen | 000043603, 000248683, 000286641, 000395726, 000688354 |
| AIGen | 000095998, 000210042, 000241148, 000428858, 000582508 |

**Implementation note:** `data.js` has a trailing `;` after the JSON blob, so when reading it back the script strips with `.rstrip().rstrip(';')` before `json.loads()`.

---

## Analysis: Weighted Avg-of-Averages in `analyze_results.py`

Both helper functions that aggregate human study performance now use **question-count weighted averages** rather than simple means of per-file accuracies. This means a human study file with 15 questions receives 3× the weight of one with 5 questions.

**`_human_study_avg_of_avgs(l3_out, prefix, study_files)`** — VLM side:
- Collects `(acc_i, n_i)` per file, returns `(weighted_avg, total_n)`.

**`human_avg_n(prefix, q_dict)`** inside `make_combined_table` — human side:
- Same weighting scheme applied to human binary accuracy.

---

## Analysis: Coverage Histograms (`figs_v2/coverage_histograms.png`)

Shows how many L3 questions have been answered by 0, 1, 2, … humans, separately for HumanGen and AIGen.

Generated by a scratchpad script (`coverage_histograms.py`). Two-row figure: HumanGen on top, AIGen on bottom. X-axis: "Number of humans answering"; Y-axis: "Number of questions". Bins are raw frequencies (no normalization).

Human study files matched with glob `HumanStudyResults/human_outputs-seed*-*-*.json`. Total L3 counts from `data_utils.py` loaders used to determine the zero-coverage bar.

**Approximate distribution (second run, more data collected):**
- HumanGen: peaks at ~5 humans/question.
- AIGen: peaks at ~3 humans/question.

---

## Tool: AnnotationWebUI (`AnnotationWebUI/`)

A browser-based annotation tool for labeling reasoning steps on L3 questions.
Generated by `generate_annotation_webui.py`, which copies images and writes `data.json`.

```
AnnotationWebUI/
  index.html          # setup overlay, sticky shelf, question display, action bar
  app.js              # File System Access API logic, sampling, auto-save
  style.css           # cool-toned neutral palette
  images/             # {Source}__{img_id}.{ext}  (40 HumanGen + 153 AIGen images)
  data.json           # { HumanGen: {image_ids, by_image}, AIGen: {...} }
  annotations.json    # written/updated by the UI at runtime
```

### Setup

Open `index.html` in Chrome, click "Select Folder", and pick the `AnnotationWebUI/` directory.
The app reads `data.json` and `images/` from the selected folder and reads/writes `annotations.json` there.

### Two modes

| Mode | Behaviour |
|------|-----------|
| **Sample & Annotate** | Click "Sample Next Question" to draw a random question. Fair coin flip selects HumanGen vs. AIGen source; then a random unsampled *image* is drawn (not a random L3), so all images are equally likely regardless of how many L3s they have. |
| **Walk-through** | Navigate `sampled_order` with Prev / Next. |

### `annotations.json` format

```json
{
  "sampled_order": ["HumanGen-L3-000021762-0", ...],
  "items": {
    "HumanGen-L3-000021762-0": {
      "steps": [
        {
          "description":         "The dog is facing the cat.",
          "explicit_in_question": "NOTHING",
          "path_type":           "MAIN_PATH",
          "comment":             ""
        }
      ]
    }
  }
}
```

**`explicit_in_question` values:** `""` (unset), `"NOTHING"`, `"SOME_THINGS"`, `"EVERYTHING"`

**`path_type` values:** `"MAIN_PATH"` (default), `"AUX_PATH"`

**Special comment keywords:**
- `SYNTHESIS_STEP` — final step that synthesizes earlier steps; may warrant downweighting in step count.
- `OBVIOUS_KNOWLEDGE` — commonsense word-association knowledge; consider merging with previous step and setting explicitness to EVERYTHING.
- `RELATIONSHIP_RECOGNITION` — step stating a relationship derived from the previous step's visual info (e.g. "facing away → not chasing"); consider merging with previous step.

### Auto-save

Every edit triggers a debounced 500ms auto-save via `scheduleSave()`. The explicit "Save" button in the shelf triggers an immediate save.
