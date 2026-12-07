import os
import sys
from openai_utils import set_nova_envs, GOOGLE_API_KEY, DEEPINFRA_API_KEY, CLAUDE_API_KEY
set_nova_envs()

import argparse
import base64
import copy
import csv
import glob
import io
import json
import numpy as np
import random
import re
import time

import anthropic
import boto3
import google.generativeai as genai
import openai
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


MODELS = [
    # --- OpenAI-style invoke_model (image_url base64) ---
    ("moonshotai.kimi-k2.5",                         "openai_style", "us-east-2"),
    ("qwen.qwen3-vl-235b-a22b",                      "openai_style", "us-east-2"),
    ("nvidia.nemotron-nano-12b-v2",                  "openai_style", "us-east-2"),
    ("google.gemma-3-4b-it",                         "openai_style", "us-east-2"),
    ("google.gemma-3-12b-it",                        "openai_style", "us-east-2"),
    ("google.gemma-3-27b-it",                        "openai_style", "us-east-2"),
    ("writer.palmyra-vision-7b",                     "openai_style", "us-east-2"),
    ("us.mistral.pixtral-large-2502-v1:0",           "openai_style", "us-east-2"),
    # --- Converse API (raw bytes) ---
    ("us.meta.llama3-2-11b-instruct-v1:0",           "converse",     "us-east-2"),
    ("us.meta.llama4-scout-17b-instruct-v1:0",       "converse",     "us-east-2"),
    ("us.meta.llama4-maverick-17b-instruct-v1:0",    "converse",     "us-east-2"),
    # --- Nova ---
    ("us.amazon.nova-pro-v1:0",                      "nova",         "us-east-2"),
    ("arn:aws:bedrock:us-east-2:109370254440:inference-profile/us.amazon.nova-2-pro-preview-20251202-v1:0",
                                                     "nova",         "us-east-2"),
    # --- Claude ---
    ("us.anthropic.claude-haiku-4-5-20251001-v1:0",  "claude",       "us-east-2"),
    ("us.anthropic.claude-sonnet-4-5-20250929-v1:0", "claude",       "us-east-2"),
    ("us.anthropic.claude-opus-4-1-20250805-v1:0",   "claude",       "us-east-2"),
    
    # --- Gemini ---
    ("gemini-2.5-pro",                               "gemini",       "gemini"),
]
NUM_TRIALS_PER_EXAMPLE = 4
MAX_ATTEMPTS = 5

DEEPINFRA_REDIRECT = {
    "moonshotai.kimi-k2.5":                      "moonshotai/Kimi-K2.5",
    "qwen.qwen3-vl-235b-a22b":                   "Qwen/Qwen3-VL-235B-A22B-Instruct",
    "google.gemma-3-4b-it":                      "google/gemma-3-4b-it",
    "google.gemma-3-12b-it":                     "google/gemma-3-12b-it",
    "google.gemma-3-27b-it":                     "google/gemma-3-27b-it",
    "us.meta.llama3-2-11b-instruct-v1:0":        "meta-llama/Llama-3.2-11B-Vision-Instruct",
    "us.meta.llama4-scout-17b-instruct-v1:0":    "meta-llama/Llama-4-Scout-17B-16E-Instruct",
    "us.meta.llama4-maverick-17b-instruct-v1:0": "meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8",
}

CLAUDE_REDIRECT = {
    "us.anthropic.claude-haiku-4-5-20251001-v1:0":  "claude-haiku-4-5-20251001",
    "us.anthropic.claude-sonnet-4-5-20250929-v1:0": "claude-sonnet-4-5-20250929",
    "us.anthropic.claude-opus-4-1-20250805-v1:0":   "claude-opus-4-1-20250805",
}

SKIP_MODELS = {
    "nvidia.nemotron-nano-12b-v2",
    "writer.palmyra-vision-7b",
    "us.mistral.pixtral-large-2502-v1:0",
    "us.amazon.nova-pro-v1:0",
    "arn:aws:bedrock:us-east-2:109370254440:inference-profile/us.amazon.nova-2-pro-preview-20251202-v1:0",
}

# Visualization constants
IMG_HEIGHT      = 600
TEXT_PANEL_W    = 520
PADDING         = 28
FONT_SIZE_LABEL = 15
FONT_SIZE_BODY  = 17
BG_COLOR        = (245, 245, 245)
TEXT_COLOR      = (30, 30, 30)
LABEL_COLOR     = (90, 90, 90)
DIVIDER_COLOR   = (200, 200, 200)
CORRECT_COLOR   = (76, 175, 80)
INCORRECT_COLOR = (255, 255, 255)
ERROR_COLOR     = (255, 210, 0)
HEATMAP_CELL_W  = 36
HEATMAP_PAD     = 10


# ── Helpers copied from level3_pixmocap.py ────────────────────────────────────

def encode_image(image_path: str, quality: int = 85) -> str:
    img = Image.open(image_path).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.standard_b64encode(buf.getvalue()).decode("utf-8")


def make_prompt(question: str, options: dict) -> str:
    option_text = "\n".join(f"{k}: {v}" for k, v in options.items())
    return (
        f"{question}\n\n"
        f"{option_text}\n\n"
        "Reply with a JSON object and nothing else — no markdown, no backticks, no extra text.\n"
        'The JSON must have exactly two keys: "answer" (the letter A or B) and "reasoning" '
        "(a brief explanation of why you chose that answer).\n"
        'Example: {"answer": "A", "reasoning": "The image shows ..."}'
    )


def parse_response(raw: str) -> tuple[str, str]:
    cleaned = re.sub(r"```(?:json)?", "", raw).strip().strip("`").strip()
    try:
        obj = json.loads(cleaned)
        answer    = str(obj.get("answer", "")).strip().upper()
        reasoning = str(obj.get("reasoning", "")).strip()
        if answer in ("A", "B"):
            return answer, reasoning
    except json.JSONDecodeError:
        pass
    answer_match    = re.search(r'"answer"\s*:\s*"([AB])"', cleaned, re.IGNORECASE)
    reasoning_match = re.search(r'"reasoning"\s*:\s*"(.*?)"(?:\s*[,}])', cleaned, re.DOTALL)
    answer    = answer_match.group(1).upper()    if answer_match    else "ERROR"
    reasoning = reasoning_match.group(1).strip() if reasoning_match else ""
    return answer, reasoning


def query_openai_style(client, model_id, image_b64, question, options):
    body = {
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
                {"type": "text", "text": make_prompt(question, options)},
            ],
        }],
        "max_tokens": 512,
    }
    response = client.invoke_model(modelId=model_id, body=json.dumps(body))
    result   = json.loads(response["body"].read())
    return result["choices"][0]["message"]["content"].strip()


def query_converse(client, model_id, image_path, question, options):
    img = Image.open(image_path).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    image_bytes = buf.getvalue()
    messages = [{
        "role": "user",
        "content": [
            {"image": {"format": "jpeg", "source": {"bytes": image_bytes}}},
            {"text": make_prompt(question, options)},
        ],
    }]
    response = client.converse(modelId=model_id, messages=messages,
                               inferenceConfig={"maxTokens": 512})
    return response["output"]["message"]["content"][-1]["text"].strip()


def query_nova(client, model_id, image_b64, question, options):
    body = {
        "messages": [{
            "role": "user",
            "content": [
                {"image": {"format": "jpeg", "source": {"bytes": image_b64}}},
                {"text": make_prompt(question, options)},
            ],
        }],
        "inferenceConfig": {"max_new_tokens": 512, "temperature": 0.0},
    }
    response = client.invoke_model(modelId=model_id, body=json.dumps(body))
    result   = json.loads(response["body"].read())
    return result["output"]["message"]["content"][0]["text"].strip()


def query_deepinfra(client, model_id, image_b64, question, options):
    response = client.chat.completions.create(
        model=model_id,
        messages=[{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
                {"type": "text", "text": make_prompt(question, options)},
            ],
        }],
        max_tokens=4096,
        temperature=0.0,
    )
    return response.choices[0].message.content.strip()


def query_claude_api(client, model_id, image_b64, question, options):
    response = client.messages.create(
        model=model_id,
        max_tokens=512,
        messages=[{
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": image_b64,
                    },
                },
                {"type": "text", "text": make_prompt(question, options)},
            ],
        }],
    )
    return response.content[0].text.strip()


def query_gemini(client, image_path, question, options):
    pil_image = Image.open(image_path).convert("RGB")
    messages  = [pil_image, make_prompt(question, options)]
    response  = client.generate_content(
        messages,
        generation_config={"temperature": 0.0, "max_output_tokens": 4096},
    )
    return response.text.strip()


def query_claude(client, model_id, image_b64, question, options):
    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 512,
        "messages": [{
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": image_b64,
                    },
                },
                {"type": "text", "text": make_prompt(question, options)},
            ],
        }],
    }
    response = client.invoke_model(modelId=model_id, body=json.dumps(body))
    result   = json.loads(response["body"].read())
    return result["content"][0]["text"].strip()


# ── Helpers copied/adapted from make_human_vis.py ─────────────────────────────

def load_font(size: int):
    for name in ("DejaVuSans.ttf", "Arial.ttf", "Helvetica.ttf"):
        for search in ("/usr/share/fonts", "/usr/local/share/fonts",
                       "/System/Library/Fonts", "/Library/Fonts",
                       os.path.expanduser("~/Library/Fonts")):
            for root, _, files in os.walk(search):
                if name in files:
                    return ImageFont.truetype(os.path.join(root, name), size)
    return ImageFont.load_default()


def wrap_text(text: str, font, max_width: int, draw: ImageDraw.ImageDraw) -> list[str]:
    words = text.split()
    lines, current = [], ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if draw.textlength(candidate, font=font) <= max_width:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def render_text_panel(example: dict, fields: list) -> Image.Image:
    panel = Image.new("RGB", (TEXT_PANEL_W, IMG_HEIGHT), BG_COLOR)
    draw  = ImageDraw.Draw(panel)
    font_label = load_font(FONT_SIZE_LABEL)
    font_body  = load_font(FONT_SIZE_BODY)
    usable_w   = TEXT_PANEL_W - 2 * PADDING
    y = PADDING

    def draw_label(text):
        nonlocal y
        draw.text((PADDING, y), text.upper(), font=font_label, fill=LABEL_COLOR)
        y += draw.textbbox((0, 0), text, font=font_label)[3] + 4

    def draw_body(text):
        nonlocal y
        for line in wrap_text(str(text), font_body, usable_w, draw):
            draw.text((PADDING, y), line, font=font_body, fill=TEXT_COLOR)
            y += draw.textbbox((0, 0), line, font=font_body)[3] + 3
        y += 6

    def draw_divider():
        nonlocal y
        y += 6
        draw.line([(PADDING, y), (TEXT_PANEL_W - PADDING, y)], fill=DIVIDER_COLOR, width=1)
        y += 10

    first = True
    for field in fields:
        if field not in example:
            continue
        if not first:
            draw_divider()
        first = False
        if field == 'question':
            draw_label("Question")
            draw_body(example['question'])
        elif field == 'options':
            for key, val in example['options'].items():
                draw_label(f"Option {key}")
                draw_body(val)
        elif field == 'correct_answer':
            draw_label("Correct Answer")
            draw_body(example['correct_answer'])
        elif field == 'reasoning':
            draw_label("Reasoning")
            draw_body(example['reasoning'])

    return panel


def _interp_color(t: float) -> tuple:
    return tuple(int(INCORRECT_COLOR[i] + t * (CORRECT_COLOR[i] - INCORRECT_COLOR[i])) for i in range(3))


def render_credit_heatmap_panel(model_labels: list, credits: list) -> Image.Image:
    font_label = load_font(14)
    font_title = load_font(32)

    dummy_draw  = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    max_label_w = max(int(dummy_draw.textlength(n, font=font_label)) for n in model_labels)

    title_h = HEATMAP_PAD + dummy_draw.textbbox((0, 0), "X", font=font_title)[3] + HEATMAP_PAD
    row_h   = (IMG_HEIGHT - title_h) // len(model_labels)
    panel_w = HEATMAP_PAD + max_label_w + HEATMAP_PAD + HEATMAP_CELL_W + HEATMAP_PAD

    panel = Image.new("RGB", (panel_w, IMG_HEIGHT), BG_COLOR)
    draw  = ImageDraw.Draw(panel)

    title = "VLM Correctness"
    tw = draw.textlength(title, font=font_title)
    draw.text(((panel_w - tw) / 2, HEATMAP_PAD), title, font=font_title, fill=TEXT_COLOR)

    label_x = HEATMAP_PAD
    cell_x  = HEATMAP_PAD + max_label_w + HEATMAP_PAD

    for i, (name, credit) in enumerate(zip(model_labels, credits)):
        y_top    = title_h + i * row_h
        y_center = y_top + row_h // 2

        lw = draw.textlength(name, font=font_label)
        lh = draw.textbbox((0, 0), name, font=font_label)[3]
        draw.text((label_x + max_label_w - lw, y_center - lh // 2),
                  name, font=font_label, fill=TEXT_COLOR)

        color  = ERROR_COLOR if credit is None else _interp_color(credit)
        margin = 3
        draw.rectangle(
            [cell_x + margin, y_top + margin,
             cell_x + HEATMAP_CELL_W - margin, y_top + row_h - margin],
            fill=color,
        )

    return panel


def render_colorbar_panel() -> Image.Image:
    discrete_vals = [i / NUM_TRIALS_PER_EXAMPLE for i in range(NUM_TRIALS_PER_EXAMPLE + 1)]
    entries = [(_interp_color(v), '%.2f' % v) for v in discrete_vals]
    entries.append((ERROR_COLOR, 'ERROR'))

    font_label = load_font(28)
    font_title = load_font(32)

    dummy_draw  = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    max_label_w = max(int(dummy_draw.textlength(lbl, font=font_label)) for _, lbl in entries)

    swatch_w = HEATMAP_CELL_W
    title_h  = HEATMAP_PAD + dummy_draw.textbbox((0, 0), "X", font=font_title)[3] + HEATMAP_PAD
    panel_w  = HEATMAP_PAD + swatch_w + HEATMAP_PAD + max_label_w + HEATMAP_PAD

    n       = len(entries)
    entry_h = (IMG_HEIGHT - title_h) // n

    panel = Image.new("RGB", (panel_w, IMG_HEIGHT), BG_COLOR)
    draw  = ImageDraw.Draw(panel)

    title = "Color Key"
    tw = draw.textlength(title, font=font_title)
    draw.text(((panel_w - tw) / 2, HEATMAP_PAD), title, font=font_title, fill=TEXT_COLOR)

    swatch_x = HEATMAP_PAD
    label_x  = HEATMAP_PAD + swatch_w + HEATMAP_PAD

    for k, (color, label) in enumerate(entries):
        y_top       = title_h + k * entry_h
        margin      = 3
        swatch_side = swatch_w - 2 * margin  # square: same width and height
        draw.rectangle(
            [swatch_x + margin, y_top + margin,
             swatch_x + margin + swatch_side, y_top + margin + swatch_side],
            fill=color, outline=(160, 160, 160),
        )
        lh = draw.textbbox((0, 0), label, font=font_label)[3]
        square_cy = y_top + margin + swatch_side // 2
        draw.text((label_x, square_cy - lh // 2), label, font=font_label, fill=TEXT_COLOR)

    return panel


# ── Main functions ────────────────────────────────────────────────────────────

def setup_model(vlm_name):
    model_id, backend, region = vlm_name
    if model_id in DEEPINFRA_REDIRECT:
        client = openai.OpenAI(api_key=DEEPINFRA_API_KEY,
                               base_url="https://api.deepinfra.com/v1/openai")
        return {'client': client, 'model_id': DEEPINFRA_REDIRECT[model_id], 'backend': 'deepinfra'}
    if model_id in CLAUDE_REDIRECT:
        client = anthropic.Anthropic(api_key=CLAUDE_API_KEY)
        return {'client': client, 'model_id': CLAUDE_REDIRECT[model_id], 'backend': 'claude_api'}
    if backend == 'gemini':
        genai.configure(api_key=GOOGLE_API_KEY)
        client = genai.GenerativeModel(model_id)
    else:
        client = boto3.client("bedrock-runtime", region_name=region)
    return {'client': client, 'model_id': model_id, 'backend': backend}


def call_VLM(example, image_path, model, mock=False):
    if mock:
        return {'pred': random.choice(['A', 'B']), 'reasoning': 'MOCK: THIS IS AN RNG, NOT AN ACTAUL VLM'}

    client    = model['client']
    model_id  = model['model_id']
    backend   = model['backend']
    question  = example['question']
    options   = example['options']
    image_b64 = encode_image(image_path)

    for attempt in range(MAX_ATTEMPTS):
        try:
            if backend == 'openai_style':
                raw = query_openai_style(client, model_id, image_b64, question, options)
            elif backend == 'converse':
                raw = query_converse(client, model_id, image_path, question, options)
            elif backend == 'nova':
                raw = query_nova(client, model_id, image_b64, question, options)
            elif backend == 'claude':
                raw = query_claude(client, model_id, image_b64, question, options)
            elif backend == 'gemini':
                raw = query_gemini(client, image_path, question, options)
            elif backend == 'deepinfra':
                raw = query_deepinfra(client, model_id, image_b64, question, options)
            elif backend == 'claude_api':
                raw = query_claude_api(client, model_id, image_b64, question, options)
            else:
                return None

            answer, reasoning = parse_response(raw)
            if answer in ('A', 'B'):
                return {'pred': answer, 'reasoning': reasoning}
            print(f"    Invalid answer '{answer}', retrying ({attempt+1}/{MAX_ATTEMPTS})...", file=sys.stderr)
        except Exception as exc:
            if 'ThrottlingException' in str(exc):
                wait = 2 ** attempt
                print(f"    Throttled, retrying in {wait}s ({attempt+1}/{MAX_ATTEMPTS})...", file=sys.stderr)
                time.sleep(wait)
            else:
                print(f"    Error: {exc}", file=sys.stderr)

    print("    Max attempts exceeded", file=sys.stderr)
    return None


def augment_example(example):
    example  = copy.deepcopy(example)
    is_flip  = random.choice([0, 1])
    if is_flip:
        example['options']['A'], example['options']['B'] = example['options']['B'], example['options']['A']
        example['correct_answer'] = 'B' if example['correct_answer'] == 'A' else 'A'
    return example, is_flip


def run_inference_one_trial(example, image_path, model, mock=False):
    example, is_flip = augment_example(example)
    output = call_VLM(example, image_path, model, mock=mock)
    if output is None:
        return output

    output = {'output' : output}
    output['is_flip'] = is_flip
    output['credit'] = int(output['output']['pred'] == example['correct_answer'])
    ABAB_map = [{'A' : 'A', 'B' : 'B'}, {'A' : 'B', 'B' : 'A'}][is_flip]
    output['output']['pred'] = output['output']['pred'] + '(' + ABAB_map[output['output']['pred']] + ')' #for easier human reading
    return output


def run_inference_one_example(example, example_id, image_path, model, mock=False):
    outputs = []
    for trial in range(NUM_TRIALS_PER_EXAMPLE):
        output = run_inference_one_trial(example, image_path, model, mock=mock)
        if output is None:
            return {'example_id' : example_id, 'example' : example, 'image_path' : image_path, 'ERROR' : 'ERROR'}

        outputs.append(output)

    agg_credit = float(np.mean([o['credit'] for o in outputs]))
    ret = {'example_id' : example_id, 'example' : example, 'image_path' : image_path, 'outputs' : outputs, 'agg_credit' : agg_credit}
    return ret


def visualize_results_one_example(results, example_id, vis_dir):
    os.makedirs(vis_dir, exist_ok=True)

    first_results = results[MODELS[0]]
    ex_result  = next(r for r in first_results if r['example_id'] == example_id)
    example    = ex_result['example']
    image_path = ex_result['image_path']

    img   = Image.open(image_path).convert("RGB")
    scale = IMG_HEIGHT / img.height
    img   = img.resize((int(img.width * scale), IMG_HEIGHT), Image.LANCZOS)

    active_models = [m for m in MODELS if m[0] not in SKIP_MODELS]
    model_labels = [vlm_name[0].split("/")[-1] for vlm_name in active_models]
    credits = []
    for vlm_name in active_models:
        r = next((x for x in results[vlm_name] if x['example_id'] == example_id), None)
        credits.append(None if (r is None or 'ERROR' in r) else r['agg_credit'])

    heatmap_panel  = render_credit_heatmap_panel(model_labels, credits)
    colorbar_panel = render_colorbar_panel()

    def make_and_save(fields, out_path):
        text_panel = render_text_panel(example, fields)
        panels     = [img, text_panel, heatmap_panel, colorbar_panel]
        total_w    = sum(p.width for p in panels)
        combined   = Image.new("RGB", (total_w, IMG_HEIGHT), BG_COLOR)
        x = 0
        for p in panels:
            combined.paste(p, (x, 0))
            x += p.width
        combined.save(out_path)
        print(f"  saved → {out_path}")

    make_and_save(['question', 'options'],
                  os.path.join(vis_dir, f"{example_id}-vis-hidegt.png"))
    make_and_save(['question', 'options', 'reasoning', 'correct_answer'],
                  os.path.join(vis_dir, f"{example_id}-vis-showgt.png"))


def visualize_results_grid(results, vis_filename):
    active_models   = [m for m in MODELS if m[0] not in SKIP_MODELS]
    model_labels    = [vlm_name[0].split("/")[-1] for vlm_name in active_models]
    first_active    = next(m for m in MODELS if m[0] not in SKIP_MODELS)
    all_example_ids = [r['example_id'] for r in results[first_active]]

    grid = np.full((len(active_models), len(all_example_ids)), np.nan)
    for mi, vlm_name in enumerate(active_models):
        id_to_result = {r['example_id']: r for r in results[vlm_name]}
        for ei, ex_id in enumerate(all_example_ids):
            r = id_to_result.get(ex_id)
            if r is not None and 'ERROR' not in r:
                grid[mi, ei] = r['agg_credit']

    row_order = np.argsort(np.nanmean(grid, axis=1))   # least accurate at top
    col_order = np.argsort(np.nanmean(grid, axis=0))   # most difficult at left

    grid_sorted   = grid[np.ix_(row_order, col_order)]
    labels_sorted = [model_labels[i] for i in row_order]
    ex_ids_sorted = [all_example_ids[i] for i in col_order]

    n_rows, n_cols = grid_sorted.shape
    ic = np.array(INCORRECT_COLOR) / 255.0
    cc = np.array(CORRECT_COLOR)   / 255.0
    ec = np.array(ERROR_COLOR)     / 255.0

    color_grid = np.zeros((n_rows, n_cols, 3))
    for i in range(n_rows):
        for j in range(n_cols):
            v = grid_sorted[i, j]
            color_grid[i, j] = ec if np.isnan(v) else ic + v * (cc - ic)

    fig, ax = plt.subplots(figsize=(max(8, n_cols * 0.6) + 3, max(4, n_rows * 1.2)))
    ax.imshow(color_grid, aspect='auto', interpolation='nearest')
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(labels_sorted, fontsize=19.2)
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(ex_ids_sorted, fontsize=16.8, rotation=80, ha='right')
    ax.set_title("VLM Correctness Heatmap (rows=models sorted by acc, cols=examples sorted by difficulty)")

    discrete_vals  = [i / NUM_TRIALS_PER_EXAMPLE for i in range(NUM_TRIALS_PER_EXAMPLE + 1)]
    ic_f = np.array(INCORRECT_COLOR) / 255.0
    cc_f = np.array(CORRECT_COLOR)   / 255.0
    ec_f = np.array(ERROR_COLOR)     / 255.0
    legend_patches = [
        mpatches.Patch(facecolor=ic_f + v * (cc_f - ic_f), edgecolor=[0.6, 0.6, 0.6], label='%.2f' % v)
        for v in discrete_vals
    ]
    legend_patches.append(mpatches.Patch(facecolor=ec_f, edgecolor=[0.6, 0.6, 0.6], label='ERROR'))
    ax.legend(handles=legend_patches, title='Color Key', loc='upper left',
              bbox_to_anchor=(1.01, 1.0), borderaxespad=0, fontsize=16.8)

    plt.tight_layout()
    plt.savefig(vis_filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  saved → {vis_filename}")


def level3_pixmocap_v2():
    parser = argparse.ArgumentParser()
    parser.add_argument("example_dirs", help="Comma-separated list of example directories")
    parser.add_argument("result_dir",   help="Parent directory for all results")
    parser.add_argument("--mock", action="store_true",
                        help="Use RNG instead of VLMs (for debugging)")
    args = parser.parse_args()

    example_dirs = [d.strip() for d in args.example_dirs.split(",")]
    result_dir   = args.result_dir
    mock         = args.mock

    if mock:
        result_dir = result_dir + '-MOCK'

    # ── Load data ──────────────────────────────────────────────────────────────
    examples_by_id = {}
    for example_dir in example_dirs:
        for json_file in sorted(glob.glob(os.path.join(example_dir, "*-*-output.json"))):
            fname = os.path.basename(json_file)
            m = re.match(r'^(\d+)-(\d+)-output\.json$', fname)
            if not m:
                continue
            image_base = m.group(1)
            qnum       = m.group(2)
            example_id = f"{image_base}-{qnum}"
            image_path = os.path.join(example_dir, "all_images", f"{image_base}.png")
            if not os.path.isfile(image_path):
                print(f"Warning: missing image {image_path}", file=sys.stderr)
                continue
            try:
                with open(json_file) as f:
                    example = json.load(f)
            except Exception as e:
                print(f'could not load json file {json_file}, got exception {e}')
                assert(False)

            examples_by_id[example_id] = {'image_path': image_path, 'example': example}

    print(f"Loaded {len(examples_by_id)} examples from {len(example_dirs)} dir(s)")

    # ── Run inferences ─────────────────────────────────────────────────────────
    full_results_dir = os.path.join(result_dir, "full_results")
    os.makedirs(full_results_dir, exist_ok=True)

    results = {}
    for vlm_name in MODELS:
        model_id  = vlm_name[0]
        if model_id in SKIP_MODELS:
            print(f"\nSkipping {model_id}")
            continue
        safe_name = model_id.split("/")[-1].replace(":", "_")
        out_file  = os.path.join(full_results_dir, f"{safe_name}.jsonl")

        # Load cached results if the file exists
        cached_by_id = {}
        if os.path.isfile(out_file):
            with open(out_file) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        r = json.loads(line)
                        cached_by_id[r['example_id']] = r
            remaining = len(examples_by_id) - len(cached_by_id)
            print(f"\n{model_id}: loaded {len(cached_by_id)} cached results, {remaining} remaining")
        else:
            print(f"\nEvaluating {model_id}...")

        model        = None
        model_loaded = False
        model_results = list(cached_by_id.values())  # start with whatever we already have

        for example_id, ex_data in examples_by_id.items():
            if example_id in cached_by_id:
                continue  # already computed

            if not model_loaded:
                model        = None if mock else setup_model(vlm_name)
                model_loaded = True

            print(f"  {example_id}...", end=" ", flush=True)
            output = run_inference_one_example(
                ex_data['example'], example_id, ex_data['image_path'], model, mock=mock
            )
            print(f"agg_credit={output.get('agg_credit', 'ERROR')}")
            model_results.append(output)

            # Write the updated list back to disk after every new result
            with open(out_file, "w") as f:
                for r in model_results:
                    f.write(json.dumps(r, default=str) + "\n")

        results[vlm_name] = model_results
        print(f"  Saved {out_file} ({len(model_results)} total)")

    # ── Visualizations per example ─────────────────────────────────────────────
    vis_per_example_dir = os.path.join(result_dir, "vis_per_example")
    for example_id in examples_by_id:
        visualize_results_one_example(results, example_id, vis_per_example_dir)

    # ── Grid visualization ─────────────────────────────────────────────────────
    visualize_results_grid(results, os.path.join(result_dir, "result_heatmap.png"))

    # ── Accuracy table ─────────────────────────────────────────────────────────
    # example_id has the form "<image_base>-<qnum>", so image_base is everything before the last '-'
    table_rows = []
    for vlm_name in MODELS:
        if vlm_name[0] in SKIP_MODELS or vlm_name not in results:
            continue
        model_label = vlm_name[0]
        model_results = results[vlm_name]

        # per-example accuracy: mean of agg_credit (excluding ERRORs)
        valid = [r['agg_credit'] for r in model_results if 'ERROR' not in r]
        per_example_acc = round(np.mean(valid) * 100, 1) if valid else float('nan')

        # per-image accuracy: for each image, average its examples, then average over images
        image_credits = {}
        for r in model_results:
            if 'ERROR' in r:
                continue
            image_base = r['example_id'].rsplit('-', 1)[0]
            image_credits.setdefault(image_base, []).append(r['agg_credit'])
        image_avgs = [np.mean(credits) for credits in image_credits.values()]
        per_image_acc = round(np.mean(image_avgs) * 100, 1) if image_avgs else float('nan')

        table_rows.append({
            'vlm_name':         model_label,
            'per_example_acc':  per_example_acc,
            'per_image_acc':    per_image_acc,
        })

    table_rows.sort(key=lambda row: row['per_image_acc'])

    acc_csv = os.path.join(result_dir, "acc_table.csv")
    with open(acc_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=['vlm_name', 'per_example_acc', 'per_image_acc'])
        writer.writeheader()
        writer.writerows(table_rows)
    print(f"  saved → {acc_csv}")

    print(f"\nDone! All results saved to {result_dir}")


if __name__ == '__main__':
    level3_pixmocap_v2()
