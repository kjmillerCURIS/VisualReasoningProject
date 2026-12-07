import os
import sys
from openai_utils import set_nova_envs, GOOGLE_API_KEY, DEEPINFRA_API_KEY, CLAUDE_API_KEY, OPENAI_API_KEY
set_nova_envs()

import argparse
import base64
import copy
import csv
import glob
import io
import json
import multiprocessing
import numpy as np
import random
import re
import time

from data_utils import (SCRIPT_DIR, load_AIGen_data, load_HumanGen_data,
                        load_AIGenModelExploration, load_pixmocap_captions,
                        load_HumanGenRephrasedWithAI_data)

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
    
    # --- OpenAI (direct api.openai.com) ---
    ("gpt-6-astra",                                  "openai",       "openai"),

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
    # ("us.anthropic.claude-opus-4-1-20250805-v1:0",   "claude",       "us-east-2"),  # deprecated
    # ("claude-opus-5",                                 "claude",       "us-east-2"),  # too error-prone
    ("claude-opus-4-8",                               "claude",       "us-east-2"),
    
    # --- Gemini ---
    ("gemini-2.5-pro",                               "gemini",       "gemini"),
    ("gemini-3.1-pro-preview",                       "gemini",       "gemini"),
    ("gemini-robotics-er-2-preview",                 "gemini",       "gemini"),
    ("gemini-3.7-flash",                             "gemini",       "gemini"),
]
RESULTS_PARENT_DIR     = "UniversalVLMInferenceResults"
SAVE_FREQ_PER_WORKER   = 3
#SAVE_FREQ_PER_WORKER   = 1
NUM_TRIALS_PER_EXAMPLE = 4
MAX_ATTEMPTS           = 5
MAX_TOKENS_LIST_OBS    = 4096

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
    # "us.anthropic.claude-opus-4-1-20250805-v1:0":   "claude-opus-4-1-20250805",  # deprecated
    # "claude-opus-5":                                 "claude-opus-5",  # too error-prone
    "claude-opus-4-8":                               "claude-opus-4-8",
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


def make_prompt(question: str, options: dict, l12_pairs=None, caption=None,
                reasoning_first: bool = False) -> str:
    option_text = "\n".join(f"{k}: {v}" for k, v in options.items())
    prefix = f'Here is a detailed caption for the image: "{caption}".\n\n' if caption else ''
    if l12_pairs:
        lines = ["The following questions about the image have been answered:\n"]
        for q_text, opts, correct in l12_pairs:
            incorrect = 'B' if correct == 'A' else 'A'
            lines.append(f"Question: {q_text}")
            lines.append(f"Correct Answer: {opts[correct]}")
            lines.append(f"Incorrect Answer: {opts[incorrect]}\n")
        body = (
            prefix +
            "\n".join(lines) + "\n"
            f"Based on the above, answer this question:\n"
            f"{question}\n\n"
            f"{option_text}\n\n"
        )
    else:
        body = prefix + f"{question}\n\n{option_text}\n\n"
    if reasoning_first:
        # Same two keys, but asked for in the opposite order, so the model writes its
        # reasoning before committing to a letter. Everything else is byte-identical to
        # the default prompt.
        tail = (
            'The JSON must have exactly two keys: "reasoning" '
            "(a brief explanation of why you chose that answer), and "
            '"answer" (the letter A or B).\n'
            'Example: {"reasoning": "The image shows ...", "answer": "A"}'
        )
    else:
        tail = (
            'The JSON must have exactly two keys: "answer" (the letter A or B) and "reasoning" '
            "(a brief explanation of why you chose that answer).\n"
            'Example: {"answer": "A", "reasoning": "The image shows ..."}'
        )
    return (
        body +
        "Reply with a JSON object and nothing else — no markdown, no backticks, no extra text.\n"
        + tail
    )


def make_prompt_list_obs(question: str, options: dict) -> str:
    option_text = "\n".join(f"{k}: {v}" for k, v in options.items())
    return (
        f"{question}\n\n{option_text}\n\n"
        "List all the visual observations that you would need to determine the answer to this question, "
        "based on this image."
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


def query_openai_style(client, model_id, image_b64, prompt, text_only=False, max_tokens=512):
    content = []
    if not text_only:
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}})
    content.append({"type": "text", "text": prompt})
    body = {
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
    }
    response = client.invoke_model(modelId=model_id, body=json.dumps(body))
    result   = json.loads(response["body"].read())
    return result["choices"][0]["message"]["content"].strip()


def query_converse(client, model_id, image_path, prompt, text_only=False, max_tokens=512):
    content = []
    if not text_only:
        img = Image.open(image_path).convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        content.append({"image": {"format": "jpeg", "source": {"bytes": buf.getvalue()}}})
    content.append({"text": prompt})
    messages = [{"role": "user", "content": content}]
    response = client.converse(modelId=model_id, messages=messages,
                               inferenceConfig={"maxTokens": max_tokens})
    return response["output"]["message"]["content"][-1]["text"].strip()


def query_nova(client, model_id, image_b64, prompt, text_only=False, max_tokens=512):
    content = []
    if not text_only:
        content.append({"image": {"format": "jpeg", "source": {"bytes": image_b64}}})
    content.append({"text": prompt})
    body = {
        "messages": [{"role": "user", "content": content}],
        "inferenceConfig": {"max_new_tokens": max_tokens, "temperature": 0.0},
    }
    response = client.invoke_model(modelId=model_id, body=json.dumps(body))
    result   = json.loads(response["body"].read())
    return result["output"]["message"]["content"][0]["text"].strip()


def query_openai(client, model_id, image_b64, prompt, text_only=False, max_tokens=512):
    """Direct OpenAI API (api.openai.com) via the official SDK."""
    content = []
    if not text_only:
        content.append({"type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}})
    content.append({"type": "text", "text": prompt})
    messages = [{"role": "user", "content": content}]
    try:
        response = client.chat.completions.create(
            model=model_id, messages=messages, max_tokens=max_tokens)
    except Exception as exc:
        # newer OpenAI models reject `max_tokens` and require `max_completion_tokens`
        if 'max_completion_tokens' in str(exc) or 'max_tokens' in str(exc):
            response = client.chat.completions.create(
                model=model_id, messages=messages, max_completion_tokens=max_tokens)
        else:
            raise
    return (response.choices[0].message.content or "").strip()


def query_deepinfra(client, model_id, image_b64, prompt, text_only=False):
    content = []
    if not text_only:
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}})
    content.append({"type": "text", "text": prompt})
    print('about to query...')
    response = client.chat.completions.create(
        model=model_id,
        messages=[{"role": "user", "content": content}],
        max_tokens=4096,
        temperature=0.0,
    )
    print('responded!')
    return response.choices[0].message.content.strip()


def query_claude_api(client, model_id, image_b64, prompt, text_only=False, max_tokens=512):
    content = []
    if not text_only:
        content.append({
            "type": "image",
            "source": {"type": "base64", "media_type": "image/jpeg", "data": image_b64},
        })
    content.append({"type": "text", "text": prompt})
    response = client.messages.create(
        model=model_id,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": content}],
    )
    return response.content[0].text.strip()


def query_gemini(client, image_path, prompt, text_only=False):
    messages = [prompt] if text_only else [Image.open(image_path).convert("RGB"), prompt]
    response = client.generate_content(
        messages,
        generation_config={"temperature": 0.0, "max_output_tokens": 4096},
    )
    return response.text.strip()


def query_claude(client, model_id, image_b64, prompt, text_only=False, max_tokens=512):
    content = []
    if not text_only:
        content.append({
            "type": "image",
            "source": {"type": "base64", "media_type": "image/jpeg", "data": image_b64},
        })
    content.append({"type": "text", "text": prompt})
    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": content}],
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
    if backend == 'openai':
        client = openai.OpenAI(api_key=OPENAI_API_KEY)
        return {'client': client, 'model_id': model_id, 'backend': 'openai'}
    if backend == 'gemini':
        genai.configure(api_key=GOOGLE_API_KEY)
        client = genai.GenerativeModel(model_id)
    else:
        client = boto3.client("bedrock-runtime", region_name=region)
    return {'client': client, 'model_id': model_id, 'backend': backend}


def call_VLM(example, image_path, model, mock=False, l12_pairs=None, text_only=None, caption=None,
             reasoning_first=False):
    if mock:
        return {'pred': random.choice(['A', 'B']), 'reasoning': 'MOCK: THIS IS AN RNG, NOT AN ACTAUL VLM'}

    client    = model['client']
    model_id  = model['model_id']
    backend   = model['backend']
    question  = example['question']
    options   = example['options']
    if text_only is None:
        text_only = l12_pairs is not None
    prompt    = make_prompt(question, options, l12_pairs, caption,
                            reasoning_first=reasoning_first)
    image_b64 = None if text_only else encode_image(image_path)

    for attempt in range(MAX_ATTEMPTS):
        try:
            if backend == 'openai_style':
                raw = query_openai_style(client, model_id, image_b64, prompt, text_only)
            elif backend == 'converse':
                raw = query_converse(client, model_id, image_path, prompt, text_only)
            elif backend == 'nova':
                raw = query_nova(client, model_id, image_b64, prompt, text_only)
            elif backend == 'claude':
                raw = query_claude(client, model_id, image_b64, prompt, text_only)
            elif backend == 'gemini':
                raw = query_gemini(client, image_path, prompt, text_only)
            elif backend == 'deepinfra':
                raw = query_deepinfra(client, model_id, image_b64, prompt, text_only)
            elif backend == 'claude_api':
                raw = query_claude_api(client, model_id, image_b64, prompt, text_only)
            elif backend == 'openai':
                raw = query_openai(client, model_id, image_b64, prompt, text_only)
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


def run_inference_one_trial(example, image_path, model, mock=False, l12_pairs=None, text_only=None, caption=None,
                            reasoning_first=False):
    example, is_flip = augment_example(example)
    shuffled_l12 = None
    if l12_pairs is not None:
        shuffled_l12 = list(l12_pairs)
        random.shuffle(shuffled_l12)
    output = call_VLM(example, image_path, model, mock=mock, l12_pairs=shuffled_l12, text_only=text_only, caption=caption,
                      reasoning_first=reasoning_first)
    if output is None:
        return output

    output = {'output' : output}
    output['is_flip'] = is_flip
    output['credit'] = int(output['output']['pred'] == example['correct_answer'])
    ABAB_map = [{'A' : 'A', 'B' : 'B'}, {'A' : 'B', 'B' : 'A'}][is_flip]
    output['output']['pred'] = output['output']['pred'] + '(' + ABAB_map[output['output']['pred']] + ')' #for easier human reading
    return output


def run_inference_one_example(example, example_id, image_path, model, mock=False, tag=None, l12_pairs=None, text_only=None, caption=None,
                              reasoning_first=False):
    outputs = []
    for trial in range(NUM_TRIALS_PER_EXAMPLE):
        output = run_inference_one_trial(example, image_path, model, mock=mock, l12_pairs=l12_pairs, text_only=text_only, caption=caption,
                                         reasoning_first=reasoning_first)
        if output is None:
            if tag:
                print(f"  [{tag}] {example_id} ERROR on trial {trial+1}", flush=True)
            return {'example_id' : example_id, 'example' : example, 'image_path' : image_path, 'ERROR' : 'ERROR'}

        outputs.append(output)
        if tag:
            print(f"  [{tag}] {example_id} {trial+1}/{NUM_TRIALS_PER_EXAMPLE} trials completed", flush=True)

    agg_credit = float(np.mean([o['credit'] for o in outputs]))
    ret = {'example_id' : example_id, 'example' : example, 'image_path' : image_path, 'outputs' : outputs, 'agg_credit' : agg_credit}
    return ret


def run_inference_one_trial_list_obs(example, image_path, model, mock=False):
    if mock or model is None:
        return {'text': 'MOCK: list of visual observations placeholder'}

    client   = model['client']
    model_id = model['model_id']
    backend  = model['backend']
    prompt   = make_prompt_list_obs(example['question'], example['options'])
    image_b64 = encode_image(image_path)

    for attempt in range(MAX_ATTEMPTS):
        try:
            mt = MAX_TOKENS_LIST_OBS
            if backend == 'openai_style':
                raw = query_openai_style(client, model_id, image_b64, prompt, max_tokens=mt)
            elif backend == 'converse':
                raw = query_converse(client, model_id, image_path, prompt, max_tokens=mt)
            elif backend == 'nova':
                raw = query_nova(client, model_id, image_b64, prompt, max_tokens=mt)
            elif backend == 'claude':
                raw = query_claude(client, model_id, image_b64, prompt, max_tokens=mt)
            elif backend == 'gemini':
                raw = query_gemini(client, image_path, prompt)
            elif backend == 'deepinfra':
                raw = query_deepinfra(client, model_id, image_b64, prompt)
            elif backend == 'claude_api':
                raw = query_claude_api(client, model_id, image_b64, prompt, max_tokens=mt)
            elif backend == 'openai':
                raw = query_openai(client, model_id, image_b64, prompt, max_tokens=mt)
            else:
                return None

            if raw:
                return {'text': raw}
            print(f"    Empty response, retrying ({attempt+1}/{MAX_ATTEMPTS})...", file=sys.stderr)
        except Exception as exc:
            if 'ThrottlingException' in str(exc):
                wait = 2 ** attempt
                print(f"    Throttled, retrying in {wait}s ({attempt+1}/{MAX_ATTEMPTS})...", file=sys.stderr)
                time.sleep(wait)
            else:
                print(f"    Error: {exc}", file=sys.stderr)

    print("    Max attempts exceeded", file=sys.stderr)
    return None


def run_inference_one_example_list_obs(example, example_id, image_path, model, mock=False, tag=None):
    outputs = []
    for trial in range(NUM_TRIALS_PER_EXAMPLE):
        output = run_inference_one_trial_list_obs(example, image_path, model, mock=mock)
        if output is None:
            if tag:
                print(f"  [{tag}] {example_id} ERROR on trial {trial+1}", flush=True)
            return {'example_id': example_id, 'example': example, 'image_path': image_path, 'ERROR': 'ERROR'}
        outputs.append(output)
        if tag:
            print(f"  [{tag}] {example_id} {trial+1}/{NUM_TRIALS_PER_EXAMPLE} trials completed", flush=True)
    return {'example_id': example_id, 'example': example, 'image_path': image_path, 'outputs': outputs}


def visualize_results_one_example(results, example_id, vis_dir):
    os.makedirs(vis_dir, exist_ok=True)

    active_models = [m for m in MODELS if m in results]
    first_results = results[active_models[0]]
    ex_result  = next(r for r in first_results if r['example_id'] == example_id)
    example    = ex_result['example']
    image_path = ex_result['image_path']

    img   = Image.open(image_path).convert("RGB")
    scale = IMG_HEIGHT / img.height
    img   = img.resize((int(img.width * scale), IMG_HEIGHT), Image.LANCZOS)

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
    active_models   = [m for m in MODELS if m in results]
    model_labels    = [vlm_name[0].split("/")[-1] for vlm_name in active_models]
    all_example_ids = [r['example_id'] for r in results[active_models[0]]]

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


# ── Multiprocessing worker ────────────────────────────────────────────────────

_worker_model    = None   # set once per worker process by _worker_init
_worker_vlm_name = None
_worker_mock     = False
_worker_list_obs = False
_worker_reasoning_first = False

def _worker_init(vlm_name, mock, list_obs=False, reasoning_first=False):
    global _worker_model, _worker_vlm_name, _worker_mock, _worker_list_obs
    global _worker_reasoning_first
    _worker_vlm_name = vlm_name[0]
    _worker_mock     = mock
    _worker_list_obs = list_obs
    _worker_reasoning_first = reasoning_first
    _worker_model    = None if mock else setup_model(vlm_name)

def _worker_fn(args):
    ex_id, ex_data = args
    tag = f"pid={os.getpid()} {_worker_vlm_name}"
    if _worker_list_obs:
        return run_inference_one_example_list_obs(
            ex_data['example'], ex_id, ex_data['image_path'], _worker_model,
            mock=_worker_mock, tag=tag,
        )
    return run_inference_one_example(
        ex_data['example'], ex_id, ex_data['image_path'], _worker_model,
        mock=_worker_mock,            # was missing: --mock crashed on every non-list-obs run
        l12_pairs=ex_data.get('l12_pairs'), text_only=ex_data.get('text_only'),
        caption=ex_data.get('caption'), tag=tag,
        reasoning_first=_worker_reasoning_first,
    )


# ── Data loading ──────────────────────────────────────────────────────────────

def load_examples(question_source: str, level: str, l1l2_oracle: bool = False,
                  l1l2_oracle_img: bool = False, l1l2_oracle_img_cap: bool = False,
                  l1l2_oracle_cap: bool = False) -> dict:
    """
    Returns examples_by_id: { id -> {'example': dict, 'image_path': str} }
    for the requested question_source ('AIGen', 'HumanGen', 'AIGenModelExploration' or
    'HumanGenRephrasedWithAI') and level ('L3' or 'L12'). AIGenModelExploration is
    L3-only -- no L1/L2 questions were ever generated for it -- and its results land in a
    per-source directory whose per-model result files name the model doing the INFERENCE;
    which model GENERATED a question is carried in its example_id, never in a path.

    HumanGenRephrasedWithAI is L3-only too, for a different reason: it is HumanGen's L3
    questions restated by Gemini 2.5 Pro, so its L1/L2 questions ARE HumanGen's, already
    run under that source. Its examples carry the same images and the same answer keys as
    HumanGen and differ only in wording.

    l1l2_oracle=True         (L3 only): text-only; L1/L2 QA context, no image.
    l1l2_oracle_img=True     (L3 only): image + L1/L2 QA context.
    l1l2_oracle_img_cap=True (L3 only): image + PixMo-Cap caption + L1/L2 QA context.
    l1l2_oracle_cap=True     (L3 only): text-only; PixMo-Cap caption + L1/L2 QA context.
    NOT_CRITICAL / LOW_QUALITY questions are already excluded by the data loader.
    """
    if question_source == 'AIGen':
        l3_to_image, l3_to_l12s, l3_to_question, l12_to_question, image_to_path = load_AIGen_data()
    elif question_source == 'AIGenModelExploration':
        # the sixth return value says which model and prompt version generated each
        # question; inference does not need it, the example_id already carries it
        (l3_to_image, l3_to_l12s, l3_to_question, l12_to_question, image_to_path,
         _generator) = load_AIGenModelExploration()
    elif question_source == 'HumanGenRephrasedWithAI':
        (l3_to_image, l3_to_l12s, l3_to_question, l12_to_question,
         image_to_path) = load_HumanGenRephrasedWithAI_data()
    else:
        l3_to_image, l3_to_l12s, l3_to_question, l12_to_question, image_to_path = load_HumanGen_data()

    need_l12  = l1l2_oracle or l1l2_oracle_img or l1l2_oracle_img_cap or l1l2_oracle_cap
    need_caps = l1l2_oracle_img_cap or l1l2_oracle_cap

    image_to_caption = {}
    if need_caps:
        all_image_ids = list({l3_to_image[l3_id] for l3_id in l3_to_question})
        print(f'  Loading PixMo-Cap captions for {len(all_image_ids)} images...')
        image_to_caption = load_pixmocap_captions(all_image_ids)

    examples_by_id = {}
    if level == 'L3':
        for l3_id, question in l3_to_question.items():
            image_id = l3_to_image[l3_id]
            entry = {
                'example':    question,
                'image_path': image_to_path[image_id],
            }
            if need_l12:
                l12_qs = [l12_to_question[lid] for lid in l3_to_l12s.get(l3_id, [])]
                entry['l12_pairs'] = [(q['question'], q['options'], q['correct_answer']) for q in l12_qs]
            if l1l2_oracle or l1l2_oracle_cap:
                entry['text_only'] = True
            if need_caps:
                entry['caption'] = image_to_caption[image_id]
            examples_by_id[l3_id] = entry
    else:  # L12
        for l3_id, l12_ids in l3_to_l12s.items():
            image_id   = l3_to_image[l3_id]
            image_path = image_to_path[image_id]
            for l12_id in l12_ids:
                examples_by_id[l12_id] = {
                    'example':    l12_to_question[l12_id],
                    'image_path': image_path,
                }
    return examples_by_id


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('question_source',
                        choices=['HumanGen', 'AIGen', 'AIGenModelExploration',
                                 'HumanGenRephrasedWithAI'])
    parser.add_argument('level',           choices=['L3', 'L12'])
    parser.add_argument('num_workers',     type=int)
    parser.add_argument('--mock', action='store_true',
                        help='Use RNG instead of real VLMs (for debugging)')
    parser.add_argument('--no-moonshot', action='store_true',
                        help='Skip moonshotai.kimi-k2.5 (it is slow)')
    parser.add_argument('--models', nargs='+', default=None,
                        choices=[m[0] for m in MODELS], metavar='MODEL_ID',
                        help='Only infer with these models (default: every model in '
                             'MODELS that is not skipped). Pass full model ids.')
    parser.add_argument('--L1L2-oracle', action='store_true',
                        help='Replace the image with ground-truth L1/L2 QA pairs (L3 only)')
    parser.add_argument('--L1L2-oracle-img', action='store_true',
                        help='Add ground-truth L1/L2 QA pairs alongside the image (L3 only)')
    parser.add_argument('--L1L2-oracle-img-cap', action='store_true',
                        help='Image + PixMo-Cap caption + L1/L2 QA pairs (L3 only)')
    parser.add_argument('--L1L2-oracle-cap', action='store_true',
                        help='PixMo-Cap caption + L1/L2 QA pairs, no image (L3 only)')
    parser.add_argument('--ListVisualObservations', action='store_true',
                        help='Free-text mode: ask VLM to list visual observations needed to answer the question (L3 only)')
    parser.add_argument('--reasoningFirst', action='store_true',
                        help='Ask for "reasoning" before "answer" in the JSON, so the model '
                             'reasons before committing to a letter. Native L3 only; writes '
                             'to L3reasoningFirst/')
    args = parser.parse_args()

    question_source      = args.question_source
    level                = args.level
    num_workers          = args.num_workers
    mock                 = args.mock
    l1l2_oracle          = args.L1L2_oracle
    l1l2_oracle_img      = args.L1L2_oracle_img
    l1l2_oracle_img_cap  = args.L1L2_oracle_img_cap
    l1l2_oracle_cap      = args.L1L2_oracle_cap
    list_obs             = args.ListVisualObservations
    reasoning_first      = args.reasoningFirst
    skip_models          = set(SKIP_MODELS)
    if args.no_moonshot:
        skip_models.add('moonshotai.kimi-k2.5')
    if args.models:
        # everything not asked for is skipped, so --models composes with the existing
        # skip logic rather than bypassing it
        skip_models |= {m[0] for m in MODELS if m[0] not in set(args.models)}

    oracle_flags = sum([l1l2_oracle, l1l2_oracle_img, l1l2_oracle_img_cap, l1l2_oracle_cap])
    if oracle_flags > 1:
        parser.error('Oracle flags are mutually exclusive')
    if oracle_flags and level != 'L3':
        parser.error('Oracle flags are only valid with level=L3')
    if list_obs and level != 'L3':
        parser.error('--ListVisualObservations is only valid with level=L3')
    if list_obs and oracle_flags:
        parser.error('--ListVisualObservations is mutually exclusive with oracle flags')
    # --reasoningFirst changes only the native L3 prompt. Every other mode either has a
    # different prompt shape or no answer at all, so silently accepting it there would
    # produce results that look native but are not.
    if reasoning_first and level != 'L3':
        parser.error('--reasoningFirst is only valid with level=L3')
    if reasoning_first and oracle_flags:
        parser.error('--reasoningFirst is only valid in native L3 mode, '
                     'not with the oracle flags')
    if reasoning_first and list_obs:
        parser.error('--reasoningFirst is only valid in native L3 mode, '
                     'not with --ListVisualObservations')
    # The exploration questions were generated on their own, with no accompanying L1/L2
    # decomposition, so anything that reads L1/L2 would silently run on empty context.
    if question_source == 'AIGenModelExploration':
        if level != 'L3':
            parser.error('AIGenModelExploration has no L1/L2 questions, so only '
                         'level=L3 is valid')
        if oracle_flags:
            parser.error('AIGenModelExploration has no L1/L2 questions, so the oracle '
                         'flags have nothing to feed the model')
    # The rephrasing changes L3 wording only. Its L1/L2 questions are HumanGen's, whose
    # results are already under UniversalVLMInferenceResults/HumanGen/L12, so running
    # level=L12 here would re-run identical questions into a second directory.
    if question_source == 'HumanGenRephrasedWithAI' and level != 'L3':
        parser.error('HumanGenRephrasedWithAI rephrases the L3 questions only; its L1/L2 '
                     'questions are HumanGen\'s, so run those as "HumanGen L12"')

    if list_obs:
        level_dir = 'L3-list-obs'
    elif l1l2_oracle:
        level_dir = 'L3-oracle'
    elif l1l2_oracle_img:
        level_dir = 'L3-oracle-img'
    elif l1l2_oracle_img_cap:
        level_dir = 'L3-oracle-img-cap'
    elif l1l2_oracle_cap:
        level_dir = 'L3-oracle-cap'
    elif reasoning_first:
        level_dir = 'L3reasoningFirst'
    else:
        level_dir = level
    result_dir = os.path.join(SCRIPT_DIR, RESULTS_PARENT_DIR, question_source, level_dir)
    if mock:
        result_dir += '-MOCK'

    print(f'Loading {question_source} {level} data...')
    examples_by_id = load_examples(question_source, level, l1l2_oracle=l1l2_oracle,
                                   l1l2_oracle_img=l1l2_oracle_img,
                                   l1l2_oracle_img_cap=l1l2_oracle_img_cap,
                                   l1l2_oracle_cap=l1l2_oracle_cap)
    print(f'Loaded {len(examples_by_id)} examples')
    running = [m[0] for m in MODELS if m[0] not in skip_models]
    print(f'Inferring with {len(running)} models: ' + ', '.join(running))

    full_results_dir = os.path.join(result_dir, 'full_results')
    os.makedirs(full_results_dir, exist_ok=True)

    all_results = {}  # vlm_name -> list of result dicts (for visualization at the end)

    for vlm_name in MODELS:
        model_id = vlm_name[0]
        if model_id in skip_models:
            print(f'\nSkipping {model_id}')
            continue

        safe_name = model_id.split('/')[-1].replace(':', '_')
        basename  = (f'{safe_name}-oracle.jsonl'         if l1l2_oracle else
                     f'{safe_name}-oracle-img.jsonl'     if l1l2_oracle_img else
                     f'{safe_name}-oracle-img-cap.jsonl' if l1l2_oracle_img_cap else
                     f'{safe_name}-oracle-cap.jsonl'     if l1l2_oracle_cap else
                     f'{safe_name}.jsonl')
        out_file  = os.path.join(full_results_dir, basename)

        # Load cached results
        cached_by_id = {}
        if os.path.isfile(out_file):
            with open(out_file) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        r = json.loads(line)
                        cached_by_id[r['example_id']] = r
            n_errors  = sum(1 for r in cached_by_id.values() if 'ERROR' in r)
            n_done    = len(cached_by_id) - n_errors
            remaining = len(examples_by_id) - n_done
            print(f'\n{model_id}: {n_done} cached, {n_errors} errors (will retry), {remaining} remaining')
        else:
            print(f'\nEvaluating {model_id}...')

        remaining_items = [(ex_id, ex_data)
                           for ex_id, ex_data in examples_by_id.items()
                           if ex_id not in cached_by_id or 'ERROR' in cached_by_id[ex_id]]

        if remaining_items:
            batch_size = SAVE_FREQ_PER_WORKER * num_workers
            with multiprocessing.Pool(processes=num_workers,
                                      initializer=_worker_init,
                                      initargs=(vlm_name, mock, list_obs,
                                                reasoning_first)) as pool:
                for batch_start in range(0, len(remaining_items), batch_size):
                    batch = remaining_items[batch_start : batch_start + batch_size]
                    batch_results = pool.map(_worker_fn, batch)

                    with open(out_file, 'a') as f:
                        for r in batch_results:
                            cached_by_id[r['example_id']] = r
                            f.write(json.dumps(r, default=str) + '\n')

                    done = min(batch_start + batch_size, len(remaining_items))
                    print(f'  batch done: {done}/{len(remaining_items)}')

        all_results[vlm_name] = list(cached_by_id.values())
        print(f'  {out_file} ({len(cached_by_id)} total)')

    # ── Visualizations ─────────────────────────────────────────────────────────
    # Reload any models that were fully cached and not re-processed above
    for vlm_name in MODELS:
        if vlm_name[0] in skip_models or vlm_name in all_results:
            continue
        safe_name = vlm_name[0].split('/')[-1].replace(':', '_')
        basename  = (f'{safe_name}-oracle.jsonl'         if l1l2_oracle else
                     f'{safe_name}-oracle-img.jsonl'     if l1l2_oracle_img else
                     f'{safe_name}-oracle-img-cap.jsonl' if l1l2_oracle_img_cap else
                     f'{safe_name}-oracle-cap.jsonl'     if l1l2_oracle_cap else
                     f'{safe_name}.jsonl')
        out_file  = os.path.join(full_results_dir, basename)
        if os.path.isfile(out_file):
            model_results = []
            with open(out_file) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        model_results.append(json.loads(line))
            all_results[vlm_name] = model_results

    if not all_results:
        print('No results to visualize.')
        return

    if list_obs:
        # No credit-based visualizations for ListVisualObservations
        for vlm_name in MODELS:
            if vlm_name[0] in skip_models or vlm_name not in all_results:
                continue
            model_results = all_results[vlm_name]
            n_ok  = sum(1 for r in model_results if 'ERROR' not in r)
            n_err = sum(1 for r in model_results if 'ERROR' in r)
            print(f'  {vlm_name[0]}: {n_ok} ok, {n_err} errors')
        print(f'\nDone! Results in {result_dir}')
        return

    if not l1l2_oracle and not l1l2_oracle_img and not l1l2_oracle_img_cap and not l1l2_oracle_cap:
        vis_per_example_dir = os.path.join(result_dir, 'vis_per_example')
        for ex_id in examples_by_id:
            visualize_results_one_example(all_results, ex_id, vis_per_example_dir)

    visualize_results_grid(all_results, os.path.join(result_dir, 'result_heatmap.png'))

    # ── Accuracy table ─────────────────────────────────────────────────────────
    table_rows = []
    for vlm_name in MODELS:
        if vlm_name[0] in skip_models or vlm_name not in all_results:
            continue
        model_results = all_results[vlm_name]
        valid = [r['agg_credit'] for r in model_results if 'ERROR' not in r]
        per_example_acc = round(np.mean(valid) * 100, 1) if valid else float('nan')

        image_credits = {}
        for r in model_results:
            if 'ERROR' in r:
                continue
            image_base = r['example_id'].rsplit('-', 1)[0]
            image_credits.setdefault(image_base, []).append(r['agg_credit'])
        image_avgs    = [np.mean(c) for c in image_credits.values()]
        per_image_acc = round(np.mean(image_avgs) * 100, 1) if image_avgs else float('nan')

        table_rows.append({
            'vlm_name':        vlm_name[0],
            'per_example_acc': per_example_acc,
            'per_image_acc':   per_image_acc,
        })

    table_rows.sort(key=lambda r: r['per_image_acc'])
    acc_csv = os.path.join(result_dir, 'acc_table.csv')
    with open(acc_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['vlm_name', 'per_example_acc', 'per_image_acc'])
        writer.writeheader()
        writer.writerows(table_rows)
    print(f'  saved → {acc_csv}')

    print(f'\nDone! Results in {result_dir}')


if __name__ == '__main__':
    main()
