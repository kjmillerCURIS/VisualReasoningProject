#!/usr/bin/env python3
"""
Randomly select 2 HumanGen L3 examples and produce visualizations:
  image | question + options | VLM correctness rates (agg_credit)
"""

import json
import os
import random
import sys

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_utils import load_HumanGen_data

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(SCRIPT_DIR, 'UniversalVLMInferenceResults', 'HumanGen', 'L3', 'full_results')
OUTPUT_DIR  = os.path.join(SCRIPT_DIR, 'humangen_l3_vis')

MODELS = [
    ('qwen.qwen3-vl-235b-a22b',                    'Qwen3-VL 235B'),
    ('google.gemma-3-4b-it',                        'Gemma-3 4B'),
    ('google.gemma-3-12b-it',                       'Gemma-3 12B'),
    ('google.gemma-3-27b-it',                       'Gemma-3 27B'),
    ('us.meta.llama3-2-11b-instruct-v1:0',          'Llama3.2 11B'),
    ('us.meta.llama4-scout-17b-instruct-v1:0',      'Llama4 Scout'),
    ('us.meta.llama4-maverick-17b-instruct-v1:0',   'Llama4 Maverick'),
    ('us.anthropic.claude-haiku-4-5-20251001-v1:0', 'Claude Haiku 4.5'),
    ('us.anthropic.claude-sonnet-4-5-20250929-v1:0','Claude Sonnet 4.5'),
    ('us.anthropic.claude-opus-4-1-20250805-v1:0',  'Claude Opus 4.1'),
    ('gemini-2.5-pro',                              'Gemini 2.5 Pro'),
]

def model_jsonl(model_id):
    return os.path.join(RESULTS_DIR, model_id.replace(':', '_') + '.jsonl')

IMG_HEIGHT    = 600
TEXT_PANEL_W  = 520
PADDING       = 28
FONT_SZ_LABEL = 15
FONT_SZ_BODY  = 17
BG_COLOR      = (245, 245, 245)
TEXT_COLOR    = (30, 30, 30)
LABEL_COLOR   = (90, 90, 90)
DIVIDER_COLOR = (200, 200, 200)

HEATMAP_PAD    = 10
HEATMAP_CELL_W = 72
GREEN = (76, 175, 80)
WHITE = (255, 255, 255)
GREY  = (200, 200, 200)


def lerp_color(c0, c1, t):
    return tuple(int(c0[i] + (c1[i] - c0[i]) * t) for i in range(3))


def load_font(size):
    for name in ('DejaVuSans.ttf', 'Arial.ttf', 'Helvetica.ttf'):
        for root_dir in ('/usr/share/fonts', '/usr/local/share/fonts',
                         '/System/Library/Fonts', '/Library/Fonts',
                         os.path.expanduser('~/Library/Fonts')):
            for root, _, files in os.walk(root_dir):
                if name in files:
                    return ImageFont.truetype(os.path.join(root, name), size)
    return ImageFont.load_default()


def wrap_text(text, font, max_width, draw):
    words = text.split()
    lines, current = [], ''
    for word in words:
        candidate = f'{current} {word}'.strip()
        if draw.textlength(candidate, font=font) <= max_width:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def render_text_panel(question, options):
    panel = Image.new('RGB', (TEXT_PANEL_W, IMG_HEIGHT), BG_COLOR)
    draw  = ImageDraw.Draw(panel)
    font_lbl = load_font(FONT_SZ_LABEL)
    font_bdy = load_font(FONT_SZ_BODY)
    usable_w = TEXT_PANEL_W - 2 * PADDING
    y = PADDING

    def draw_label(text):
        nonlocal y
        draw.text((PADDING, y), text.upper(), font=font_lbl, fill=LABEL_COLOR)
        y += draw.textbbox((0, 0), text, font=font_lbl)[3] + 4

    def draw_body(text):
        nonlocal y
        for line in wrap_text(text, font_bdy, usable_w, draw):
            draw.text((PADDING, y), line, font=font_bdy, fill=TEXT_COLOR)
            y += draw.textbbox((0, 0), line, font=font_bdy)[3] + 3
        y += 6

    def draw_divider():
        nonlocal y
        y += 6
        draw.line([(PADDING, y), (TEXT_PANEL_W - PADDING, y)],
                  fill=DIVIDER_COLOR, width=1)
        y += 10

    draw_label('Question')
    draw_body(question)
    draw_divider()
    for key, val in options.items():
        draw_label(f'Option {key}')
        draw_body(val)

    return panel


def render_correctness_panel(credits):
    """
    credits: list of (display_name, agg_credit | None) matching MODELS order.
    agg_credit in [0, 1]; None = missing.
    """
    font_lbl   = load_font(12)
    font_title = load_font(13)
    font_val   = load_font(11)

    dummy = ImageDraw.Draw(Image.new('RGB', (1, 1)))
    max_lbl_w = max(int(dummy.textlength(disp, font=font_lbl)) for _, disp in MODELS)

    title_h = HEATMAP_PAD + dummy.textbbox((0, 0), 'X', font=font_title)[3] + HEATMAP_PAD
    row_h   = (IMG_HEIGHT - title_h) // len(MODELS)
    panel_w = HEATMAP_PAD + max_lbl_w + HEATMAP_PAD + HEATMAP_CELL_W + HEATMAP_PAD

    panel = Image.new('RGB', (panel_w, IMG_HEIGHT), BG_COLOR)
    draw  = ImageDraw.Draw(panel)

    title = 'VLM Correctness'
    tw = draw.textlength(title, font=font_title)
    draw.text(((panel_w - tw) / 2, HEATMAP_PAD), title,
              font=font_title, fill=TEXT_COLOR)

    label_x = HEATMAP_PAD
    cell_x  = HEATMAP_PAD + max_lbl_w + HEATMAP_PAD

    for i, ((_, display), credit) in enumerate(zip(MODELS, credits)):
        y_top    = title_h + i * row_h
        y_center = y_top + row_h // 2

        lw = dummy.textlength(display, font=font_lbl)
        lh = dummy.textbbox((0, 0), display, font=font_lbl)[3]
        draw.text((label_x + max_lbl_w - lw, y_center - lh // 2),
                  display, font=font_lbl, fill=TEXT_COLOR)

        margin    = 3
        cell_rect = [cell_x + margin, y_top + margin,
                     cell_x + HEATMAP_CELL_W - margin, y_top + row_h - margin]

        if credit is None:
            cell_color = GREY
            val_text   = '—'
        else:
            cell_color = lerp_color(WHITE, GREEN, credit)
            val_text   = f'{credit * 100:.0f}%'

        draw.rectangle(cell_rect, fill=cell_color, outline=(160, 160, 160), width=1)

        vw = dummy.textlength(val_text, font=font_val)
        vh = dummy.textbbox((0, 0), val_text, font=font_val)[3]
        cx = (cell_rect[0] + cell_rect[2]) / 2
        cy = (cell_rect[1] + cell_rect[3]) / 2
        draw.text((cx - vw / 2, cy - vh / 2), val_text,
                  font=font_val, fill=TEXT_COLOR)

    return panel


def load_all_credits():
    credits = {}   # model_id -> {example_id: agg_credit}
    for model_id, _ in MODELS:
        path = model_jsonl(model_id)
        if not os.path.exists(path):
            credits[model_id] = {}
            continue
        per_ex = {}
        with open(path) as f:
            for line in f:
                entry = json.loads(line)
                per_ex[entry['example_id']] = entry.get('agg_credit')  # None on ERROR lines
        credits[model_id] = per_ex
    return credits


def make_vis(example_id, question, options, image_path, credits_by_model, out_path):
    img   = Image.open(image_path).convert('RGB')
    scale = IMG_HEIGHT / img.height
    img   = img.resize((int(img.width * scale), IMG_HEIGHT), Image.LANCZOS)

    text_panel  = render_text_panel(question, options)
    per_model   = [credits_by_model.get(mid, {}).get(example_id)
                   for mid, _ in MODELS]
    right_panel = render_correctness_panel(per_model)

    total_w  = img.width + text_panel.width + right_panel.width
    combined = Image.new('RGB', (total_w, IMG_HEIGHT), BG_COLOR)
    combined.paste(img, (0, 0))
    combined.paste(text_panel, (img.width, 0))
    combined.paste(right_panel, (img.width + text_panel.width, 0))
    combined.save(out_path)
    print(f'  saved → {out_path}')


def main():
    random.seed(21)

    print('Loading HumanGen data...')
    _, _, l3_to_question, _, _ = load_HumanGen_data(ignore_status=False)
    print(f'  {len(l3_to_question)} L3 questions')

    print('Loading VLM results...')
    credits_by_model = load_all_credits()

    # Gather image paths from the first model's JSONL
    image_paths = {}
    first_model = MODELS[0][0]
    with open(model_jsonl(first_model)) as f:
        for line in f:
            entry = json.loads(line)
            image_paths[entry['example_id']] = entry['image_path']

    candidates = [
        qid for qid in l3_to_question
        if qid in image_paths and os.path.exists(image_paths[qid])
    ]
    print(f'  {len(candidates)} qualifying examples')

    selected = random.sample(candidates, 2)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for qid in selected:
        q       = l3_to_question[qid]
        out     = os.path.join(OUTPUT_DIR, f'{qid}_vis.png')
        make_vis(qid, q['question'], q['options'], image_paths[qid],
                 credits_by_model, out)


if __name__ == '__main__':
    main()
