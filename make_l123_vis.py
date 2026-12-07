#!/usr/bin/env python3
"""
Randomly select 1 AIGen L3 and 1 HumanGen L3, then visualize:
  image  |  right panel: L3 question + options (top), L1/L2 questions (below)

Uses ignore_status=False so NOT_CRITICAL / LOW_QUALITY questions are excluded.
"""

import os
import random
import sys

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_utils import load_AIGen_data, load_HumanGen_data

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, 'l123_vis')

PADDING       = 24
FONT_SZ_LABEL = 13
FONT_SZ_BODY  = 15
FONT_SZ_SMALL = 12
BG_COLOR      = (245, 245, 245)
TEXT_COLOR    = (30, 30, 30)
LABEL_COLOR   = (90, 90, 90)
DIVIDER_COLOR = (200, 200, 200)
SECTION_DIVIDER_COLOR = (150, 150, 150)
L1_BADGE_BG   = (59, 130, 246)
L2_BADGE_BG   = (168, 85, 247)
BADGE_FG      = (255, 255, 255)

RIGHT_PANEL_W = 520
IMG_MAX_H     = 700


def load_font(size):
    for name in ('DejaVuSans.ttf', 'Arial.ttf', 'Helvetica.ttf'):
        for root_dir in ('/usr/share/fonts', '/usr/local/share/fonts',
                         '/System/Library/Fonts', '/Library/Fonts',
                         os.path.expanduser('~/Library/Fonts')):
            for root, _, files in os.walk(root_dir):
                if name in files:
                    return ImageFont.truetype(os.path.join(root, name), size)
    return ImageFont.load_default()


def load_font_bold(size):
    for name in ('DejaVuSans-Bold.ttf', 'Arial Bold.ttf', 'Helvetica-Bold.ttf'):
        for root_dir in ('/usr/share/fonts', '/usr/local/share/fonts',
                         '/System/Library/Fonts', '/Library/Fonts',
                         os.path.expanduser('~/Library/Fonts')):
            for root, _, files in os.walk(root_dir):
                if name in files:
                    return ImageFont.truetype(os.path.join(root, name), size)
    return load_font(size)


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


def q_category(q):
    return q['category'] if 'category' in q else q['relation_type']


def measure_right_panel_height(question, options, l12_questions):
    dummy_img  = Image.new('RGB', (1, 1))
    dummy_draw = ImageDraw.Draw(dummy_img)
    font_lbl   = load_font(FONT_SZ_LABEL)
    font_bdy   = load_font(FONT_SZ_BODY)
    font_badge = load_font_bold(FONT_SZ_SMALL)
    usable_w   = RIGHT_PANEL_W - 2 * PADDING

    def lh(font, text):
        return dummy_draw.textbbox((0, 0), text, font=font)[3]

    y = PADDING
    # L3 section
    y += lh(font_lbl, 'QUESTION') + 4
    for line in wrap_text(question, font_bdy, usable_w, dummy_draw):
        y += lh(font_bdy, line) + 3
    y += 6
    y += 16  # divider
    for key, val in options.items():
        y += lh(font_lbl, f'OPTION {key}') + 4
        for line in wrap_text(val, font_bdy, usable_w, dummy_draw):
            y += lh(font_bdy, line) + 3
        y += 6
    # section divider between L3 and L1/L2
    y += PADDING + 14

    # L1/L2 section title
    y += lh(font_bdy, 'L1 / L2 Questions') + 10
    y += 12  # divider

    for q in l12_questions:
        bh = lh(font_badge, 'L1') + 6
        y += bh + 6
        for line in wrap_text(q['question'], font_bdy, usable_w, dummy_draw):
            y += lh(font_bdy, line) + 3
        y += 6 + 14  # spacing + inter-question divider

    y += PADDING
    return y


def render_right_panel(question, options, l12_questions, height):
    panel      = Image.new('RGB', (RIGHT_PANEL_W, height), BG_COLOR)
    draw       = ImageDraw.Draw(panel)
    font_lbl   = load_font(FONT_SZ_LABEL)
    font_bdy   = load_font(FONT_SZ_BODY)
    font_title = load_font_bold(FONT_SZ_BODY)
    font_badge = load_font_bold(FONT_SZ_SMALL)
    font_cat   = load_font(FONT_SZ_SMALL)
    usable_w   = RIGHT_PANEL_W - 2 * PADDING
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

    def draw_thin_divider():
        nonlocal y
        y += 6
        draw.line([(PADDING, y), (RIGHT_PANEL_W - PADDING, y)],
                  fill=DIVIDER_COLOR, width=1)
        y += 10

    # ── L3 section ────────────────────────────────────────────────────────────
    draw_label('Question')
    draw_body(question)
    draw_thin_divider()
    for key, val in options.items():
        draw_label(f'Option {key}')
        draw_body(val)

    # ── Section divider ───────────────────────────────────────────────────────
    y += PADDING
    draw.line([(0, y), (RIGHT_PANEL_W, y)], fill=SECTION_DIVIDER_COLOR, width=2)
    y += 12

    # ── L1/L2 section title ───────────────────────────────────────────────────
    draw.text((PADDING, y), 'L1 / L2 Questions', font=font_title, fill=TEXT_COLOR)
    y += draw.textbbox((0, 0), 'L1 / L2 Questions', font=font_title)[3] + 10
    draw.line([(PADDING, y), (RIGHT_PANEL_W - PADDING, y)],
              fill=DIVIDER_COLOR, width=1)
    y += 12

    # ── L1/L2 questions ───────────────────────────────────────────────────────
    for q in l12_questions:
        level     = q.get('level', '?')
        cat       = q_category(q)
        badge_bg  = L1_BADGE_BG if level == 1 else L2_BADGE_BG
        badge_lbl = f'L{level}'

        bw = int(draw.textlength(badge_lbl, font=font_badge)) + 10
        bh = draw.textbbox((0, 0), badge_lbl, font=font_badge)[3] + 6
        badge_rect = [PADDING, y, PADDING + bw, y + bh]
        draw.rounded_rectangle(badge_rect, radius=3, fill=badge_bg)
        draw.text((PADDING + 5, y + 3), badge_lbl, font=font_badge, fill=BADGE_FG)

        cat_x = PADDING + bw + 8
        cat_y = y + (bh - draw.textbbox((0, 0), cat, font=font_cat)[3]) // 2
        draw.text((cat_x, cat_y), cat, font=font_cat, fill=LABEL_COLOR)
        y += bh + 6

        for line in wrap_text(q['question'], font_bdy, usable_w, draw):
            draw.text((PADDING, y), line, font=font_bdy, fill=TEXT_COLOR)
            y += draw.textbbox((0, 0), line, font=font_bdy)[3] + 3
        y += 6

        draw.line([(PADDING, y + 1), (RIGHT_PANEL_W - PADDING, y + 1)],
                  fill=DIVIDER_COLOR, width=1)
        y += 14

    return panel


def make_vis(label, l3_id, l3_question, l12_questions, image_path):
    right_h = measure_right_panel_height(
        l3_question['question'], l3_question['options'], l12_questions)

    img   = Image.open(image_path).convert('RGB')
    scale = right_h / img.height
    img   = img.resize((int(img.width * scale), right_h), Image.LANCZOS)

    right_panel = render_right_panel(
        l3_question['question'], l3_question['options'], l12_questions, right_h)

    combined = Image.new('RGB', (img.width + right_panel.width, right_h), BG_COLOR)
    combined.paste(img, (0, 0))
    combined.paste(right_panel, (img.width, 0))

    out_path = os.path.join(OUTPUT_DIR, f'{label}_{l3_id}_vis.png')
    combined.save(out_path)
    print(f'  saved → {out_path}')


def pick_example(l3_to_image, l3_to_l12s, l3_to_question, image_to_path, l12_to_question):
    candidates = [
        l3_id for l3_id in l3_to_question
        if l3_to_l12s.get(l3_id)
        and os.path.exists(image_to_path.get(l3_to_image.get(l3_id, ''), ''))
    ]
    l3_id      = random.choice(candidates)
    l12_qs     = [l12_to_question[lid] for lid in l3_to_l12s[l3_id]]
    image_path = image_to_path[l3_to_image[l3_id]]
    return l3_id, l12_qs, image_path


def main():
    random.seed(42)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print('Loading AIGen data...')
    ai_l3_to_img, ai_l3_to_l12s, ai_l3_to_q, ai_l12_to_q, ai_img_to_path = \
        load_AIGen_data(ignore_status=False)
    print(f'  {len(ai_l3_to_q)} L3 questions')

    print('Loading HumanGen data...')
    hg_l3_to_img, hg_l3_to_l12s, hg_l3_to_q, hg_l12_to_q, hg_img_to_path = \
        load_HumanGen_data(ignore_status=False)
    print(f'  {len(hg_l3_to_q)} L3 questions')

    print('Selecting AIGen example...')
    ai_id, ai_l12s, ai_img = pick_example(
        ai_l3_to_img, ai_l3_to_l12s, ai_l3_to_q, ai_img_to_path, ai_l12_to_q)
    print(f'  {ai_id}  ({len(ai_l12s)} L1/L2 questions)')
    make_vis('AIGen', ai_id, ai_l3_to_q[ai_id], ai_l12s, ai_img)

    print('Selecting HumanGen example...')
    hg_id, hg_l12s, hg_img = pick_example(
        hg_l3_to_img, hg_l3_to_l12s, hg_l3_to_q, hg_img_to_path, hg_l12_to_q)
    print(f'  {hg_id}  ({len(hg_l12s)} L1/L2 questions)')
    make_vis('HumanGen', hg_id, hg_l3_to_q[hg_id], hg_l12s, hg_img)


if __name__ == '__main__':
    main()
