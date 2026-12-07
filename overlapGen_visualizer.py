#!/usr/bin/env python3
"""
overlapGen_visualizer.py

For each image that has human-generated questions, visualize the corresponding
AI-generated question (which hasn't been manually reviewed yet).

The AIGen json lives at:
    <human_gen_parent>/generated/suitable/<image_id>-0-output.json

The image lives at:
    <human_gen_dir>/all_images/<image_id>.png

Usage:
    python3 overlapGen_visualizer.py --vis-dir <output_dir>
    python3 overlapGen_visualizer.py --vis-dir <output_dir> --pptx   # also write a .pptx
"""

import argparse
import io
import json
import os
import re

from PIL import Image, ImageDraw, ImageFont

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

HUMAN_GEN_DIRS = [
    os.path.join(SCRIPT_DIR, 'outputs_kevin_v1_5_07_1001/human_generated'),
    os.path.join(SCRIPT_DIR, 'outputs_kevin_v1_5_07_2002/human_generated'),
    os.path.join(SCRIPT_DIR, 'outputs_kevin_v1_5_20_3003/human_generated'),
    os.path.join(SCRIPT_DIR, 'outputs_kevin_v1_5_20_4004/human_generated'),
    os.path.join(SCRIPT_DIR, 'outputs_kevin_v1_5_20_5005/human_generated'),
]

IMG_HEIGHT      = 700
TEXT_PANEL_W    = 560
PADDING         = 28
FONT_SIZE_LABEL = 14
FONT_SIZE_BODY  = 16
BG_COLOR        = (245, 245, 245)
TEXT_COLOR      = (30, 30, 30)
LABEL_COLOR     = (90, 90, 90)
CORRECT_COLOR   = (34, 139, 34)
DIVIDER_COLOR   = (200, 200, 200)


# ── Font & text helpers ────────────────────────────────────────────────────────

def load_font(size: int):
    for name in ('DejaVuSans.ttf', 'Arial.ttf', 'Helvetica.ttf'):
        for search in ('/usr/share/fonts', '/usr/local/share/fonts',
                       '/System/Library/Fonts', '/Library/Fonts',
                       os.path.expanduser('~/Library/Fonts')):
            for root, _, files in os.walk(search):
                if name in files:
                    return ImageFont.truetype(os.path.join(root, name), size)
    return ImageFont.load_default()


def wrap_text(text: str, font, max_width: int, draw: ImageDraw.ImageDraw) -> list[str]:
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


# ── Text panel ─────────────────────────────────────────────────────────────────

def measure_text_panel_height(data: dict) -> int:
    """Compute how tall the text panel needs to be for this question."""
    dummy_img  = Image.new('RGB', (TEXT_PANEL_W, 4000), BG_COLOR)
    dummy_draw = ImageDraw.Draw(dummy_img)
    font_label = load_font(FONT_SIZE_LABEL)
    font_body  = load_font(FONT_SIZE_BODY)
    usable_w   = TEXT_PANEL_W - 2 * PADDING
    y = PADDING

    def measure_label(text):
        nonlocal y
        y += dummy_draw.textbbox((0, 0), text, font=font_label)[3] + 4

    def measure_body(text):
        nonlocal y
        for line in wrap_text(text, font_body, usable_w, dummy_draw):
            y += dummy_draw.textbbox((0, 0), line, font=font_body)[3] + 3
        y += 6

    def measure_divider():
        nonlocal y
        y += 16

    measure_label('Question')
    measure_body(data.get('question', ''))
    measure_divider()
    for key, val in data.get('options', {}).items():
        measure_label(f'Option {key}')
        measure_body(val)
    measure_divider()
    measure_label('Correct Answer')
    measure_body(data.get('correct_answer', ''))
    measure_divider()
    measure_label('Reasoning')
    measure_body(data.get('reasoning', ''))

    return y + PADDING


def render_text_panel(data: dict, height: int) -> Image.Image:
    panel = Image.new('RGB', (TEXT_PANEL_W, height), BG_COLOR)
    draw  = ImageDraw.Draw(panel)

    font_label = load_font(FONT_SIZE_LABEL)
    font_body  = load_font(FONT_SIZE_BODY)
    usable_w   = TEXT_PANEL_W - 2 * PADDING
    y = PADDING

    def draw_label(text, color=LABEL_COLOR):
        nonlocal y
        draw.text((PADDING, y), text.upper(), font=font_label, fill=color)
        y += draw.textbbox((0, 0), text, font=font_label)[3] + 4

    def draw_body(text, color=TEXT_COLOR):
        nonlocal y
        for line in wrap_text(text, font_body, usable_w, draw):
            draw.text((PADDING, y), line, font=font_body, fill=color)
            y += draw.textbbox((0, 0), line, font=font_body)[3] + 3
        y += 6

    def draw_divider():
        nonlocal y
        y += 6
        draw.line([(PADDING, y), (TEXT_PANEL_W - PADDING, y)],
                  fill=DIVIDER_COLOR, width=1)
        y += 10

    draw_label('Question')
    draw_body(data.get('question', ''))
    draw_divider()
    for key, val in data.get('options', {}).items():
        draw_label(f'Option {key}')
        draw_body(val)
    draw_divider()
    draw_label('Correct Answer', color=CORRECT_COLOR)
    draw_body(data.get('correct_answer', ''), color=CORRECT_COLOR)
    draw_divider()
    draw_label('Reasoning')
    draw_body(data.get('reasoning', ''))

    return panel


# ── Per-question visualization ─────────────────────────────────────────────────

def make_vis(json_path: str, image_path: str, out_path: str) -> None:
    with open(json_path) as f:
        data = json.load(f)

    panel_h = max(measure_text_panel_height(data), IMG_HEIGHT)

    img   = Image.open(image_path).convert('RGB')
    scale = panel_h / img.height
    img   = img.resize((int(img.width * scale), panel_h), Image.LANCZOS)

    text_panel = render_text_panel(data, panel_h)

    combined = Image.new('RGB', (img.width + TEXT_PANEL_W, panel_h), BG_COLOR)
    combined.paste(img, (0, 0))
    combined.paste(text_panel, (img.width, 0))
    combined.save(out_path)
    print(f'  saved → {out_path}')


# ── Main ───────────────────────────────────────────────────────────────────────

def collect_examples() -> list[dict]:
    """
    Walk all HUMAN_GEN_DIRS and collect unique images that have a corresponding
    AIGen question json in ../generated/suitable/.
    Returns list of {image_id, json_path, image_path}.
    """
    l3_pattern = re.compile(r'^(\d+)-\d+-output\.json$')
    seen       = set()
    examples   = []

    for hgen_dir in HUMAN_GEN_DIRS:
        suitable_dir = os.path.join(os.path.dirname(hgen_dir), 'generated', 'suitable')
        images_dir   = os.path.join(hgen_dir, 'all_images')

        for fname in sorted(os.listdir(hgen_dir)):
            m = l3_pattern.match(fname)
            if not m:
                continue
            image_id = m.group(1)
            if image_id in seen:
                continue
            seen.add(image_id)

            json_path  = os.path.join(suitable_dir, f'{image_id}-0-output.json')
            image_path = os.path.join(images_dir, f'{image_id}.png')

            if not os.path.isfile(json_path):
                print(f'  ⚠  No AIGen json for {image_id} in {suitable_dir}, skipping')
                continue
            if not os.path.isfile(image_path):
                print(f'  ⚠  No image for {image_id} in {images_dir}, skipping')
                continue

            examples.append({
                'image_id':   image_id,
                'json_path':  json_path,
                'image_path': image_path,
            })

    return examples


def write_pptx(png_paths: list[str], out_path: str) -> None:
    from pptx import Presentation
    from pptx.util import Inches, Pt
    from pptx.enum.text import PP_ALIGN

    prs = Presentation()
    # Use a wide blank layout (16:9)
    prs.slide_width  = Inches(13.33)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]  # blank

    for png_path in png_paths:
        slide = prs.slides.add_slide(blank_layout)

        # Open image to get aspect ratio, then fit to slide
        with Image.open(png_path) as img:
            img_w, img_h = img.size

        slide_w = prs.slide_width
        slide_h = prs.slide_height

        scale   = min(slide_w / img_w, slide_h / img_h)
        disp_w  = int(img_w * scale)
        disp_h  = int(img_h * scale)
        left    = (slide_w - disp_w) // 2
        top     = (slide_h - disp_h) // 2

        slide.shapes.add_picture(png_path, left, top, disp_w, disp_h)

    prs.save(out_path)
    print(f'Wrote {len(png_paths)}-slide deck → {out_path}')


def main():
    parser = argparse.ArgumentParser(
        description='Visualize AI-generated questions for images that have human-gen questions.')
    parser.add_argument('--vis-dir', required=True,
                        help='Directory to write visualizations and paths.json')
    parser.add_argument('--pptx', action='store_true',
                        help='Also write a PowerPoint file importable into Google Slides')
    args = parser.parse_args()

    vis_dir = os.path.abspath(args.vis_dir)
    os.makedirs(vis_dir, exist_ok=True)

    examples = collect_examples()
    print(f'Found {len(examples)} unique images with AIGen questions\n')

    png_paths = []
    for ex in examples:
        out_path = os.path.join(vis_dir, f'{ex["image_id"]}_vis.png')
        make_vis(ex['json_path'], ex['image_path'], out_path)
        png_paths.append(out_path)

    paths_json = os.path.join(vis_dir, 'paths.json')
    with open(paths_json, 'w') as f:
        json.dump([ex['json_path'] for ex in examples], f, indent=2)
    print(f'\nWrote {len(examples)} paths → {paths_json}')

    if args.pptx:
        pptx_path = os.path.join(vis_dir, 'overlapGen_review.pptx')
        write_pptx(sorted(png_paths), pptx_path)


if __name__ == '__main__':
    main()
