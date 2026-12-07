#!/usr/bin/env python3
"""
For each *-0-output.json in outputs_kevin_v1_5_07_1001/human_generated,
produce a side-by-side visualization: image on the left, question/options on the right.
Pass --correctness 1 to add a third panel (VLM binary heatmap) and save to
visualizations_with_correctnesses/ instead of visualizations/.

Usage:
    python make_human_vis.py              # no heatmap
    python make_human_vis.py --correctness 1  # with heatmap
"""

import argparse
import csv
import json
import os

from PIL import Image, ImageDraw, ImageFont

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR     = os.path.join(SCRIPT_DIR, "outputs_kevin_v1_5_07_1001", "human_generated")
IMAGES_DIR   = os.path.join(DATA_DIR, "all_images")
RESULTS_DIR  = os.path.join(SCRIPT_DIR, "results_pixmocap_human_generated")

IMG_HEIGHT      = 600
TEXT_PANEL_W    = 520
PADDING         = 28
FONT_SIZE_LABEL = 15
FONT_SIZE_BODY  = 17
BG_COLOR        = (245, 245, 245)
TEXT_COLOR      = (30, 30, 30)
LABEL_COLOR     = (90, 90, 90)
DIVIDER_COLOR   = (200, 200, 200)

# Short names match model_id.split("/")[-1] from level3_pixmocap.py MODELS
MODEL_NAMES = [
    "moonshotai.kimi-k2.5",
    "qwen.qwen3-vl-235b-a22b",
    "nvidia.nemotron-nano-12b-v2",
    "google.gemma-3-4b-it",
    "google.gemma-3-12b-it",
    "google.gemma-3-27b-it",
    "writer.palmyra-vision-7b",
    "us.mistral.pixtral-large-2502-v1:0",
    "us.meta.llama3-2-11b-instruct-v1:0",
    "us.meta.llama4-scout-17b-instruct-v1:0",
    "us.meta.llama4-maverick-17b-instruct-v1:0",
    "us.amazon.nova-pro-v1:0",
    "us.amazon.nova-2-pro-preview-20251202-v1:0",
    "us.anthropic.claude-haiku-4-5-20251001-v1:0",
    "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
    "us.anthropic.claude-opus-4-1-20250805-v1:0",
]

CORRECT_COLOR   = (76, 175, 80)    # green
INCORRECT_COLOR = (255, 255, 255)  # white
ERROR_COLOR     = (255, 210, 0)    # yellow
MISSING_COLOR   = (200, 200, 200)  # grey (no result file yet)
HEATMAP_CELL_W  = 36
HEATMAP_PAD     = 10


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


def render_text_panel(data: dict) -> Image.Image:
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
        for line in wrap_text(text, font_body, usable_w, draw):
            draw.text((PADDING, y), line, font=font_body, fill=TEXT_COLOR)
            y += draw.textbbox((0, 0), line, font=font_body)[3] + 3
        y += 6

    def draw_divider():
        nonlocal y
        y += 6
        draw.line([(PADDING, y), (TEXT_PANEL_W - PADDING, y)], fill=DIVIDER_COLOR, width=1)
        y += 10

    draw_label("Question")
    draw_body(data["question"])
    draw_divider()
    for key, val in data["options"].items():
        draw_label(f"Option {key}")
        draw_body(val)

    return panel


def load_all_results() -> dict[str, dict[str, str]]:
    """
    Load every results_<model>.csv from RESULTS_DIR.
    Returns {short_name: {example_id: status}} where status is
    "correct", "incorrect", or "error".
    """
    results: dict[str, dict[str, str]] = {}
    for name in MODEL_NAMES:
        csv_path = os.path.join(RESULTS_DIR, f"results_{name}.csv")
        if not os.path.isfile(csv_path):
            continue
        per_example: dict[str, str] = {}
        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["model_answer"] == "ERROR":
                    status = "error"
                elif row["correct"].strip().lower() == "true":
                    status = "correct"
                else:
                    status = "incorrect"
                per_example[row["id"]] = status
        results[name] = per_example
    return results


def get_correctness(results: dict, stem: str) -> list[str]:
    """
    Return a list of statuses (one per MODEL_NAMES entry) for the given example stem.
    Possible values: "correct", "incorrect", "error", "missing".
    """
    example_id = f"human_generated__{stem}"
    return [
        results.get(name, {}).get(example_id, "missing")
        for name in MODEL_NAMES
    ]


def render_heatmap_panel(statuses: list[str]) -> Image.Image:
    """1-column heatmap: green=correct, white=incorrect, yellow=error, grey=missing."""
    font_label = load_font(12)
    font_title = load_font(13)

    dummy_draw  = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    max_label_w = max(int(dummy_draw.textlength(n, font=font_label)) for n in MODEL_NAMES)

    title_h = HEATMAP_PAD + dummy_draw.textbbox((0, 0), "X", font=font_title)[3] + HEATMAP_PAD
    row_h   = (IMG_HEIGHT - title_h) // len(MODEL_NAMES)
    panel_w = HEATMAP_PAD + max_label_w + HEATMAP_PAD + HEATMAP_CELL_W + HEATMAP_PAD

    panel = Image.new("RGB", (panel_w, IMG_HEIGHT), BG_COLOR)
    draw  = ImageDraw.Draw(panel)

    title = "VLM Correctness"
    tw = draw.textlength(title, font=font_title)
    draw.text(((panel_w - tw) / 2, HEATMAP_PAD), title, font=font_title, fill=TEXT_COLOR)

    label_x = HEATMAP_PAD
    cell_x  = HEATMAP_PAD + max_label_w + HEATMAP_PAD

    color_map = {
        "correct":   CORRECT_COLOR,
        "incorrect": INCORRECT_COLOR,
        "error":     ERROR_COLOR,
        "missing":   MISSING_COLOR,
    }

    for i, (name, status) in enumerate(zip(MODEL_NAMES, statuses)):
        y_top    = title_h + i * row_h
        y_center = y_top + row_h // 2

        lw = draw.textlength(name, font=font_label)
        lh = draw.textbbox((0, 0), name, font=font_label)[3]
        draw.text((label_x + max_label_w - lw, y_center - lh // 2),
                  name, font=font_label, fill=TEXT_COLOR)

        margin = 3
        draw.rectangle(
            [cell_x + margin, y_top + margin,
             cell_x + HEATMAP_CELL_W - margin, y_top + row_h - margin],
            fill=color_map[status],
        )

    return panel


def make_vis(json_path: str, image_path: str, out_path: str,
             show_heatmap: bool, results: dict):
    with open(json_path) as f:
        raw = json.load(f)

    data = {k: v for k, v in raw.items() if k not in ("reasoning", "correct_answer")}

    img   = Image.open(image_path).convert("RGB")
    scale = IMG_HEIGHT / img.height
    img   = img.resize((int(img.width * scale), IMG_HEIGHT), Image.LANCZOS)

    text_panel = render_text_panel(data)

    panels = [img, text_panel]
    if show_heatmap:
        stem     = os.path.basename(json_path).split("-")[0]
        statuses = get_correctness(results, stem)
        panels.append(render_heatmap_panel(statuses))

    total_w  = sum(p.width for p in panels)
    combined = Image.new("RGB", (total_w, IMG_HEIGHT), BG_COLOR)
    x = 0
    for p in panels:
        combined.paste(p, (x, 0))
        x += p.width

    combined.save(out_path)
    print(f"  saved → {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--correctness", type=int, choices=[0, 1], default=0,
                        help="1 = add VLM correctness heatmap panel")
    args = parser.parse_args()

    show_heatmap = args.correctness == 1
    out_folder   = "visualizations_with_correctnesses" if show_heatmap else "visualizations"
    output_dir   = os.path.join(DATA_DIR, out_folder)
    os.makedirs(output_dir, exist_ok=True)

    results = load_all_results() if show_heatmap else {}
    if show_heatmap:
        print(f"Loaded results for {len(results)}/{len(MODEL_NAMES)} models\n")

    json_files = sorted(f for f in os.listdir(DATA_DIR) if f.endswith("-0-output.json"))
    print(f"Found {len(json_files)} questions — writing to {output_dir}\n")

    for fname in json_files:
        base       = fname.split("-")[0]
        json_path  = os.path.join(DATA_DIR, fname)
        image_path = os.path.join(IMAGES_DIR, f"{base}.png")

        if not os.path.isfile(image_path):
            print(f"  ⚠  Missing image for {fname}, skipping")
            continue

        out_path = os.path.join(output_dir, f"{base}_vis.png")
        make_vis(json_path, image_path, out_path, show_heatmap, results)


if __name__ == "__main__":
    main()
