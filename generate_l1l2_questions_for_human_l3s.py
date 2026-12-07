"""
Generate Level 1 and Level 2 questions for human-curated Level 3 QA pairs.

Usage:
    python generate_l1l2_questions_for_human_l3s.py folder1,folder2,...
    python generate_l1l2_questions_for_human_l3s.py folder1 folder2 ...

Each folder should contain files matching <index>-<qnum>-output.json.
The corresponding image is at <folder>/all_images/<index>.png.
Output is written to <folder>/<index>-<qnum>-output-L1L2.json.

Must be run from the kevinsExampleGeneration directory so that
load_pixmocap_parquets() can find pixmocap/parquets/*.parquet.

Dependencies:
    pip install google-generativeai pillow pandas pyarrow
"""

import json
import re
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Level 1 taxonomy definition
# ---------------------------------------------------------------------------

LEVEL1_TAXONOMY = [
    "fine_grained",
    "ocr",
    "counting",
    "action",
    "color",
    "scene_state",
    "object_recognition",
    "localization",
    "texture_material",
    "orientation",
    "emotion",
    "other"
]

# ---------------------------------------------------------------------------
# ICL examples — images loaded from L1L2_ICL_examples/ next to this script
# ---------------------------------------------------------------------------

_SCRIPT_DIR = Path(__file__).resolve().parent

GOOD_EXAMPLE_1 = {
    "image": _SCRIPT_DIR / "L1L2_ICL_examples" / "knife_whale.png",
    "level3_qa": {
        "question": "What part of the animal is used to perform the object's main function?",
        "options": {"A": "Its head.", "B": "Its tail."},
        "correct_answer": "A",
        "reasoning": (
            "The object is a knife that is shaped like a whale. The main function of a knife "
            "is to cut, which is done with the sharp edge of the blade. The handle (the "
            "non-functional part) has a wavy shape, suggesting it is the tail and the blade "
            "is the head. The only other relevant visual cue is the hole near the top of the "
            "blade resembling an eye, which does not conflict its role as the head."
        ),
    },
    "level1_questions": [
        {
            "level": 1,
            "category": "object_recognition",
            "question": "What is the main object in the image?",
            "options": {"A": "A knife.", "B": "A wooden floor."},
            "correct_answer": "A",
        },
        {
            "level": 1,
            "category": "scene_state",
            "question": "What is the shape of the main object?",
            "options": {"A": "It is shaped like a ship.", "B": "It is shaped like a whale."},
            "correct_answer": "B",
        },
        {
            "level": 1,
            "category": "fine_grained",
            "question": "What does the hole in the blade resemble?",
            "options": {"A": "A whale's eye.", "B": "A spot on a whale's tail."},
            "correct_answer": "A",
        },
    ],
    "level2_questions": [
        {
            "level": 2,
            "relation_type": "spatial",
            "question": "Where is the handle relative to the blade?",
            "options": {"A": "To the right of the blade.", "B": "To the left of the blade."},
            "correct_answer": "A",
        },
        {
            "level": 2,
            "relation_type": "spatial",
            "question": "Where is the small hole located on the object?",
            "options": {"A": "Near the blade.", "B": "Near the base of the handle"},
            "correct_answer": "A",
        },
        {
            "level": 2,
            "relation_type": "spatial",
            "question": "Where is the hole relative to the handle?",
            "options": {"A": "To the right", "B": "To the left."},
            "correct_answer": "B",
        },
    ],
}

GOOD_EXAMPLE_2 = {
    "image": _SCRIPT_DIR / "L1L2_ICL_examples" / "monkey_human.png",
    "level3_qa": {
        "question": "Based on the repeated behavior shown across these four scenes, what is a likely future outcome?",
        "options": {
            "A": "The monkey will learn to avoid humans as a potential threat.",
            "B": "The monkey might will learn to be friendly and calm around humans.",
        },
        "correct_answer": "B",
        "reasoning": (
            "The four images (A, B, C, and D) consistently show a monkey interacting closely "
            "with humans, reaching out its hand as if begging for or taking something, likely "
            "food. This repeated positive reinforcement from humans leads to habituation, where "
            "the monkey loses its natural fear and becomes comfortable around people. "
        ),
    },
    "level1_questions": [
        {
            "level": 1,
            "category": "object_recognition",
            "question": "Who are the main subjects in the image?",
            "options": {"A": "A monkey and a human.", "B": "Two monkeys."},
            "correct_answer": "A",
        },
        {
            "level": 1,
            "category": "counting",
            "question": "How many distinct scenes are shown in the image?",
            "options": {"A": "Two.", "B": "Four."},
            "correct_answer": "B",
        },
        {
            "level": 1,
            "category": "action",
            "question": "What is the monkey doing in the scenes?",
            "options": {
                "A": "Sitting still and observing the human from a distance.",
                "B": "Reaching its hand out toward the human.",
            },
            "correct_answer": "B",
        },
    ],
    "level2_questions": [
        {
            "level": 2,
            "relation_type": "interactional",
            "question": "What is the interaction between the human and the monkey?",
            "options": {
                "A": "The human is chasing the monkey away.",
                "B": "The monkey is reaching out toward the human, as if begging or taking something.",
            },
            "correct_answer": "B",
        },
        {
            "level": 2,
            "relation_type": "social/emotional",
            "question": "How is the monkey being affected by the human's presence?",
            "options": {
                "A": "The monkey appears fearful and is trying to flee.",
                "B": "The monkey appears comfortable and is approaching the human.",
            },
            "correct_answer": "B",
        },
    ],
}

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

LEVEL1_TAXONOMY_BLOCK = """
LEVEL 1 TAXONOMY — every Level 1 question must have a "category" field set to exactly one of:

  fine_grained        — Detailed identification beyond basic recognition (e.g. species, breed, model, variety).
  ocr                 — Reading or identifying text that is visible in the image.
  counting            — How many instances of something are present in the image.
  action              — What action or activity is being performed by a subject.
  color               — The color of an object, region, or surface.
  scene_state         — The overall scene class OR the state/condition of an object (e.g. cooked vs. raw, open vs. closed).
  object_recognition  — Identifying what a particular object is.
  localization        — Providing or referencing the location of an object.
  texture_material    — The texture pattern or material composition of a surface or object.
  orientation         — The orientation, facing direction, or pose of an object.
  emotion             — The emotion expressed by a person or subject in the image.
  other               — Does not fit into any category.

Choose the single most appropriate category for each Level 1 question. Do NOT invent new category names.
"""

SYSTEM_PROMPT = """\
You are an expert at generating visual perception and reasoning questions for evaluating vision-language models (VLMs).

Given an image and an existing "Level 3" reasoning question (which requires complex multi-step inference), your job is to generate simpler
"Level 1" and "Level 2" questions that test the VISUAL UNDERSTANDING that underlies the Level 3 answer.

DEFINITIONS:
- **Level 1 — Nodes + Attributes**: Perceptual questions about individual objects and their attributes.
  Examples: "What is the main object?", "What color is X?", "What shape is Y?", "What is Z made of?"
""" + LEVEL1_TAXONOMY_BLOCK + """
- **Level 2 — Relationships**: Questions about relationships between objects in the scene.
  These should cover one or more of:
  - spatial: "Where is X relative to Y?"
  - interactional: "What is the interaction between X and Y?"
  - social/emotional: "How is X being affected by Y?"
  - functional: "What is X being used for in relation to Y?"

REQUIREMENTS for ALL questions:
- Each question must have exactly TWO choices: A and B, one correct and one plausible distractor.
- The question must be answerable by looking at the image (visual cues must be present).
- The question should NOT be answerable from the question text alone (both options should sound plausible without seeing the image).
- Do NOT reference the Level 3 question or its answer explicitly.
- Questions should be about concrete, observable visual facts — NOT speculation or inference.

OUTPUT FORMAT:
Return ONLY a JSON object with two keys: "level1" (list) and "level2" (list).
Each item in the Level 1 list is a question dict with keys:
  - "level": 1
  - "category": one of the Level 1 taxonomy strings listed above (e.g. "object_recognition", "color", "action", ...)
  - "question": string
  - "options": {"A": "...", "B": "..."}
  - "correct_answer": "A" or "B"

Each item in the Level 2 list is a question dict with keys:
  - "level": 2
  - "relation_type": one of "spatial", "interactional", "social/emotional", "functional"
  - "question": string
  - "options": {"A": "...", "B": "..."}
  - "correct_answer": "A" or "B"

You should generate as many Level 1 and Level 2 questions as you see fit to determine true understanding of the Level 3 question.
You also don't need to cover all 4 relationship types in the Level 2 questions, only the relationships that are suitable.
Similarly, you do not need to cover all Level 1 categories — only generate questions for categories that are relevant and observable in the image.

Here are in-context examples showing the Level 3 QA and the corresponding Level 1 and Level 2 questions:
"""

SYSTEM_PROMPT_PART_2 = """\

---
Now generate Level 1 and Level 2 questions for this new image.

The existing Level 3 QA for this image (use it to understand what visual elements matter, but do NOT reproduce it):
{level3_qa}

Return ONLY a JSON object formatted exactly like:
{{
  "level1": [
    {{
      "level": 1,
      "category": "object_recognition",
      "question": "...",
      "options": {{"A": "...", "B": "..."}},
      "correct_answer": "A"
    }},
    ...
  ],
  "level2": [
    {{
      "level": 2,
      "relation_type": "spatial",
      "question": "...",
      "options": {{"A": "...", "B": "..."}},
      "correct_answer": "B"
    }},
    ...
  ]
}}
"""

# ---------------------------------------------------------------------------
# Gemini API call
# ---------------------------------------------------------------------------

def build_prompt_content(target_image_path: Path, level3_qa: dict,
                         example_images: dict) -> list:
    from PIL import Image as PILImage

    target_img = PILImage.open(target_image_path).convert("RGB")
    content = [SYSTEM_PROMPT]

    content.append("=== GOOD EXAMPLE 1 (Knife shaped like a whale) ===")
    content.append("IMAGE:")
    if example_images.get("ex1") is not None:
        content.append(example_images["ex1"])
    content.append("Level 3 QA (for context):")
    content.append(json.dumps(GOOD_EXAMPLE_1["level3_qa"], indent=2))
    content.append("Generated LEVEL 1 questions (note the 'category' field for each):")
    content.append(json.dumps(GOOD_EXAMPLE_1["level1_questions"], indent=2))
    content.append("Generated LEVEL 2 questions:")
    content.append(json.dumps(GOOD_EXAMPLE_1["level2_questions"], indent=2))

    content.append("=== GOOD EXAMPLE 2 (Monkey interacting with humans) ===")
    content.append("IMAGE:")
    if example_images.get("ex2") is not None:
        content.append(example_images["ex2"])
    content.append("Level 3 QA (for context):")
    content.append(json.dumps(GOOD_EXAMPLE_2["level3_qa"], indent=2))
    content.append("Generated LEVEL 1 questions (note the 'category' field for each):")
    content.append(json.dumps(GOOD_EXAMPLE_2["level1_questions"], indent=2))
    content.append("Generated LEVEL 2 questions:")
    content.append(json.dumps(GOOD_EXAMPLE_2["level2_questions"], indent=2))

    content.append(
        SYSTEM_PROMPT_PART_2.format(level3_qa=json.dumps(level3_qa, indent=2))
    )
    content.append(target_img)

    return content


def call_gemini(target_image_path: Path, level3_qa: dict, client,
                example_images: dict) -> dict:
    content = build_prompt_content(target_image_path, level3_qa, example_images)

    response = client.generate_content(
        content,
        generation_config={"temperature": 0.7, "max_output_tokens": 4096},
    )

    raw = response.text.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[-1]
        raw = raw.rsplit("```", 1)[0].strip()

    try:
        result = json.loads(raw)
        if "level1" not in result or "level2" not in result:
            raise ValueError("Missing 'level1' or 'level2' key in response")
        for q in result.get("level1", []):
            if "category" not in q:
                print(f"\n    ⚠  Level 1 question missing 'category': {q.get('question', '')[:60]}")
            elif q["category"] not in LEVEL1_TAXONOMY:
                print(f"\n    ⚠  Unknown Level 1 category '{q['category']}' — keeping as-is.")
        return result
    except (json.JSONDecodeError, ValueError) as exc:
        print(f"\n    ⚠  JSON parse error: {exc} — saving raw text instead.")
        return {"parse_error": str(exc), "raw_response": raw}


# ---------------------------------------------------------------------------
# Example image loader
# ---------------------------------------------------------------------------

def load_example_images() -> dict:
    from PIL import Image as PILImage

    result = {}
    for key, cfg in [("ex1", GOOD_EXAMPLE_1), ("ex2", GOOD_EXAMPLE_2)]:
        p = cfg["image"]
        if not p or not Path(p).exists():
            print(f"  ⚠  Example image not found: '{p}' — will omit from prompt.")
            result[key] = None
        else:
            result[key] = PILImage.open(p).convert("RGB")
    return result


# ---------------------------------------------------------------------------
# Discover L3 JSON files in an input folder
# ---------------------------------------------------------------------------

_L3_JSON_RE = re.compile(r'^(\d+)-(\d+)-output\.json$')


def discover_samples(folder: Path, pixmocap_data: list) -> list[dict]:
    """
    Find all <index>-<qnum>-output.json files in folder.
    Image is at folder/all_images/<index>.png.
    Caption is looked up from pixmocap_data by numeric index.
    """
    samples = []
    for json_path in sorted(folder.glob("*-output.json")):
        m = _L3_JSON_RE.match(json_path.name)
        if not m:
            continue

        index_str, qnum_str = m.group(1), m.group(2)
        image_path = folder / "all_images" / f"{index_str}.png"

        if not image_path.exists():
            print(f"  ⚠  Missing image: {image_path} — skipping.")
            continue

        with open(json_path) as f:
            level3_qa = json.load(f)

        caption = None
        if pixmocap_data is not None:
            numeric_index = int(index_str)
            if 0 <= numeric_index < len(pixmocap_data):
                caption = pixmocap_data[numeric_index].get("caption")

        samples.append({
            "index_str": index_str,
            "qnum_str":  qnum_str,
            "json_path": json_path,
            "image_path": image_path,
            "level3_qa": level3_qa,
            "caption": caption,
        })

    return samples


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run(input_folders: list[Path], api_key: str, delay: float,
        skip_existing: bool) -> None:
    import google.generativeai as genai

    genai.configure(api_key=api_key)
    client = genai.GenerativeModel("gemini-2.5-pro")

    example_images = load_example_images()

    print("Loading PixMo-Cap parquets for captions…")
    try:
        from download_pixmocap_parquets import load_pixmocap_parquets
        pixmocap_data = load_pixmocap_parquets()
        print(f"  Loaded {len(pixmocap_data)} records.\n")
    except Exception as e:
        print(f"  ⚠  Could not load parquets ({e}); captions will be omitted.\n")
        pixmocap_data = None

    all_samples = []
    for folder in input_folders:
        folder = Path(folder)
        if not folder.exists():
            print(f"  ⚠  Folder not found: {folder} — skipping.")
            continue
        samples = discover_samples(folder, pixmocap_data)
        print(f"  {folder}: {len(samples)} samples")
        all_samples.extend(samples)

    print(f"\nTotal samples: {len(all_samples)}\n")

    success = 0
    for rank, sample in enumerate(all_samples, 1):
        out_path = sample["json_path"].parent / (
            f"{sample['index_str']}-{sample['qnum_str']}-output-L1L2.json"
        )

        if skip_existing and out_path.exists():
            print(f"[{rank:4d}/{len(all_samples)}] {sample['json_path'].name} — skipping (already done).")
            success += 1
            continue

        print(f"[{rank:4d}/{len(all_samples)}] {sample['json_path'].name} … ", end="", flush=True)

        result = None
        for attempt in range(1, 4):
            try:
                result = call_gemini(
                    sample["image_path"],
                    sample["level3_qa"],
                    client,
                    example_images,
                )
                break
            except Exception as e:
                print(f"\n    Attempt {attempt} failed: {e}", end="")
                if attempt < 3:
                    time.sleep(5 * attempt)

        if result is None:
            print(" — all retries failed, skipping.")
            continue

        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)

        n_l1 = len(result.get("level1", []))
        n_l2 = len(result.get("level2", []))
        cats  = [q.get("category", "?") for q in result.get("level1", [])]
        print(f"saved ({n_l1} L1 [{', '.join(cats)}], {n_l2} L2)")
        success += 1

        if delay > 0 and rank < len(all_samples):
            time.sleep(delay)

    print(f"\nDone. {success}/{len(all_samples)} samples saved.")


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

from openai_utils import GOOGLE_API_KEY as GEMINI_API_KEY
DELAY          = 0.0   # seconds between API calls (set > 0 if hitting rate limits)
SKIP_EXISTING  = True  # skip samples that already have output

# ---------------------------------------------------------------------------

if __name__ == "__main__":
    try:
        import google.generativeai  # noqa: F401
    except ImportError:
        sys.exit("Missing dependency: pip install google-generativeai pillow")

    if len(sys.argv) < 2:
        sys.exit("Usage: python generate_l1l2_questions_for_human_l3s.py folder1,folder2,...")

    # Accept both "folder1,folder2" (single arg) and "folder1 folder2" (multiple args)
    raw_args = sys.argv[1:]
    folders = []
    for arg in raw_args:
        folders.extend(p.strip() for p in arg.split(",") if p.strip())

    if not folders:
        sys.exit("No folders specified.")

    run(
        input_folders = [Path(f) for f in folders],
        api_key       = GEMINI_API_KEY,
        delay         = DELAY,
        skip_existing = SKIP_EXISTING,
    )
