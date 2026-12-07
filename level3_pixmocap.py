#!/usr/bin/env python3
"""
Benchmark all VLMs on image+question pairs.
Saves one CSV per model in OUTPUT_DIR.
"""

import base64
import csv
import json
import os
import re
import sys
import time
from PIL import Image
import io

import boto3
from openai_utils import set_nova_envs
set_nova_envs()

# ── Configuration ──────────────────────────────────────────────────────────────
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
HUMAN_GENERATED_DIR = os.path.join(_SCRIPT_DIR, "outputs_kevin_v1_5_07_1001", "human_generated")
OUTPUT_DIR = os.path.join(_SCRIPT_DIR, "results_pixmocap_human_generated")
DELAY      = 0.0
# ──────────────────────────────────────────────────────────────────────────────

# ── Model registry ─────────────────────────────────────────────────────────────
MODELS = [
    # --- OpenAI-style invoke_model (image_url base64) ---
    ("moonshotai.kimi-k2.5",                         "openai_style", "us-east-2"),
    ("qwen.qwen3-vl-235b-a22b",                      "openai_style", "us-east-2"),
    ("nvidia.nemotron-nano-12b-v2",                  "openai_style", "us-east-2"),
    ("google.gemma-3-4b-it",                         "openai_style", "us-east-2"),
    ("google.gemma-3-12b-it",                        "openai_style", "us-east-2"),
    ("google.gemma-3-27b-it",                        "openai_style", "us-east-2"),
    ("writer.palmyra-vision-7b",                     "openai_style", "us-east-2"),
    ("us.mistral.pixtral-large-2502-v1:0",          "openai_style", "us-east-2"),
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
]
# ──────────────────────────────────────────────────────────────────────────────


# ── Data loading ───────────────────────────────────────────────────────────────


def load_human_generated_examples(data_dir: str) -> list[dict]:
    """
    Scan data_dir for *-0-output.json files. For each, derive the image path
    from outputs_kevin_v1_5_07_1001/human_generated/all_images/<stem>.png
    where <stem> is the part before the first '-' in the filename.

    Returns a list of dicts:
        {
            "id":         "human_generated__000021762",
            "image_path": ".../all_images/000021762.png",
            "json_path":  ".../000021762-0-output.json",
        }
    Missing images are skipped with a warning.
    """
    examples: list[dict] = []
    json_files = sorted(f for f in os.listdir(data_dir) if f.endswith("-0-output.json"))
    print(f"  human_generated: {len(json_files)} question files in {data_dir}")

    for fname in json_files:
        base       = fname.split("-")[0]          # e.g. "000021762"
        uid        = f"human_generated__{base}"
        json_path  = os.path.join(data_dir, fname)
        image_path = os.path.join(data_dir, "all_images", f"{base}.png")

        if not os.path.isfile(image_path):
            print(f"    ⚠  Missing image: {image_path}", file=sys.stderr)
            continue

        examples.append({
            "id":         uid,
            "image_path": image_path,
            "json_path":  json_path,
        })

    return examples


# ── Prompt ─────────────────────────────────────────────────────────────────────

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


# ── Response parsing ───────────────────────────────────────────────────────────

def parse_response(raw: str) -> tuple[str, str]:
    """
    Try to extract {"answer": "A"/"B", "reasoning": "..."} from the model's raw text.
    Returns (answer_letter, reasoning). answer_letter is "ERROR" on failure.
    """
    # Strip markdown fences if present
    cleaned = re.sub(r"```(?:json)?", "", raw).strip().strip("`").strip()

    # Try full JSON parse first
    try:
        obj = json.loads(cleaned)
        answer    = str(obj.get("answer", "")).strip().upper()
        reasoning = str(obj.get("reasoning", "")).strip()
        if answer in ("A", "B"):
            return answer, reasoning
    except json.JSONDecodeError:
        pass

    # Fallback: regex extraction
    answer_match    = re.search(r'"answer"\s*:\s*"([AB])"', cleaned, re.IGNORECASE)
    reasoning_match = re.search(r'"reasoning"\s*:\s*"(.*?)"(?:\s*[,}])', cleaned, re.DOTALL)

    answer    = answer_match.group(1).upper()    if answer_match    else "ERROR"
    reasoning = reasoning_match.group(1).strip() if reasoning_match else ""

    return answer, reasoning


# ── Per-backend query functions ────────────────────────────────────────────────

def encode_image(image_path: str, quality: int = 85) -> str:
    img = Image.open(image_path).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.standard_b64encode(buf.getvalue()).decode("utf-8")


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


def query_model(backend, client, model_id, image_path, image_b64,
                question, options) -> tuple[str, str]:
    """Returns (answer_letter, reasoning). answer_letter may be 'ERROR'."""
    for attempt in range(4):
        try:
            if backend == "openai_style":
                raw = query_openai_style(client, model_id, image_b64, question, options)
            elif backend == "converse":
                raw = query_converse(client, model_id, image_path, question, options)
            elif backend == "nova":
                raw = query_nova(client, model_id, image_b64, question, options)
            elif backend == "claude":
                raw = query_claude(client, model_id, image_b64, question, options)
            else:
                return "ERROR", ""
            return parse_response(raw)
        except Exception as exc:
            if "ThrottlingException" in str(exc):
                wait = 2 ** attempt
                print(f"    ⚠  Throttled, retrying in {wait}s (attempt {attempt+1}/4)...", file=sys.stderr)
                time.sleep(wait)
            else:
                print(f"    ⚠  Error: {exc}", file=sys.stderr)
                return "ERROR", ""
    print("    ⚠  Max retries exceeded", file=sys.stderr)
    return "ERROR", ""


def stats_from_csv(csv_path: str) -> dict:
    """Read an existing per-model CSV and return summary counts."""
    correct_count = 0
    error_count   = 0
    total         = 0
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            total += 1
            if row["model_answer"] == "ERROR":
                error_count += 1
            elif row["correct"].strip().lower() in ("true", "1"):
                correct_count += 1
    evaluated = total - error_count
    accuracy  = correct_count / evaluated if evaluated else 0.0
    return {
        "num_correct":   correct_count,
        "num_incorrect": evaluated - correct_count,
        "num_errors":    error_count,
        "total":         total,
        "accuracy":      f"{accuracy:.4f}",
    }


# ── Main ───────────────────────────────────────────────────────────────────────

print("\n── Loading examples from human_generated ───────────────────────────")
examples = load_human_generated_examples(HUMAN_GENERATED_DIR)
print(f"\n  Total examples loaded: {len(examples)}\n")

os.makedirs(OUTPUT_DIR, exist_ok=True)

fieldnames = [
    "id", "question", "option_a", "option_b",
    "correct_answer", "model_answer", "model_reasoning", "correct",
]

summary_rows = []

for model_id, backend, region in MODELS:
    short_name = model_id.split("/")[-1]
    output_csv = os.path.join(OUTPUT_DIR, f"results_{short_name}.csv")

    if os.path.exists(output_csv):
        print(f"\n── SKIP {short_name} — CSV already exists (reading for summary) ──")
        stats = stats_from_csv(output_csv)
        summary_rows.append({"model": short_name, **stats})
        continue

    print(f"\n── Evaluating {short_name} ({backend}, {region}) ────────────────────────")

    client = boto3.client("bedrock-runtime", region_name=region)

    rows          = []
    correct_count = 0
    error_count   = 0
    evaluated     = 0
    total         = len(examples)

    for i, ex in enumerate(examples, 1):
        uid        = ex["id"]
        image_path = ex["image_path"]
        json_path  = ex["json_path"]

        with open(json_path) as f:
            qdata = json.load(f)

        question = qdata["question"]
        options  = qdata["options"]
        correct  = qdata["correct_answer"]

        image_b64 = encode_image(image_path)
        consecutive_errors = 0
        while True:
            model_answer, model_reasoning = query_model(
                backend, client, model_id, image_path, image_b64, question, options
            )
            if model_answer != "ERROR":
                break
            consecutive_errors += 1
            if consecutive_errors >= 5:
                print(f"    ⚠  5 consecutive ERRORs, giving up on {uid}", file=sys.stderr)
                break
            print(f"    ↺  ERROR result, retrying ({consecutive_errors}/5)...", file=sys.stderr)

        is_correct = model_answer == correct
        if model_answer == "ERROR":
            error_count += 1
        else:
            evaluated += 1
            if is_correct:
                correct_count += 1

        status = "✓" if is_correct else ("⚠" if model_answer == "ERROR" else "✗")
        print(f"  [{i:>4}/{total}] {status} {uid}  correct={correct}  model={model_answer}")

        rows.append({
            "id":               uid,
            "question":         question,
            "option_a":         options.get("A", ""),
            "option_b":         options.get("B", ""),
            "correct_answer":   correct,
            "model_answer":     model_answer,
            "model_reasoning":  model_reasoning,
            "correct":          is_correct,
        })

        if DELAY > 0 and i < total:
            time.sleep(DELAY)

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    accuracy = correct_count / evaluated if evaluated else 0.0
    print(f"  ── {short_name} done: {correct_count}/{evaluated} correct "
          f"({accuracy:.1%}), {error_count} errors  →  {output_csv}")

    summary_rows.append({
        "model":         short_name,
        "num_correct":   correct_count,
        "num_incorrect": evaluated - correct_count,
        "num_errors":    error_count,
        "total":         len(examples),
        "accuracy":      f"{accuracy:.4f}",
    })

# ── Write summary ──────────────────────────────────────────────────────────────
summary_csv = os.path.join(OUTPUT_DIR, "summary.csv")
with open(summary_csv, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=[
        "model", "num_correct", "num_incorrect", "num_errors", "total", "accuracy",
    ])
    writer.writeheader()
    writer.writerows(summary_rows)

print(f"\n\n══ All models complete — summary saved to {summary_csv} ══")
