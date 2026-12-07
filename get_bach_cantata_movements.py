#!/usr/bin/env python3
"""
get_bach_cantata_movements.py

Find all Bach cantata movements in 6/8 time.

Data source: Wikipedia
  1. Fetches "List of Bach cantatas" to collect all cantata page URLs.
  2. For each cantata page, finds the movements wikitable and parses the "Time"
     column, which Wikipedia renders as <b>N</b><br><b>D</b> stacked fractions.
  3. Filters for movements whose time signature is 6/8.

Optional: --corpus flag also scans the music21 Bach corpus.

Usage:
    pip install requests beautifulsoup4        # required
    pip install music21                        # optional, for --corpus
    python get_bach_cantata_movements.py
    python get_bach_cantata_movements.py --output results.json
    python get_bach_cantata_movements.py --corpus
    python get_bach_cantata_movements.py --limit 10   # quick test
"""

import re
import sys
import json
import time
import argparse
from typing import Optional

import requests
from bs4 import BeautifulSoup, Tag

# ── Config ───────────────────────────────────────────────────────────────────

WIKI_BASE = "https://en.wikipedia.org"
CANTATA_LIST_URL = f"{WIKI_BASE}/wiki/List_of_Bach_cantatas"
REQUEST_DELAY = 0.5  # seconds between Wikipedia requests

HEADERS = {
    "User-Agent": (
        "BachCantataTimeSignatureResearch/1.0 "
        "(educational musicology; python/requests)"
    )
}

# ── HTTP helper ───────────────────────────────────────────────────────────────

def fetch(url: str) -> Optional[BeautifulSoup]:
    time.sleep(REQUEST_DELAY)
    try:
        r = requests.get(url, headers=HEADERS, timeout=15)
        r.raise_for_status()
        return BeautifulSoup(r.text, "html.parser")
    except requests.RequestException as exc:
        print(f"  WARN: {url} → {exc}", file=sys.stderr)
        return None


# ── Time-signature parsing ────────────────────────────────────────────────────

def parse_time_sig(cell: Tag) -> str:
    """
    Extract time signature from a <td> cell.

    Wikipedia renders numeric time signatures as:
        <b>6</b><br><b>8</b>
    Common/cut time are SVG images:
        <img alt="common time" ...>  or  <img alt="cut time" ...>
    """
    # Image-based symbols (common time = 4/4, cut time = 2/2)
    img = cell.find("img")
    if img:
        alt = img.get("alt", "").lower()
        if "common" in alt:
            return "4/4 (common time)"
        if "cut" in alt:
            return "2/2 (cut time)"
        return alt

    # Stacked bold fractions: <b>N</b><br><b>D</b>
    bold = cell.find_all("b")
    if len(bold) == 2:
        top = bold[0].get_text(strip=True)
        bot = bold[1].get_text(strip=True)
        if top.isdigit() and bot.isdigit():
            return f"{top}/{bot}"

    # Plain text fallback (e.g. a page that writes "6/8" directly)
    text = cell.get_text(" ", strip=True)
    text = text.replace("⁄", "/").replace("∕", "/")  # Unicode fraction slashes
    text = re.sub(r"\s+", " ", text)
    return text


def is_6_8(sig: str) -> bool:
    return bool(re.search(r"\b6\s*/\s*8\b", sig))


# ── Movements-table parser ────────────────────────────────────────────────────

_TIME_COL   = re.compile(r"\btime\b|\bmetre\b|\bmeter\b|\btakt\b", re.I)
_NO_COL     = re.compile(r"^(no\.?|nr\.?|#)$", re.I)
_TYPE_COL   = re.compile(r"\baria\b|\bchorus\b|\btype\b|\bform\b|\bmovement\b|\bsatz\b", re.I)
_KEY_COL    = re.compile(r"\bkey\b|\btonart\b|\btonality\b", re.I)


def _col_index(headers: list[str], pattern: re.Pattern) -> Optional[int]:
    for i, h in enumerate(headers):
        if pattern.search(h):
            return i
    return None


def parse_movements(soup: BeautifulSoup) -> list[dict]:
    """Return a list of movement dicts for every 6/8 movement on the page."""
    results = []

    for table in soup.select("table.wikitable"):
        rows = table.find_all("tr")
        if not rows:
            continue

        # Use first row as header; some tables have colspan headers — skip blank cells
        header_row = rows[0].find_all(["th", "td"])
        headers = [c.get_text(" ", strip=True).lower() for c in header_row]

        time_col = _col_index(headers, _TIME_COL)
        if time_col is None:
            continue  # Not a movements table

        no_col   = _col_index(headers, _NO_COL)
        type_col = _col_index(headers, _TYPE_COL)
        key_col  = _col_index(headers, _KEY_COL)

        for row in rows[1:]:
            cells = row.find_all(["td", "th"])
            if len(cells) <= time_col:
                continue

            sig = parse_time_sig(cells[time_col])
            if not is_6_8(sig):
                continue

            def get(idx: Optional[int]) -> str:
                if idx is None or idx >= len(cells):
                    return ""
                return cells[idx].get_text(" ", strip=True)

            results.append({
                "no":   get(no_col),
                "type": get(type_col),
                "key":  get(key_col),
                "time": sig,
            })

    return results


# ── Cantata list ──────────────────────────────────────────────────────────────

def get_cantata_links() -> list[dict]:
    """
    Parse the Wikipedia 'List of Bach cantatas' page and return
    [{bwv, title, url}, …] for every linked cantata page.
    """
    print("Fetching cantata list from Wikipedia …")
    soup = fetch(CANTATA_LIST_URL)
    if not soup:
        sys.exit("ERROR: Could not fetch the cantata list page.")

    seen: set[str] = set()
    cantatas: list[dict] = []

    for link in soup.select("table.wikitable a[href]"):
        href: str = link["href"]
        # Keep only article links containing 'BWV' (not Category:, File:, etc.)
        if not (href.startswith("/wiki/") and "BWV" in href and ":" not in href):
            continue
        url = WIKI_BASE + href
        if url in seen:
            continue
        seen.add(url)

        m = re.search(r"BWV_(\d+[a-z]?)", href, re.I)
        bwv = m.group(1) if m else "?"
        cantatas.append({"bwv": bwv, "title": link.get_text(strip=True), "url": url})

    print(f"Found {len(cantatas)} cantata links.")
    return cantatas


# ── Wikipedia main search ─────────────────────────────────────────────────────

def find_6_8_wikipedia(cantatas: list[dict]) -> list[dict]:
    results: list[dict] = []

    for i, c in enumerate(cantatas, 1):
        label = f"BWV {c['bwv']:<6}"
        title_preview = c["title"][:50]
        print(f"  [{i:3}/{len(cantatas)}] {label} {title_preview}", end=" … ", flush=True)

        soup = fetch(c["url"])
        if soup is None:
            print("skipped")
            continue

        movs = parse_movements(soup)
        if movs:
            print(f"{len(movs)} movement(s) in 6/8")
            for m in movs:
                results.append({
                    "bwv":            c["bwv"],
                    "cantata_title":  c["title"],
                    "movement_no":    m["no"],
                    "movement_type":  m["type"],
                    "key":            m["key"],
                    "time_signature": m["time"],
                    "url":            c["url"],
                    "source":         "wikipedia",
                })
        else:
            print("none")

    return results


# ── music21 corpus cross-check (optional) ────────────────────────────────────

def find_6_8_corpus() -> list[dict]:
    try:
        from music21 import corpus  # type: ignore
    except ImportError:
        print("music21 not installed; skipping --corpus check.", file=sys.stderr)
        return []

    print("\nScanning music21 Bach corpus …")
    results: list[dict] = []

    for path in corpus.getComposer("bach"):
        path_str = str(path)
        bwv_m = re.search(r"bwv(\d+)", path_str, re.I)
        try:
            score = corpus.parse(path)
            for ts in score.flat.getElementsByClass("TimeSignature"):
                if ts.ratioString == "6/8":
                    results.append({
                        "bwv":            bwv_m.group(1) if bwv_m else "?",
                        "cantata_title":  score.metadata.title if score.metadata else "",
                        "movement_no":    "",
                        "movement_type":  "",
                        "key":            "",
                        "time_signature": "6/8",
                        "path":           path_str,
                        "source":         "music21_corpus",
                    })
                    break
        except Exception:
            pass

    print(f"Corpus: {len(results)} Bach works with 6/8 time.")
    return results


# ── Output helpers ────────────────────────────────────────────────────────────

def _sort_key(r: dict):
    bwv = re.sub(r"[^0-9]", "", str(r.get("bwv", "9999")))
    return (int(bwv) if bwv else 9999, r.get("movement_no", ""))


def print_table(results: list[dict]) -> None:
    print(f"\n{'BWV':<8} {'Mov':<5} {'Type':<24} {'Key':<14} Time")
    print("─" * 62)
    for r in sorted(results, key=_sort_key):
        bwv  = str(r.get("bwv", "?"))
        no   = str(r.get("movement_no", ""))
        typ  = str(r.get("movement_type", ""))[:24]
        key  = str(r.get("key", ""))[:14]
        sig  = str(r.get("time_signature", "6/8"))
        print(f"{bwv:<8} {no:<5} {typ:<24} {key:<14} {sig}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(
        description="Find all Bach cantata movements in 6/8 time (Wikipedia scraper)."
    )
    ap.add_argument(
        "-o", "--output",
        default="bach_6_8_movements.json",
        help="JSON output file (default: bach_6_8_movements.json)",
    )
    ap.add_argument(
        "--corpus",
        action="store_true",
        help="Also scan the music21 Bach corpus",
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        metavar="N",
        help="Process only the first N cantatas (for quick testing)",
    )
    args = ap.parse_args()

    cantatas = get_cantata_links()
    if args.limit:
        cantatas = cantatas[: args.limit]

    print(f"\nFetching {len(cantatas)} cantata pages …\n")
    results = find_6_8_wikipedia(cantatas)

    if args.corpus:
        results += find_6_8_corpus()

    # Save JSON
    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)

    # Summary
    print(f"\n{'═' * 62}")
    print(f"Total Bach cantata movements in 6/8 time: {len(results)}")
    print(f"Results saved to: {args.output}")
    print(f"{'═' * 62}")

    if results:
        print_table(results)

    return 0


if __name__ == "__main__":
    sys.exit(main())
