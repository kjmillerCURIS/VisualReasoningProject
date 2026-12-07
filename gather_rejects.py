import argparse
import json
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Copy rejected images to a directory.")
    parser.add_argument("progress_json", help="JSON file with all image paths")
    parser.add_argument("kept_json", help="JSON file with accepted image paths")
    parser.add_argument("reject_dir", help="Directory to copy rejected images to")
    args = parser.parse_args()

    with open(args.progress_json) as f:
        progress = set(json.load(f))

    with open(args.kept_json) as f:
        kept = set(json.load(f))

    rejects = progress - kept

    reject_dir = Path(args.reject_dir)
    reject_dir.mkdir(parents=True, exist_ok=True)

    for path in rejects:
        src = Path(path)
        shutil.copy2(src, reject_dir / src.name)

    print(f"Copied {len(rejects)} rejected images to {reject_dir}")


if __name__ == "__main__":
    main()
