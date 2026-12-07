import os
import argparse
import random
import urllib.request
import multiprocessing

from download_pixmocap_parquets import load_pixmocap_parquets

IMAGE_DIR = "pixmocap/images"


def get_image_path(index):
    return os.path.join(IMAGE_DIR, '%09d.png' % index)


def get_index(image_path):
    return int(os.path.splitext(os.path.basename(image_path))[0])


def download_batch(pairs):
    for index, url in pairs:
        dest = get_image_path(index)
        try:
            urllib.request.urlretrieve(url, dest)
        except Exception as e:
            print(f"Failed to download index {index} ({url}): {e}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("N", type=int, help="Number of images to download")
    parser.add_argument("w", type=int, help="Number of worker processes")
    args = parser.parse_args()

    os.makedirs(IMAGE_DIR, exist_ok=True)

    print("Loading parquets...")
    rows = load_pixmocap_parquets()

    # Collect (index, url) pairs where the image doesn't already exist
    to_download = [(index, row['image_url']) for index, row in enumerate(rows) if not os.path.exists(get_image_path(index))]
    to_download = random.sample(to_download, args.N)

    print(f"Downloading {len(to_download)} images with {args.w} workers...")

    # Split into w batches as evenly as possible
    batches = [to_download[i::args.w] for i in range(args.w)]
    batches = [b for b in batches if b]  # drop empty batches

    with multiprocessing.Pool(processes=args.w) as pool:
        pool.map(download_batch, batches)

    print("Done.")


if __name__ == "__main__":
    main()
