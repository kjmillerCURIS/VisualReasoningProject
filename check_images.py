import os
import glob
import shutil
import argparse
from PIL import Image as PILImage


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('image_dir', type=str)
    parser.add_argument('dest_dir', type=str)
    args = parser.parse_args()

    paths = sorted(glob.glob(os.path.join(args.image_dir, '*.png')))
    print(f'Found {len(paths)} images.')

    failed = []
    for path in paths:
        try:
            PILImage.open(path).verify()
        except Exception:
            failed.append(path)

    if failed:
        os.makedirs(args.dest_dir, exist_ok=True)
        print(f'\n{len(failed)} failed to load:')
        for path in failed:
            print(path)
            shutil.move(path, os.path.join(args.dest_dir, os.path.basename(path)))
    else:
        print('All images loaded successfully.')


if __name__ == '__main__':
    main()
