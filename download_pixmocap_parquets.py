import os
import urllib.request
import pandas as pd


OUTPUT_DIR = "pixmocap/parquets"

PARQUET_URLS = [
    "https://huggingface.co/datasets/allenai/pixmo-cap/resolve/main/data/train-00000-of-00004.parquet",
    "https://huggingface.co/datasets/allenai/pixmo-cap/resolve/main/data/train-00001-of-00004.parquet",
    "https://huggingface.co/datasets/allenai/pixmo-cap/resolve/main/data/train-00002-of-00004.parquet",
    "https://huggingface.co/datasets/allenai/pixmo-cap/resolve/main/data/train-00003-of-00004.parquet",
]


def load_pixmocap_parquets():
    dfs = []
    for url in PARQUET_URLS:
        filename = url.split("/")[-1]
        path = os.path.join(OUTPUT_DIR, filename)
        dfs.append(pd.read_parquet(path))

    df = pd.concat(dfs, ignore_index=True)
    return df.to_dict(orient="records")


def download_pixmocap_parquets():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    for url in PARQUET_URLS:
        filename = url.split("/")[-1]
        dest = os.path.join(OUTPUT_DIR, filename)
    
        if os.path.exists(dest):
            print(f"Skipping {filename} (already exists)")
            continue
    
        print(f"Downloading {filename}...")
    
        def progress(block_num, block_size, total_size):
            downloaded = block_num * block_size
            if total_size > 0:
                pct = min(downloaded / total_size * 100, 100)
                print(f"\r  {pct:.1f}% ({downloaded / 1e6:.1f} MB / {total_size / 1e6:.1f} MB)", end="", flush=True)
    
        urllib.request.urlretrieve(url, dest, reporthook=progress)
        print()  # newline after progress
    
    print("Done.")


if __name__ == '__main__':
    download_pixmocap_parquets()
