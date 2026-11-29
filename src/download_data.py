from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from google.cloud import storage

BUCKET_NAME = "nutrition5k_dataset"
ROOT_PREFIX = "nutrition5k_dataset/"
OUT_DIR = Path("data/raw")

TARGET_PREFIXES = (
    "nutrition5k_dataset/metadata/",
    "nutrition5k_dataset/dish_ids/",
    "nutrition5k_dataset/imagery/realsense_overhead/",
)


def download_blob(blob):
    dest = OUT_DIR / blob.name.removeprefix(ROOT_PREFIX)
    if dest.exists() and dest.stat().st_size == blob.size:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    blob.download_to_filename(dest)


def main():
    client = storage.Client.create_anonymous_client()
    bucket = client.bucket(BUCKET_NAME)

    blobs = []
    for prefix in TARGET_PREFIXES:
        for b in bucket.list_blobs(prefix=prefix):
            if b.name.endswith("/"):
                continue
            if "realsense_overhead/" in prefix and not b.name.endswith("rgb.png"):
                continue
            blobs.append(b)

    print(f"Total file target: {len(blobs)}")
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, _ in enumerate(pool.map(download_blob, blobs), 1):
            if i % 200 == 0 or i == len(blobs):
                print(f"Progress: {i}/{len(blobs)}")


if __name__ == "__main__":
    main()
