"""Download the sample face-mask dataset into dataset/with_mask and dataset/without_mask."""

import os
import shutil
import tempfile
import urllib.request
import zipfile

SAMPLE_URL = "https://github.com/prajnasb/observations/archive/refs/heads/master.zip"
DATASET_DIR = "dataset"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _count_images(folder):
    if not os.path.isdir(folder):
        return 0
    return sum(
        1
        for name in os.listdir(folder)
        if os.path.splitext(name)[1].lower() in IMAGE_EXTS
    )


def prepare(dataset_dir=DATASET_DIR):
    with_mask_dir = os.path.join(dataset_dir, "with_mask")
    without_mask_dir = os.path.join(dataset_dir, "without_mask")

    existing_with = _count_images(with_mask_dir)
    existing_without = _count_images(without_mask_dir)
    if existing_with > 0 and existing_without > 0:
        print(
            f"Dataset already present: {existing_with} masked, "
            f"{existing_without} unmasked."
        )
        return

    with tempfile.TemporaryDirectory() as tmp_dir:
        zip_path = os.path.join(tmp_dir, "observations-master.zip")
        print("Downloading sample dataset from prajnasb/observations...")
        with urllib.request.urlopen(SAMPLE_URL, timeout=60) as resp, open(
            zip_path, "wb"
        ) as out:
            shutil.copyfileobj(resp, out)

        print("Extracting archive...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmp_dir)

        # Upstream repo spells this folder "experiements"
        data_root = os.path.join(tmp_dir, "observations-master", "experiements", "data")
        src_with = os.path.join(data_root, "with_mask")
        src_without = os.path.join(data_root, "without_mask")
        if not os.path.isdir(src_with) or not os.path.isdir(src_without):
            raise RuntimeError(f"Unexpected archive layout under {data_root}")

        os.makedirs(with_mask_dir, exist_ok=True)
        os.makedirs(without_mask_dir, exist_ok=True)
        shutil.copytree(src_with, with_mask_dir, dirs_exist_ok=True)
        shutil.copytree(src_without, without_mask_dir, dirs_exist_ok=True)

    print(
        f"Ready: {_count_images(with_mask_dir)} masked, "
        f"{_count_images(without_mask_dir)} unmasked."
    )


if __name__ == "__main__":
    prepare()
