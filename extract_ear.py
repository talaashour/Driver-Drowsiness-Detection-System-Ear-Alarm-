"""Step 1 - compute the EAR of every image in the Kaggle DDD dataset.

Run:
    python extract_ear.py --data "C:/path/to/Driver Drowsiness Dataset (DDD)"
    python extract_ear.py --data "..." --limit 500     # quick test: 500 images per class

The dataset has two folders, "Drowsy" and "Non Drowsy". The folder name gives
the label. Output: results/ear_values.csv with one row per image.

This step is slow (tens of thousands of images). Use --limit first to make sure
everything works, then run it on the full dataset.
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import time

import cv2
import numpy as np

from src.ear import ear_from_landmarks
from src.landmarks import FaceLandmarkDetector

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp"}


def label_from_folder(folder: str):
    name = folder.lower().replace("_", " ").replace("-", " ")
    if "non" in name or "not" in name or "awake" in name:
        return 0, "Non Drowsy"
    if "drowsy" in name:
        return 1, "Drowsy"
    return None, None


def find_images(root: str):
    """Yield (path, label, label_name) for every image under a Drowsy/Non Drowsy folder."""
    for dirpath, _, files in os.walk(root):
        label, name = label_from_folder(os.path.basename(dirpath))
        if label is None:
            continue
        for f in files:
            if os.path.splitext(f)[1].lower() in IMAGE_EXT:
                yield os.path.join(dirpath, f), label, name


def read_image(path: str):
    # np.fromfile + imdecode also works with non-English characters in Windows paths
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="folder containing Drowsy / Non Drowsy")
    p.add_argument("--limit", type=int, default=0, help="max images per class (0 = all)")
    p.add_argument("--out", default="results/ear_values.csv")
    args = p.parse_args()

    items = list(find_images(args.data))
    if not items:
        raise SystemExit("No images found. --data must point to the folder that contains "
                         "the 'Drowsy' and 'Non Drowsy' folders.")
    if args.limit:
        random.seed(42)
        limited = []
        for lab in (0, 1):
            cls = [it for it in items if it[1] == lab]
            limited += random.sample(cls, min(args.limit, len(cls)))
        items = limited
    counts = {n: sum(1 for it in items if it[2] == n) for n in ("Drowsy", "Non Drowsy")}
    print(f"Found {len(items)} images: {counts}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    start, found = time.time(), 0
    with FaceLandmarkDetector(mode="image") as det, \
            open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "label_name", "face_found", "ear", "left_ear", "right_ear"])
        for i, (path, label, name) in enumerate(items, 1):
            img = read_image(path)
            row = [os.path.relpath(path, args.data), label, name, 0, "", "", ""]
            if img is not None:
                # DDD images are tightly cropped faces. Adding a border around the
                # face helps the face detector find it. EAR is a ratio, so the
                # extra border does not change its value.
                pad = int(0.3 * max(img.shape[:2]))
                img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT,
                                         value=(0, 0, 0))
                lm = det.detect(img)
                if lm is not None:
                    h, wd = img.shape[:2]
                    ear, le, re, _, _ = ear_from_landmarks(lm, wd, h)
                    row[3:] = [1, f"{ear:.5f}", f"{le:.5f}", f"{re:.5f}"]
                    found += 1
            w.writerow(row)
            if i % 500 == 0 or i == len(items):
                rate = i / (time.time() - start)
                print(f"  {i}/{len(items)} images  |  face found in {found / i:.1%}  |  "
                      f"{rate:.0f} img/s  |  ~{(len(items) - i) / rate / 60:.1f} min left")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
