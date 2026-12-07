"""Visual success / failure examples + metrics-vs-threshold chart (for Section 5).

Run (needs results/ear_values.csv from extract_ear.py):
    python examples.py --data "C:\\Users\\YOU\\Downloads\\archive\\Driver Drowsiness Dataset (DDD)"

Creates:
    results/examples_grid.png     4 rows x 4 images from the TEST split:
                                    row 1  correct: Drowsy  -> low EAR  (true positive)
                                    row 2  correct: Alert   -> high EAR (true negative)
                                    row 3  FAILURE: Drowsy  -> high EAR (missed, false negative)
                                    row 4  FAILURE: Alert   -> low EAR  (false alarm, false positive)
    results/threshold_sweep.png   accuracy / precision / recall / F1 for every threshold
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data_utils import EAR_CSV, load_ear_csv, metrics_at, split_of

RESULTS = "results"
PER_ROW = 4


def load_threshold() -> float:
    with open(os.path.join(RESULTS, "threshold.json")) as f:
        return float(json.load(f)["threshold"])


# ---------------------------------------------------------------------------
# 1) Metrics vs threshold (replaces "accuracy curves": EAR has no training)
# ---------------------------------------------------------------------------
def threshold_sweep(t_chosen: float):
    d = load_ear_csv()
    use = (d["split"] == "test") & d["face"]
    ear, label = d["ear"][use], d["label"][use]

    ts = np.round(np.arange(0.10, 0.401, 0.005), 3)
    rows = [metrics_at(ear, label, t) for t in ts]
    plt.figure(figsize=(7, 4))
    for key, name in [("accuracy", "Accuracy"), ("precision", "Precision"),
                      ("recall", "Recall (drowsy caught)"), ("f1", "F1 score")]:
        plt.plot(ts, [r[key] for r in rows], label=name)
    plt.axvline(t_chosen, color="k", ls="--", lw=1, label=f"chosen threshold {t_chosen:.3f}")
    plt.xlabel("EAR threshold")
    plt.ylabel("score")
    plt.ylim(0, 1.02)
    plt.title("DDD test split: metrics for every EAR threshold")
    plt.legend(fontsize=8, loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    out = os.path.join(RESULTS, "threshold_sweep.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# 2) Example images with eye landmarks drawn
# ---------------------------------------------------------------------------
def pick_examples(t: float, seed: int = 3):
    """Random test-split images for each of the 4 outcome types."""
    groups = {"tp": [], "tn": [], "fn": [], "fp": []}
    with open(EAR_CSV, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["face_found"] != "1" or split_of(r["path"]) != "test":
                continue
            ear, drowsy = float(r["ear"]), r["label"] == "1"
            closed = ear < t
            key = ("tp" if closed else "fn") if drowsy else ("fp" if closed else "tn")
            groups[key].append((r["path"], ear))
    rng = random.Random(seed)
    return {k: rng.sample(v, min(PER_ROW, len(v))) for k, v in groups.items()}


def draw_eyes(img_bgr, detector):
    """Detect landmarks (same padding as extract_ear.py) and draw both eyes."""
    from src.ear import ear_from_landmarks
    h, w = img_bgr.shape[:2]
    pad = int(0.3 * max(h, w))
    big = cv2.copyMakeBorder(img_bgr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    lm = detector.detect(big)
    if lm is not None:
        H, W = big.shape[:2]
        _, _, _, left, right = ear_from_landmarks(lm, W, H)
        for pts in (left, right):
            cv2.polylines(big, [pts.astype(np.int32)], True, (0, 255, 0), 1, cv2.LINE_AA)
    return cv2.cvtColor(big[pad:pad + h, pad:pad + w], cv2.COLOR_BGR2RGB)


def examples_grid(data_root: str, t: float):
    from src.landmarks import FaceLandmarkDetector
    groups = pick_examples(t)
    rows = [("tp", "Correct:\nDrowsy, eyes closed"),
            ("tn", "Correct:\nAlert, eyes open"),
            ("fn", "FAILURE: missed\nDrowsy, EAR high"),
            ("fp", "FAILURE: false alarm\nAlert, EAR low")]
    fig, axes = plt.subplots(4, PER_ROW, figsize=(2.6 * PER_ROW, 11))
    with FaceLandmarkDetector(mode="image") as det:
        for i, (key, title) in enumerate(rows):
            for j in range(PER_ROW):
                ax = axes[i, j]
                ax.axis("off")
                if j >= len(groups[key]):
                    continue
                rel, ear = groups[key][j]
                img = cv2.imdecode(np.fromfile(os.path.join(data_root, rel), np.uint8),
                                   cv2.IMREAD_COLOR)
                if img is None:
                    continue
                ax.imshow(draw_eyes(img, det))
                color = "green" if key in ("tp", "tn") else "red"
                ax.set_title(f"EAR = {ear:.3f}", fontsize=10, color=color)
            axes[i, 0].text(-0.08, 0.5, title, transform=axes[i, 0].transAxes, rotation=90,
                            ha="right", va="center", fontsize=9, fontweight="bold",
                            color="green" if key in ("tp", "tn") else "red")
    fig.suptitle(f"DDD test images, rule: drowsy if EAR < {t:.3f}", fontsize=13)
    fig.tight_layout(rect=(0.04, 0, 1, 0.97))
    out = os.path.join(RESULTS, "examples_grid.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")
    for key, _ in rows:   # print file names so you can find them later
        print(f"  {key}: " + ", ".join(p for p, _ in groups[key]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True,
                   help="dataset folder containing 'Drowsy' and 'Non Drowsy'")
    args = p.parse_args()
    t = load_threshold()
    threshold_sweep(t)
    examples_grid(args.data, t)


if __name__ == "__main__":
    main()