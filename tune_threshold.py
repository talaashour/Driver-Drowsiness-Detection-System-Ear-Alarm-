"""Step 2 - choose the EAR threshold from the dataset (training split only).

Run:
    python tune_threshold.py

Reads results/ear_values.csv and writes:
    results/threshold.json     the chosen threshold (main.py loads it automatically)
    results/ear_histogram.png  EAR distribution of Drowsy vs Non Drowsy images
    results/roc_curve.png      ROC curve with the chosen point

How the threshold is chosen:
    For every candidate t from 0.05 to 0.45 we apply the rule "drowsy if EAR < t"
    and measure TPR (drowsy images caught) and FPR (alert images wrongly flagged).
    We pick the t with the largest TPR - FPR (Youden's J statistic): the point
    on the ROC curve furthest above the diagonal.
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")            # save figures to files, no window needed
import matplotlib.pyplot as plt
import numpy as np

from src.data_utils import load_ear_csv, metrics_at, roc_curve


def main():
    d = load_ear_csv()
    train = (d["split"] == "train") & d["face"]
    ear, label = d["ear"][train], d["label"][train]
    print(f"Training images with a detected face: {train.sum()} "
          f"(drowsy {int((label == 1).sum())}, non-drowsy {int((label == 0).sum())})")

    thresholds, tpr, fpr, auc = roc_curve(ear, label)
    j = tpr - fpr
    best = int(np.argmax(j))
    t_best = float(thresholds[best])

    # Alternative for "never miss": smallest threshold that still catches 95% of drowsy frames
    high_recall_idx = np.where(tpr >= 0.95)[0]
    t_high_recall = float(thresholds[high_recall_idx[0]]) if len(high_recall_idx) else None

    m = metrics_at(ear, label, t_best)
    result = {
        "threshold": round(t_best, 3),
        "method": "Youden J (max TPR - FPR) on the training split",
        "train_auc": round(auc, 4),
        "train_metrics": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()},
        "threshold_for_95pct_recall": t_high_recall,
        "median_ear_drowsy": round(float(np.median(ear[label == 1])), 4),
        "median_ear_non_drowsy": round(float(np.median(ear[label == 0])), 4),
    }
    with open("results/threshold.json", "w") as f:
        json.dump(result, f, indent=2)

    # --- Figure 1: histograms ---
    plt.figure(figsize=(7, 4))
    bins = np.linspace(0, 0.5, 60)
    plt.hist(ear[label == 0], bins, alpha=0.6, density=True, label="Non Drowsy")
    plt.hist(ear[label == 1], bins, alpha=0.6, density=True, label="Drowsy")
    plt.axvline(t_best, color="k", ls="--", label=f"threshold = {t_best:.3f}")
    plt.xlabel("Eye Aspect Ratio (EAR)")
    plt.ylabel("Density")
    plt.title("EAR distribution in the DDD training split")
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/ear_histogram.png", dpi=150)
    plt.close()

    # --- Figure 2: ROC curve ---
    plt.figure(figsize=(5, 5))
    plt.plot(fpr, tpr, label=f"EAR rule (AUC = {auc:.3f})")
    plt.plot([0, 1], [0, 1], color="gray", ls=":")
    plt.scatter([fpr[best]], [tpr[best]], color="red", zorder=3,
                label=f"chosen t = {t_best:.3f}")
    plt.xlabel("False positive rate (alert faces flagged)")
    plt.ylabel("True positive rate (drowsy faces caught)")
    plt.title("ROC - 'drowsy if EAR < t'")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("results/roc_curve.png", dpi=150)
    plt.close()

    print(json.dumps(result, indent=2))
    print("Saved results/threshold.json, ear_histogram.png, roc_curve.png")


if __name__ == "__main__":
    main()
