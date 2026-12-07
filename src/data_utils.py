"""Helpers shared by tune_threshold.py and verify.py (no MediaPipe needed)."""
from __future__ import annotations

import csv
import zlib

import numpy as np

EAR_CSV = "results/ear_values.csv"


def split_of(path: str, test_percent: int = 30) -> str:
    """Deterministic train/test split from the file name.

    The same image always lands in the same split, on every run and every
    computer, without having to store a separate split file.
    """
    return "test" if zlib.crc32(path.encode("utf-8")) % 100 < test_percent else "train"


def load_ear_csv(path: str = EAR_CSV):
    """Return a dict of numpy arrays: ear, label (1=drowsy), split, face_found."""
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    if not rows:
        raise SystemExit(f"{path} is empty - run extract_ear.py first")
    face = np.array([r["face_found"] == "1" for r in rows])
    ear = np.array([float(r["ear"]) if r["ear"] else np.nan for r in rows])
    label = np.array([int(r["label"]) for r in rows])
    split = np.array([split_of(r["path"]) for r in rows])
    return {"ear": ear, "label": label, "split": split, "face": face, "n_total": len(rows)}


def roc_curve(ear: np.ndarray, label: np.ndarray, thresholds=None):
    """ROC for the rule 'drowsy if EAR < t'.

    Positive class = Drowsy (label 1).
      TPR (recall) = share of drowsy images with EAR < t
      FPR          = share of non-drowsy images with EAR < t
    """
    if thresholds is None:
        thresholds = np.round(np.arange(0.05, 0.451, 0.001), 3)
    pos, neg = ear[label == 1], ear[label == 0]
    tpr = np.array([(pos < t).mean() for t in thresholds])
    fpr = np.array([(neg < t).mean() for t in thresholds])
    order = np.argsort(fpr)
    auc = float(np.trapezoid(tpr[order], fpr[order])) if hasattr(np, "trapezoid") \
        else float(np.trapz(tpr[order], fpr[order]))
    return thresholds, tpr, fpr, auc


def metrics_at(ear: np.ndarray, label: np.ndarray, t: float) -> dict:
    """Confusion matrix and the usual scores for one threshold."""
    pred = (ear < t).astype(int)
    tp = int(((pred == 1) & (label == 1)).sum())
    tn = int(((pred == 0) & (label == 0)).sum())
    fp = int(((pred == 1) & (label == 0)).sum())
    fn = int(((pred == 0) & (label == 1)).sum())
    n = max(tp + tn + fp + fn, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    return {"threshold": t, "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "accuracy": (tp + tn) / n, "precision": precision, "recall": recall,
            "specificity": tn / max(tn + fp, 1), "f1": f1}
