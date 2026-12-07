"""Step 4 - verification tests -> results/verification_report.md

Run (after extract_ear.py, tune_threshold.py and some live sessions):
    python verify.py

Three levels of testing:

  Level 1  DATASET TEST (frame level)
           Is EAR good at telling Drowsy from Non Drowsy faces?
           Uses the TEST split of DDD (never used to choose the threshold).

  Level 2  TIMING-LOGIC TEST (simulation)
           Does the temporal counter raise the alarm for every long eye closure
           and stay silent for normal blinks? We build thousands of fake
           "videos" (EAR sequences at 30 FPS) from real EAR values taken from
           the dataset, so the noise is realistic.

  Level 3  LIVE WEBCAM TEST (end to end)
           Reads the results/session_*.csv logs written by main.py. Every time
           the tester pressed 'm' and closed their eyes, an alarm must follow.
           This is the real "zero missed drowsy events" check.
"""
from __future__ import annotations

import csv
import glob
import json
import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data_utils import EAR_CSV, load_ear_csv, metrics_at, roc_curve
from src.detector import DetectorConfig, DrowsinessDetector, frames_for_seconds

RESULTS = "results"
SIM_FPS = 30
MATCH_WINDOW_S = 6.0    # an alarm must follow a marker within this many seconds


def load_threshold() -> float:
    path = os.path.join(RESULTS, "threshold.json")
    if os.path.exists(path):
        with open(path) as f:
            return float(json.load(f)["threshold"])
    return 0.21


# ---------------------------------------------------------------------------
# Level 1
# ---------------------------------------------------------------------------
def level1(d, t):
    test = d["split"] == "test"
    face_rate = d["face"][test].mean() if test.any() else float("nan")
    use = test & d["face"]
    ear, label = d["ear"][use], d["label"][use]
    m = metrics_at(ear, label, t)
    _, _, _, auc = roc_curve(ear, label)

    # Confusion-matrix figure
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=14,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["Pred: Alert", "Pred: Drowsy"])
    ax.set_yticks([0, 1], ["True: Non Drowsy", "True: Drowsy"])
    ax.set_title(f"DDD test split, EAR < {t:.3f}")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "confusion_matrix.png"), dpi=150)
    plt.close(fig)
    return {"n_test_images": int(test.sum()), "face_rate": float(face_rate),
            "n_used": int(use.sum()), "auc": auc, **m}


# ---------------------------------------------------------------------------
# Level 2
# ---------------------------------------------------------------------------
def build_pools(d):
    """EAR samples used to build simulated videos (test split only).

    open pool   = all Non Drowsy test images (including their natural noise)
    closed pool = the lower half of Drowsy test images by EAR. Not every
                  "Drowsy" image shows closed eyes (some show yawning or a
                  tilted head), so we keep the half with the most closed eyes.
                  This is chosen by rank, not by the threshold, so the test is
                  not biased toward the threshold we are testing.
    """
    use = (d["split"] == "test") & d["face"]
    open_pool = d["ear"][use & (d["label"] == 0)]
    drowsy = np.sort(d["ear"][use & (d["label"] == 1)])
    closed_pool = drowsy[: max(1, len(drowsy) // 2)]
    return open_pool, closed_pool


def make_sequence(rng, open_pool, closed_pool, segments, jitter=0.05):
    """segments = list of ("open"|"closed", n_frames). Returns EAR list.

    jitter: chance that a closed frame is replaced by an open-eye value
            (simulates a landmark glitch in the middle of a closure).
    """
    seq = []
    for kind, n in segments:
        for _ in range(n):
            if kind == "closed" and rng.random() >= jitter:
                seq.append(float(rng.choice(closed_pool)))
            else:
                seq.append(float(rng.choice(open_pool)))
    return seq


def run(seq, cfg):
    det = DrowsinessDetector(cfg)
    starts = []
    for i, e in enumerate(seq):
        if det.update(e).event == "drowsy_start":
            starts.append(i)
    return starts, det.blink_count


def open_with_blinks(rng, seconds):
    """Alert driving: open eyes with a normal blink every 2-6 s (0.1-0.4 s long)."""
    segs, total = [], int(seconds * SIM_FPS)
    used = 0
    while used < total:
        gap = int(rng.uniform(2, 6) * SIM_FPS)
        blink = int(rng.uniform(0.1, 0.4) * SIM_FPS)
        segs += [("open", gap), ("closed", blink)]
        used += gap + blink
    segs.append(("open", int(SIM_FPS)))   # always end with open eyes
    return segs


def level2(d, t, n_trials=300, seed=7):
    rng = np.random.default_rng(seed)
    open_pool, closed_pool = build_pools(d)
    cfg = DetectorConfig(ear_threshold=t, drowsy_frames=frames_for_seconds(1.0, SIM_FPS),
                         gap_tolerance=frames_for_seconds(0.1, SIM_FPS),
                         reopen_frames=frames_for_seconds(0.2, SIM_FPS))
    out = {"drowsy_frames": cfg.drowsy_frames, "open_pool": len(open_pool),
           "closed_pool": len(closed_pool)}

    # A) Drowsy episodes: 1.5-4 s closure between periods of normal driving
    missed, latencies, extra = 0, [], 0
    for _ in range(n_trials):
        before = open_with_blinks(rng, rng.uniform(3, 8))
        close_len = int(rng.uniform(1.5, 4.0) * SIM_FPS)
        segs = before + [("closed", close_len), ("open", 2 * SIM_FPS)]
        seq = make_sequence(rng, open_pool, closed_pool, segs)
        start = sum(n for _, n in before)
        starts, _ = run(seq, cfg)
        hits = [s for s in starts if start <= s <= start + close_len + 3]
        if hits:
            latencies.append((hits[0] - start + 1) / SIM_FPS)
        else:
            missed += 1
        extra += len([s for s in starts if s < start])   # alarms during normal driving
    out["A"] = {"trials": n_trials, "missed": missed, "false_alarms_before": extra,
                "lat_mean": float(np.mean(latencies)) if latencies else None,
                "lat_max": float(np.max(latencies)) if latencies else None}

    # B) Normal driving only: 30 s with blinks -> expect zero alarms
    false_alarms, blinks = 0, 0
    for _ in range(n_trials):
        seq = make_sequence(rng, open_pool, closed_pool, open_with_blinks(rng, 30))
        starts, b = run(seq, cfg)
        false_alarms += len(starts)
        blinks += b
    out["B"] = {"trials": n_trials, "seconds": 30 * n_trials, "false_alarms": false_alarms,
                "blinks_detected": blinks}

    # C) Boundary: closure just below / just above the 1-second limit
    boundary = {}
    for secs in (0.5, 0.8, 1.2, 1.5):
        alarms = 0
        for _ in range(n_trials // 3):
            segs = [("open", 2 * SIM_FPS), ("closed", int(secs * SIM_FPS)),
                    ("open", 2 * SIM_FPS)]
            starts, _ = run(make_sequence(rng, open_pool, closed_pool, segs), cfg)
            alarms += bool(starts)
        boundary[secs] = (alarms, n_trials // 3)
    out["C"] = boundary

    # Example figure: one simulated episode
    segs = open_with_blinks(rng, 6) + [("closed", int(2.5 * SIM_FPS)), ("open", 2 * SIM_FPS)]
    seq = make_sequence(rng, open_pool, closed_pool, segs)
    det = DrowsinessDetector(cfg)
    alarm_trace = [det.update(e).alarm for e in seq]
    x = np.arange(len(seq)) / SIM_FPS
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(x, seq, lw=1, label="EAR (from dataset images)")
    ax.axhline(t, color="k", ls="--", lw=1, label=f"threshold {t:.3f}")
    ax.fill_between(x, 0, max(seq), where=alarm_trace, color="red", alpha=0.2,
                    label="alarm ON")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("EAR")
    ax.set_title("Simulated drive: blinks, then a 2.5 s eye closure")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "simulation_example.png"), dpi=150)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Level 3
# ---------------------------------------------------------------------------
def level3():
    sessions = []
    for path in sorted(glob.glob(os.path.join(RESULTS, "session_*.csv"))):
        rows = list(csv.DictReader(open(path, newline="")))
        if not rows:
            continue
        head = rows[0]
        markers = [float(r["time_s"]) for r in rows if r["event"] == "marker"]
        alarms = [float(r["time_s"]) for r in rows if r["event"] == "drowsy_start"]
        blinks = sum(r["event"] == "blink" for r in rows)
        duration = float(rows[-1]["time_s"]) if rows[-1]["time_s"] else 0.0

        used, detected, lat = set(), 0, []
        for m in markers:
            match = next((a for a in alarms if a not in used and m < a <= m + MATCH_WINDOW_S),
                         None)
            if match is not None:
                used.add(match)
                detected += 1
                lat.append(match - m)
        sessions.append({
            "name": os.path.basename(path), "threshold": head.get("threshold", ""),
            "fps": head.get("fps", ""), "duration": duration, "trials": len(markers),
            "detected": detected, "missed": len(markers) - detected,
            "unmarked_alarms": len(alarms) - len(used), "blinks": blinks,
            "lat_mean": float(np.mean(lat)) if lat else None})
    return sessions


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def pct(x):
    return f"{100 * x:.1f}%"


def write_report(t, l1, l2, l3):
    L = []
    L.append("# Verification Test Report - EAR Drowsiness Detection System\n")
    L.append(f"*EAR threshold under test: **{t:.3f}** - alarm after "
             f"**{l2['drowsy_frames'] if l2 else 30} consecutive closed frames** "
             f"(1.0 s at {SIM_FPS} FPS).*\n")

    L.append("## Level 1 - Dataset test (frame level)\n")
    if l1:
        L.append("Rule: a face image is classified *Drowsy* if its EAR is below the "
                 "threshold. Measured on the DDD **test split** (30%), which was not used "
                 "to choose the threshold.\n")
        L.append("| Metric | Value |\n|---|---|")
        L.append(f"| Test images | {l1['n_test_images']} |")
        L.append(f"| Face/landmarks detected | {pct(l1['face_rate'])} |")
        L.append(f"| ROC AUC | {l1['auc']:.3f} |")
        L.append(f"| Accuracy | {pct(l1['accuracy'])} |")
        L.append(f"| Recall (drowsy caught) | {pct(l1['recall'])} |")
        L.append(f"| Precision | {pct(l1['precision'])} |")
        L.append(f"| Specificity | {pct(l1['specificity'])} |")
        L.append(f"| F1 score | {l1['f1']:.3f} |\n")
        L.append("![confusion matrix](confusion_matrix.png) ![roc](roc_curve.png)\n")
        L.append("![histogram](ear_histogram.png)\n")
        L.append("**Note:** DDD labels describe the driver's overall state, not only the "
                 "eyes. Some *Drowsy* images show yawning or a tilted head with open eyes, "
                 "and a single image carries no duration information. Frame-level errors "
                 "here are therefore expected; the temporal counter (Levels 2-3) is what "
                 "decides the alarm.\n")
    else:
        L.append(f"*Not run - {EAR_CSV} not found. Run extract_ear.py first.*\n")

    L.append("## Level 2 - Timing-logic test (simulation)\n")
    if l2:
        a, b = l2["A"], l2["B"]
        L.append(f"Simulated 30 FPS EAR sequences built from real dataset values "
                 f"({l2['open_pool']} open-eye samples, {l2['closed_pool']} closed-eye "
                 f"samples), with 5% landmark glitches inserted inside closures.\n")
        L.append("| Test | Trials | Expected | Result |\n|---|---|---|---|")
        L.append(f"| A. Drowsy episode (1.5-4 s closure) | {a['trials']} | alarm every time | "
                 f"**{a['trials'] - a['missed']}/{a['trials']} detected, {a['missed']} missed** |")
        L.append(f"| B. Normal driving with blinks (30 s each) | {b['trials']} | no alarm | "
                 f"**{b['false_alarms']} false alarms** in {b['seconds'] / 60:.0f} min; "
                 f"{b['blinks_detected']} blinks counted |")
        for secs, (alarms, n) in l2["C"].items():
            exp = "no alarm" if secs < 1.0 else "alarm"
            L.append(f"| C. Boundary: {secs} s closure | {n} | {exp} | {alarms}/{n} alarms |")
        if a["lat_mean"] is not None:
            L.append(f"\nDetection latency after eyes close: mean **{a['lat_mean']:.2f} s**, "
                     f"max **{a['lat_max']:.2f} s** (design target: 1.0 s).\n")
        L.append("![simulation](simulation_example.png)\n")
    else:
        L.append("*Not run - needs the dataset EAR file.*\n")

    L.append("## Level 3 - Live webcam test (end to end)\n")
    L.append("**Protocol:** run `python main.py`. For each trial press **m**, then close "
             "your eyes for about 2 seconds, then open them. Between trials, drive/look "
             "normally and blink naturally. Repeat under several conditions (normal light, "
             "dim light, with glasses, head slightly turned). An alarm must follow every "
             f"marker within {MATCH_WINDOW_S:.0f} s.\n")
    if l3:
        L.append("| Session | Threshold | FPS | Duration | Trials | Detected | Missed | "
                 "Unmarked alarms | Blinks | Mean latency |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for s in l3:
            lat = f"{s['lat_mean']:.2f} s" if s["lat_mean"] is not None else "-"
            L.append(f"| {s['name']} | {s['threshold']} | {s['fps']} | {s['duration']:.0f} s | "
                     f"{s['trials']} | {s['detected']} | {s['missed']} | "
                     f"{s['unmarked_alarms']} | {s['blinks']} | {lat} |")
        tt = sum(s["trials"] for s in l3)
        td = sum(s["detected"] for s in l3)
        tu = sum(s["unmarked_alarms"] for s in l3)
        L.append(f"\n**Total: {td}/{tt} drowsy trials detected, {tt - td} missed, "
                 f"{tu} unmarked alarms.**\n")
        L.append("*Latency is measured from the key press, so it includes the moment it "
                 "takes the tester to close their eyes after pressing 'm'.* "
                 "*Unmarked alarms are alarms with no marker before them - check whether "
                 "they were real (e.g. you closed your eyes without pressing m) or false.*\n")
    else:
        L.append("*No session logs found yet - run main.py and do the trials.*\n")

    L.append("## Conclusion\n")
    verdicts = []
    if l2:
        verdicts.append(f"simulation: {l2['A']['missed']} missed drowsy events, "
                        f"{l2['B']['false_alarms']} false alarms on blinks")
    if l3:
        verdicts.append(f"live test: {sum(s['missed'] for s in l3)} missed of "
                        f"{sum(s['trials'] for s in l3)} trials")
    L.append(("Requirement *zero missed drowsy events*: " + "; ".join(verdicts) + ".\n")
             if verdicts else "Run the tests above to fill this section.\n")

    path = os.path.join(RESULTS, "verification_report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    return path


def main():
    os.makedirs(RESULTS, exist_ok=True)
    t = load_threshold()
    l1 = l2 = None
    if os.path.exists(EAR_CSV):
        d = load_ear_csv()
        l1 = level1(d, t)
        l2 = level2(d, t)
    l3 = level3()
    path = write_report(t, l1, l2, l3)
    print(open(path, encoding="utf-8").read())
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
