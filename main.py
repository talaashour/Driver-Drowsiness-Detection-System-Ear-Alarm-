"""Real-time driver drowsiness monitor (webcam).

Run:
    python main.py                 # webcam 0, with 5-second personal calibration
    python main.py --no-calibrate  # use the threshold from results/threshold.json
    python main.py --source video.mp4

Keys while running:
    m  = mark a TEST TRIAL: press it, then close your eyes for ~2 s.
         verify.py later checks that every marked trial produced an alarm.
    s  = sound on/off
    q  = quit

Every event (blink, drowsy_start, drowsy_end, marker) is written to
results/session_<date-time>.csv so the verification report can use it.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time

import cv2

from src.alarm import Alarm
from src.detector import DetectorConfig, DrowsinessDetector, frames_for_seconds
from src.ear import ear_from_landmarks
from src.landmarks import FaceLandmarkDetector

RESULTS_DIR = "results"
THRESHOLD_FILE = os.path.join(RESULTS_DIR, "threshold.json")

# Colors (OpenCV uses BGR order)
GREEN, RED, YELLOW, WHITE = (0, 200, 0), (0, 0, 255), (0, 220, 255), (255, 255, 255)


def parse_args():
    p = argparse.ArgumentParser(description="Real-time EAR drowsiness detector")
    p.add_argument("--source", default="0", help="webcam index (0) or a video file path")
    p.add_argument("--threshold", type=float, default=None,
                   help="EAR threshold (default: results/threshold.json, else 0.21)")
    p.add_argument("--seconds", type=float, default=1.0,
                   help="eye-closure duration that triggers the alarm (default 1.0 s)")
    p.add_argument("--no-calibrate", action="store_true",
                   help="skip the 5-second personal calibration")
    p.add_argument("--no-sound", action="store_true", help="visual alert only")
    p.add_argument("--log-frames", action="store_true",
                   help="also save EAR for every frame (bigger CSV, useful for plots)")
    return p.parse_args()


def load_dataset_threshold() -> float:
    """Threshold chosen by tune_threshold.py, or the common default 0.21."""
    if os.path.exists(THRESHOLD_FILE):
        with open(THRESHOLD_FILE) as f:
            return float(json.load(f)["threshold"])
    return 0.21


def open_camera(source: str):
    if source.isdigit():
        index = int(source)
        # CAP_DSHOW opens webcams much faster on Windows
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if sys.platform.startswith("win") \
            else cv2.VideoCapture(index)
    else:
        cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        sys.exit(f"Could not open video source '{source}'. Is the webcam used by another app?")
    return cap


def draw_text(img, text, org, color=WHITE, scale=0.6, thick=2):
    # Black outline first so text is readable on any background
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick)


def calibrate(cap, landmarker, seconds=5.0):
    """Ask the driver to keep eyes open; measure their normal EAR and the camera FPS.

    Returns (personal_threshold or None, measured_fps).
    """
    ears, frames, start = [], 0, time.perf_counter()
    while (elapsed := time.perf_counter() - start) < seconds:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        frames += 1
        h, w = frame.shape[:2]
        lm = landmarker.detect(frame)
        if lm is not None:
            ears.append(ear_from_landmarks(lm, w, h)[0])
        draw_text(frame, "CALIBRATING - keep your eyes OPEN and look at the camera",
                  (10, 30), YELLOW, 0.55)
        draw_text(frame, f"{seconds - elapsed:0.1f} s", (10, 60), YELLOW)
        cv2.imshow("Drowsiness Monitor", frame)
        cv2.waitKey(1)
    fps = frames / max(time.perf_counter() - start, 1e-6)
    if len(ears) < 10:
        print("[calibration] face not found often enough - using the dataset threshold")
        return None, fps
    open_ear = statistics.median(ears)
    # Closed eyes are far below the open value; 70% of the open EAR is a safe cut.
    personal = min(max(0.70 * open_ear, 0.12), 0.30)
    print(f"[calibration] open-eye EAR = {open_ear:.3f} -> personal threshold = {personal:.3f}")
    return personal, fps


def main():
    args = parse_args()
    os.makedirs(RESULTS_DIR, exist_ok=True)

    cap = open_camera(args.source)
    landmarker = FaceLandmarkDetector(mode="video")
    alarm = Alarm(enabled=not args.no_sound)

    # ---- 1. Choose the EAR threshold and measure FPS -------------------------
    threshold = args.threshold if args.threshold is not None else load_dataset_threshold()
    source_of_threshold = "command line" if args.threshold is not None else "dataset"
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not args.no_calibrate and args.source.isdigit():
        personal, fps = calibrate(cap, landmarker)
        if personal is not None and args.threshold is None:
            threshold, source_of_threshold = personal, "personal calibration"
    fps = fps if 5 <= fps <= 120 else 30.0   # guard against nonsense values

    # ---- 2. Convert the time threshold into a frame counter ------------------
    cfg = DetectorConfig(ear_threshold=threshold,
                         drowsy_frames=frames_for_seconds(args.seconds, fps),
                         gap_tolerance=frames_for_seconds(0.1, fps),
                         reopen_frames=frames_for_seconds(0.2, fps))
    detector = DrowsinessDetector(cfg)
    print(f"[setup] threshold={threshold:.3f} ({source_of_threshold}), FPS~{fps:.1f}, "
          f"alarm after {cfg.drowsy_frames} closed frames (~{args.seconds}s)")

    # ---- 3. Prepare the event log --------------------------------------------
    session = time.strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(RESULTS_DIR, f"session_{session}.csv")
    log_file = open(log_path, "w", newline="")
    log = csv.writer(log_file)
    log.writerow(["time_s", "frame", "event", "ear", "threshold", "drowsy_frames", "fps"])
    log.writerow([0, 0, "session_start", "", f"{threshold:.4f}", cfg.drowsy_frames,
                  f"{fps:.2f}"])

    # ---- 4. Main loop ---------------------------------------------------------
    t0 = time.perf_counter()
    fps_display, last_t = fps, t0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break                      # end of video file / camera unplugged
            if args.source.isdigit():
                frame = cv2.flip(frame, 1)  # mirror image feels natural for a webcam
            now = time.perf_counter()
            t = now - t0
            h, w = frame.shape[:2]

            # a) landmarks -> EAR
            lm = landmarker.detect(frame)
            ear = None
            if lm is not None:
                ear, _, _, left_pts, right_pts = ear_from_landmarks(lm, w, h)
                for pts in (left_pts, right_pts):
                    cv2.polylines(frame, [pts.astype(int)], True, GREEN, 1)

            # b) temporal decision
            r = detector.update(ear)
            if r.event:
                log.writerow([f"{t:.3f}", detector.frame_index, r.event,
                              f"{ear:.4f}" if ear is not None else "", "", "", ""])
                if r.event == "drowsy_start":
                    print(f"[{t:7.2f}s] DROWSY EVENT #{detector.drowsy_count}")
            elif args.log_frames:
                log.writerow([f"{t:.3f}", detector.frame_index, "frame",
                              f"{ear:.4f}" if ear is not None else "", "", "", ""])

            # c) alarm
            if r.alarm:
                alarm.start()
            else:
                alarm.stop()

            # d) on-screen display
            fps_display = 0.9 * fps_display + 0.1 / max(now - last_t, 1e-6)
            last_t = now
            ear_txt = f"{r.ear:.3f}" if r.ear is not None else "no face"
            draw_text(frame, f"EAR: {ear_txt}  (threshold {threshold:.3f})", (10, 25))
            draw_text(frame, f"Closed frames: {r.closed_run}/{cfg.drowsy_frames}", (10, 50),
                      YELLOW if r.closed else WHITE)
            draw_text(frame, f"Blinks: {detector.blink_count}   Drowsy events: "
                             f"{detector.drowsy_count}", (10, 75))
            draw_text(frame, f"FPS: {fps_display:.0f}   [m]=mark trial [s]=sound [q]=quit",
                      (10, h - 12), WHITE, 0.5, 1)
            if r.alarm:
                cv2.rectangle(frame, (0, h // 2 - 40), (w, h // 2 + 40), RED, -1)
                draw_text(frame, "DROWSINESS ALERT!  WAKE UP!", (w // 2 - 230, h // 2 + 12),
                          WHITE, 1.0, 3)
            cv2.imshow("Drowsiness Monitor", frame)

            # e) keyboard
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("m"):
                log.writerow([f"{t:.3f}", detector.frame_index, "marker", "", "", "", ""])
                print(f"[{t:7.2f}s] trial marked - close your eyes now")
            if key == ord("s"):
                alarm.enabled = not alarm.enabled
                if not alarm.enabled:
                    alarm.stop()
    finally:
        log.writerow([f"{time.perf_counter() - t0:.3f}", detector.frame_index,
                      "session_end", "", "", "", ""])
        log_file.close()
        alarm.stop()
        landmarker.close()
        cap.release()
        cv2.destroyAllWindows()
        print(f"Saved event log to {log_path}")
        print(f"Blinks: {detector.blink_count}, drowsy events: {detector.drowsy_count}")


if __name__ == "__main__":
    main()
