"""Unit tests for the EAR formula and the temporal counter.

Run:  python -m pytest -q
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.detector import DetectorConfig, DrowsinessDetector, frames_for_seconds  # noqa: E402
from src.ear import eye_aspect_ratio  # noqa: E402


def eye(height, width=30.0):
    """Six eye points: corners at x=0 and x=width, lids at +/- height/2."""
    h = height / 2
    return [(0, 0), (10, -h), (20, -h), (width, 0), (20, h), (10, h)]


def test_ear_open_vs_closed():
    open_ear = eye_aspect_ratio(eye(9))      # (9 + 9) / (2 * 30) = 0.30
    closed_ear = eye_aspect_ratio(eye(1.5))  # 0.05
    assert abs(open_ear - 0.30) < 1e-9
    assert abs(closed_ear - 0.05) < 1e-9


def test_ear_is_scale_invariant():
    pts = np.array(eye(9))
    assert abs(eye_aspect_ratio(pts) - eye_aspect_ratio(pts * 4)) < 1e-9


def run(seq, **kw):
    det = DrowsinessDetector(DetectorConfig(ear_threshold=0.2, drowsy_frames=30,
                                            smoothing_window=1, **kw))
    events = [det.update(e).event for e in seq]
    return det, [e for e in events if e]


def test_blink_does_not_trigger_alarm():
    det, events = run([0.3] * 30 + [0.1] * 8 + [0.3] * 30)
    assert det.blink_count == 1
    assert det.drowsy_count == 0
    assert "drowsy_start" not in events


def test_long_closure_triggers_alarm_exactly_once():
    det, events = run([0.3] * 30 + [0.1] * 60 + [0.3] * 30)
    assert events.count("drowsy_start") == 1
    assert events.count("drowsy_end") == 1
    assert det.blink_count == 0


def test_alarm_fires_on_the_threshold_frame():
    det = DrowsinessDetector(DetectorConfig(ear_threshold=0.2, drowsy_frames=30,
                                            smoothing_window=1))
    for i in range(1, 31):
        r = det.update(0.1)
    assert r.event == "drowsy_start" and i == 30


def test_one_glitch_frame_does_not_reset_counter():
    # 20 closed, 1 glitch "open", 20 closed: still one long closure (41 frames)
    det, events = run([0.3] * 10 + [0.1] * 20 + [0.3] + [0.1] * 20 + [0.3] * 20)
    assert events.count("drowsy_start") == 1


def test_no_face_counts_as_closed():
    det, events = run([0.3] * 10 + [None] * 40 + [0.3] * 20)
    assert events.count("drowsy_start") == 1


def test_frames_for_seconds():
    assert frames_for_seconds(1.0, 30) == 30
    assert frames_for_seconds(1.0, 24.5) == 25
