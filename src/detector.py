"""Drowsiness decision logic: the temporal threshold counter.

This file has NO camera or MediaPipe code on purpose. It only receives one EAR
value per frame and decides what is happening. That makes it easy to test
with fake EAR sequences (see tests/ and verify.py).

How it works, frame by frame:

    EAR value --> smoothing --> closed?  (EAR < threshold)
                                   |
             +---------------------+----------------------+
             | closed                                     | open
             v                                            v
     closed_run += 1                              open_run += 1
     if closed_run >= drowsy_frames:              if open_run is long enough:
         ALARM ON (new drowsy event)                  short closure  -> it was a BLINK
                                                      alarm on       -> ALARM OFF
                                                      closed_run = 0

Why a counter? A normal blink lasts ~0.1-0.4 s. Only a closure that lasts
longer than `drowsy_frames` frames (e.g. 1 s = 30 frames at 30 FPS) is treated
as drowsiness, so blinks never trigger the alarm.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass


@dataclass
class DetectorConfig:
    ear_threshold: float = 0.21   # EAR below this = eyes closed (tune with tune_threshold.py)
    drowsy_frames: int = 30       # consecutive closed frames that trigger the alarm
    blink_min_frames: int = 2     # shorter closures are treated as noise, not blinks
    gap_tolerance: int = 3        # open frames allowed INSIDE a closure (~0.1 s of landmark jitter)
    reopen_frames: int = 5        # open frames needed to switch the alarm off
    smoothing_window: int = 3     # moving-median window applied to EAR (1 = off)
    no_face_counts_as_closed: bool = True  # head dropped forward -> treat as eyes closed


def frames_for_seconds(seconds: float, fps: float) -> int:
    """Convert a time threshold into a frame-count threshold."""
    return max(1, math.ceil(seconds * fps))


@dataclass
class FrameResult:
    ear: float | None        # smoothed EAR (None if no face)
    closed: bool             # eyes considered closed this frame
    closed_run: int          # current length of the closure, in frames
    alarm: bool              # alarm currently on
    event: str | None        # "blink", "drowsy_start", "drowsy_end" or None


class DrowsinessDetector:
    def __init__(self, config: DetectorConfig | None = None):
        self.cfg = config or DetectorConfig()
        self.reset()

    def reset(self):
        self._history = deque(maxlen=max(1, self.cfg.smoothing_window))
        self.closed_run = 0      # frames in the current closure
        self.open_run = 0        # consecutive open frames
        self.alarm = False
        self.blink_count = 0
        self.drowsy_count = 0
        self.frame_index = 0

    def _smooth(self, ear: float) -> float:
        """Moving median: removes single-frame spikes without adding much delay."""
        self._history.append(ear)
        values = sorted(self._history)
        return values[len(values) // 2]

    def update(self, ear: float | None) -> FrameResult:
        """Feed one frame's EAR (or None when no face was found)."""
        self.frame_index += 1
        event = None

        # 1) Decide whether the eyes are closed in this frame
        if ear is None:
            smoothed = None
            closed = self.cfg.no_face_counts_as_closed
        else:
            smoothed = self._smooth(ear)
            closed = smoothed < self.cfg.ear_threshold

        # 2) Update the counters
        if closed:
            # If we were in a short "open" gap inside a closure, the gap
            # frames still count toward the closure length.
            if self.closed_run > 0 and self.open_run > 0:
                self.closed_run += self.open_run
            self.closed_run += 1
            self.open_run = 0

            if not self.alarm and self.closed_run >= self.cfg.drowsy_frames:
                self.alarm = True
                self.drowsy_count += 1
                event = "drowsy_start"
        else:
            self.open_run += 1
            eyes_really_reopened = self.open_run > self.cfg.gap_tolerance

            if eyes_really_reopened and self.closed_run > 0:
                # The closure is over. Was it a blink?
                if not self.alarm and self.closed_run >= self.cfg.blink_min_frames:
                    self.blink_count += 1
                    event = "blink"
                self.closed_run = 0

            if self.alarm and self.open_run >= max(self.cfg.reopen_frames,
                                                   self.cfg.gap_tolerance + 1):
                self.alarm = False
                event = "drowsy_end"

        return FrameResult(smoothed, closed, self.closed_run, self.alarm, event)
