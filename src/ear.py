"""Eye Aspect Ratio (EAR) computation.

EAR (Soukupova & Cech, 2016) for one eye with 6 landmarks p1..p6:

        p2   p3
    p1          p4
        p6   p5

    EAR = (|p2 - p6| + |p3 - p5|) / (2 * |p1 - p4|)

Open eye  -> EAR roughly 0.25-0.35 (depends on the person)
Closed eye -> EAR drops toward ~0.05-0.15
"""
from __future__ import annotations

import numpy as np

# MediaPipe Face Mesh / Face Landmarker indices, ordered p1..p6
# (p1 = corner, p2/p3 = upper lid, p4 = other corner, p5/p6 = lower lid)
RIGHT_EYE = [33, 160, 158, 133, 153, 144]   # subject's right eye (left side of image)
LEFT_EYE = [362, 385, 387, 263, 373, 380]   # subject's left eye (right side of image)


def eye_aspect_ratio(pts) -> float:
    """EAR for one eye given 6 (x, y) points in pixel coordinates."""
    pts = np.asarray(pts, dtype=float)
    if pts.shape != (6, 2):
        raise ValueError(f"expected 6x2 points, got {pts.shape}")
    vertical_1 = np.linalg.norm(pts[1] - pts[5])
    vertical_2 = np.linalg.norm(pts[2] - pts[4])
    horizontal = np.linalg.norm(pts[0] - pts[3])
    if horizontal < 1e-6:
        return 0.0
    return float((vertical_1 + vertical_2) / (2.0 * horizontal))


def eye_points(landmarks, indices, width: int, height: int) -> np.ndarray:
    """Convert normalized landmarks to pixel coordinates.

    Scaling by the real width/height matters: EAR is a ratio of vertical to
    horizontal distances, so it is wrong on non-square frames if you skip it.
    """
    return np.array([(landmarks[i].x * width, landmarks[i].y * height) for i in indices])


def ear_from_landmarks(landmarks, width: int, height: int):
    """Return (mean_ear, left_ear, right_ear, left_pts, right_pts)."""
    left_pts = eye_points(landmarks, LEFT_EYE, width, height)
    right_pts = eye_points(landmarks, RIGHT_EYE, width, height)
    left = eye_aspect_ratio(left_pts)
    right = eye_aspect_ratio(right_pts)
    return (left + right) / 2.0, left, right, left_pts, right_pts
