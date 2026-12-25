"""Face detector wrapper and educational Haar Cascade baseline."""

from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np

from app.ml.model_adapter import DetectedFace, FaceModelAdapter


def detect_faces(
    adapter: FaceModelAdapter,
    bgr: np.ndarray,
    max_faces: int = 25,
    det_thresh: float = 0.35,
) -> List[DetectedFace]:
    """Run primary face detection, alignment, and quality assessment."""
    return adapter.detect(bgr, max_faces=max_faces, det_thresh=det_thresh)


def detect_faces_haar_baseline(bgr: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """Educational OpenCV Haar Cascade baseline (unsuitable for production multi-pose recognition)."""
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(cascade_path)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    rects = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(36, 36))
    return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in rects]
