"""512-d L2-normalized embedding utilities."""

from __future__ import annotations

from typing import List

import numpy as np

from app.ml.model_adapter import DetectedFace, FaceModelAdapter


def extract_embedding(adapter: FaceModelAdapter, aligned_bgr: np.ndarray) -> np.ndarray:
    """Extract a single L2-normalized 512-d facial embedding."""
    return adapter.embed_aligned(aligned_bgr)


def detect_align_embed(
    adapter: FaceModelAdapter,
    bgr: np.ndarray,
    max_faces: int = 25,
    det_thresh: float = 0.35,
    embed_low_quality: bool = False,
) -> List[DetectedFace]:
    """Detect all faces, align to 112x112, run quality gate, and compute 512-d embeddings."""
    return adapter.detect_and_embed(
        bgr,
        max_faces=max_faces,
        det_thresh=det_thresh,
        embed_low_quality=embed_low_quality,
    )
