"""Loop 12: Benchmark detection, embedding, and FAISS matching across det_size settings."""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import ARTIFACTS_DIR, DATA_DIR
from app.ml.classifier import OpenSetFaceClassifier
from app.ml.model_adapter import InsightFaceAdapter


def run_bench(det_size: int, sample_paths: list[Path]) -> dict:
    adapter = InsightFaceAdapter(pack_name="buffalo_l", det_size=det_size, det_thresh=0.35)
    clf = OpenSetFaceClassifier(ARTIFACTS_DIR)
    clf.load(adapter=adapter)

    # Warm-up
    warm = cv2.imread(str(sample_paths[0]))
    if warm is not None:
        fs = adapter.detect(warm, max_faces=10)
        if fs:
            clf.predict(adapter.embed_aligned(fs[0].aligned_crop))

    det_ms, emb_ms, match_ms, tot_ms = [], [], [], []
    detected_count = 0
    for p in sample_paths:
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        t0 = time.perf_counter()
        faces = adapter.detect(bgr, max_faces=10)
        t1 = time.perf_counter()
        if not faces:
            continue
        detected_count += 1
        emb = adapter.embed_aligned(faces[0].aligned_crop)
        t2 = time.perf_counter()
        clf.predict(emb)
        t3 = time.perf_counter()

        det_ms.append((t1 - t0) * 1000.0)
        emb_ms.append((t2 - t1) * 1000.0)
        match_ms.append((t3 - t2) * 1000.0)
        tot_ms.append((t3 - t0) * 1000.0)

    return {
        "det_size": det_size,
        "images_tested": len(sample_paths),
        "images_detected": detected_count,
        "detection_ms_mean": round(float(np.mean(det_ms)), 2) if det_ms else 0.0,
        "embedding_ms_mean": round(float(np.mean(emb_ms)), 2) if emb_ms else 0.0,
        "matching_ms_mean": round(float(np.mean(match_ms)), 2) if match_ms else 0.0,
        "total_ms_mean": round(float(np.mean(tot_ms)), 2) if tot_ms else 0.0,
        "total_ms_p95": round(float(np.percentile(tot_ms, 95)), 2) if tot_ms else 0.0,
        "under_500ms": bool(tot_ms and float(np.mean(tot_ms)) < 500.0),
    }


def main() -> None:
    samples = sorted((DATA_DIR / "samples").glob("*"))[:15]
    if not samples:
        raise FileNotFoundError("No sample images in data/samples/")

    results = [run_bench(ds, samples) for ds in (640, 480, 320)]
    payload = {
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "provider": "ONNX Runtime CPUExecutionProvider",
        },
        "benchmarks": results,
    }
    (ARTIFACTS_DIR / "latency_benchmark.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
