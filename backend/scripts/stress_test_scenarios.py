"""Loop 0 & Loop 11: Real-world recognition stress tests (multi-face, unknown, blur, dark, low-res, rotated)."""

from __future__ import annotations

import csv
import json
import sys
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


def _evaluate_bgr(adapter: InsightFaceAdapter, clf: OpenSetFaceClassifier, bgr: np.ndarray) -> list[dict]:
    faces = adapter.detect_and_embed(bgr, max_faces=25, det_thresh=0.35, embed_low_quality=False)
    out = []
    for f in faces:
        if f.quality.is_low_quality or f.embedding is None:
            out.append(
                {
                    "face_id": f.face_id,
                    "status": "low_quality",
                    "warnings": f.quality.warnings,
                    "bbox": f.bbox,
                }
            )
        else:
            pred = clf.predict(f.embedding)
            out.append(
                {
                    "face_id": f.face_id,
                    "status": pred.status,
                    "player": pred.player_slug,
                    "similarity": pred.similarity,
                    "margin": pred.margin,
                    "warnings": f.quality.warnings,
                }
            )
    return out


def main() -> None:
    adapter = InsightFaceAdapter(pack_name="buffalo_l", det_size=640)
    clf = OpenSetFaceClassifier(ARTIFACTS_DIR)
    clf.load(adapter=adapter)

    report = {}

    # 1. Test real multi-face group photos flagged in dataset_manifest.csv
    manifest = DATA_DIR / "metadata" / "dataset_manifest.csv"
    multi_paths = []
    with manifest.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["face_status"].startswith("multi_face_flagged") and r["is_unknown_identity"] == "false":
                multi_paths.append((r["image_path"], r["player_slug"]))
                if len(multi_paths) >= 8:
                    break

    multi_results = []
    for rel, expected_slug in multi_paths:
        bgr = cv2.imread(str(ROOT_DIR / rel))
        if bgr is None:
            continue
        res = _evaluate_bgr(adapter, clf, bgr)
        multi_results.append(
            {
                "image_path": rel,
                "folder_label": expected_slug,
                "faces_detected": len(res),
                "identified": [r["player"] for r in res if r["status"] == "identified"],
                "unknown_count": sum(1 for r in res if r["status"] == "unknown"),
                "low_quality_count": sum(1 for r in res if r["status"] == "low_quality"),
            }
        )
    report["multi_face_group_photos"] = multi_results

    # 2. Degraded quality stress tests on real test-split raw images
    samples = sorted((DATA_DIR / "samples").glob("*.jpg"))[:5]
    degradation_results = []
    for p in samples:
        orig = cv2.imread(str(p))
        if orig is None:
            continue
        slug = p.stem

        # Heavy Gaussian blur
        blurred = cv2.GaussianBlur(orig, (25, 25), 9)
        blur_res = _evaluate_bgr(adapter, clf, blurred)

        # Very dark underexposed
        dark = np.clip(orig.astype(np.float32) * 0.14, 0, 255).astype(np.uint8)
        dark_res = _evaluate_bgr(adapter, clf, dark)

        # Tiny downscaled then upscaled
        h, w = orig.shape[:2]
        tiny = cv2.resize(orig, (48, max(32, int(48 * h / w))))
        tiny_res = _evaluate_bgr(adapter, clf, tiny)

        # Heavy 45-deg rotation
        M = cv2.getRotationMatrix2D((w / 2, h / 2), 45, 1.0)
        rot = cv2.warpAffine(orig, M, (w, h))
        rot_res = _evaluate_bgr(adapter, clf, rot)

        degradation_results.append(
            {
                "expected_player": slug,
                "clean": _evaluate_bgr(adapter, clf, orig),
                "heavy_blur": blur_res,
                "very_dark": dark_res,
                "tiny_resolution": tiny_res,
                "rotated_45deg": rot_res,
            }
        )

    report["degradation_stress_tests"] = degradation_results
    (ARTIFACTS_DIR / "stress_test_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
