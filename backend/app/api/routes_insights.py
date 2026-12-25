"""Model insights, dataset audit, evaluation metrics, and offline plot endpoints."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from app.core.config import ARTIFACTS_DIR, DATA_DIR
from app.services.recognition_service import recognition_service

router = APIRouter(prefix="/api", tags=["Model & Dataset Insights"])


@router.get("/dataset/summary")
def get_dataset_summary():
    report_path = DATA_DIR / "metadata" / "dataset_report.json"
    if not report_path.exists():
        raise HTTPException(status_code=404, detail="Dataset report not generated yet. Run prepare_dataset.py.")
    return json.loads(report_path.read_text(encoding="utf-8"))


@router.get("/model/info")
def get_model_info():
    meta_path = ARTIFACTS_DIR / "model_meta.json"
    thresh_path = ARTIFACTS_DIR / "threshold.json"
    if not meta_path.exists() or not thresh_path.exists():
        raise HTTPException(status_code=404, detail="Model artifacts not built yet.")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    thresh = json.loads(thresh_path.read_text(encoding="utf-8"))
    return {
        "model_meta": meta,
        "threshold_config": {
            "scoring_mode": thresh.get("scoring_mode"),
            "min_similarity": thresh.get("min_similarity"),
            "min_margin": thresh.get("min_margin"),
            "calibration": thresh.get("calibration"),
            "reference_065_comparison": thresh.get("reference_065_comparison"),
        },
        "runtime_loaded": recognition_service.model_loaded and recognition_service.classifier_loaded,
        "licence_and_limitations": {
            "insightface_weights": "InsightFace buffalo_l pretrained weights are licensed for non-commercial research only.",
            "dataset_provenance": "Kaggle player images are web-scraped without original photographer attribution; used strictly for academic evaluation.",
            "known_failure_modes": [
                "Full batting helmets with closed grilles or dark sunglasses can trigger low-quality/occlusion warnings.",
                "Extreme side profiles (>30° yaw) or tiny background crowd faces (<40px) reduce ArcFace separability.",
                "Open-set unknown faces visually resembling an enrolled player may approach the similarity boundary.",
            ],
        },
    }


@router.get("/evaluation/summary")
def get_evaluation_summary():
    eval_path = ARTIFACTS_DIR / "evaluation_summary.json"
    if not eval_path.exists():
        raise HTTPException(status_code=404, detail="Evaluation report not generated yet. Run evaluate_model.py.")
    return json.loads(eval_path.read_text(encoding="utf-8"))


@router.get("/artifacts/plots/{plot_name}")
def get_evaluation_plot(plot_name: str):
    allowed = {
        "class_distribution.png",
        "confusion_matrix.png",
        "similarity_distributions.png",
        "threshold_curve.png",
        "model_comparison.png",
    }
    if plot_name not in allowed:
        raise HTTPException(status_code=404, detail="Unknown plot asset.")
    target = (ARTIFACTS_DIR / "plots" / plot_name).resolve()
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Plot file has not been generated.")
    return FileResponse(target)
