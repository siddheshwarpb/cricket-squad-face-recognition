"""Loop 3.3 & Loop 4: Compare classifiers on validation data, tune open-set thresholds, and calibrate confidence."""

from __future__ import annotations

import csv
import json
import pickle
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from skimage.feature import hog
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

ROOT_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import ARTIFACTS_DIR, DATA_DIR
from app.core.logging import get_logger

logger = get_logger("train_classifier")


def _score_cosine_prototype(X_query: np.ndarray, prototypes: np.ndarray) -> np.ndarray:
    return X_query @ prototypes.T  # (N, C)


def _score_cosine_gallery_top3(
    X_query: np.ndarray,
    X_gallery: np.ndarray,
    y_gallery: np.ndarray,
    prototypes: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    sim_all = X_query @ X_gallery.T  # (N, M)
    proto_sim = X_query @ prototypes.T  # (N, C)
    out = np.zeros((X_query.shape[0], num_classes), dtype=np.float32)
    for c in range(num_classes):
        cols = sim_all[:, y_gallery == c]
        if cols.shape[1] == 0:
            out[:, c] = proto_sim[:, c]
        else:
            k = min(3, cols.shape[1])
            top_k = np.sort(cols, axis=1)[:, -k:]
            out[:, c] = 0.7 * top_k.mean(axis=1) + 0.3 * proto_sim[:, c]
    return out


def _compute_hog_features(splits_csv: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Optional handcrafted HOG + SVM baseline (Loop 3.3)."""
    with splits_csv.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    class_names = json.loads((DATA_DIR / "metadata" / "class_names.json").read_text(encoding="utf-8"))["classes"]
    slug_to_idx = {c["slug"]: i for i, c in enumerate(class_names)}

    X_tr, y_tr, X_va, y_va = [], [], [], []
    for r in rows:
        if r["is_unknown"] != "false" or r["split"] not in {"train", "validation"}:
            continue
        img = cv2.imread(str(ROOT_DIR / r["cropped_path"]), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        img = cv2.resize(img, (64, 64))
        feat = hog(img, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), feature_vector=True)
        idx = slug_to_idx[r["player_slug"]]
        if r["split"] == "train":
            X_tr.append(feat)
            y_tr.append(idx)
        else:
            X_va.append(feat)
            y_va.append(idx)
    return np.array(X_tr), np.array(y_tr), np.array(X_va), np.array(y_va)


def _tune_threshold(
    val_scores: np.ndarray,
    val_y: np.ndarray,
    unk_scores: np.ndarray,
) -> dict:
    """Tune (min_similarity, min_margin) on validation known + validation unknown identities."""
    val_sorted = np.sort(val_scores, axis=1)
    val_top1_sim = val_sorted[:, -1]
    val_margin = val_sorted[:, -1] - val_sorted[:, -2]
    val_pred = np.argmax(val_scores, axis=1)
    val_correct = val_pred == val_y

    unk_sorted = np.sort(unk_scores, axis=1)
    unk_top1_sim = unk_sorted[:, -1]
    unk_margin = unk_sorted[:, -1] - unk_sorted[:, -2]

    # Sweep similarity thresholds for curve reporting (with fixed baseline margin 0.03)
    curve = []
    for th in np.round(np.linspace(0.15, 0.70, 23), 3):
        accepted_known = val_top1_sim >= th
        accepted_correct = accepted_known & val_correct
        tar = float(accepted_correct.sum() / len(val_y))
        frr = float((~accepted_known).sum() / len(val_y))
        far = float((unk_top1_sim >= th).sum() / len(unk_top1_sim))
        # Balanced open-set accuracy (half known-correct rate, half unknown-reject rate)
        tnr = 1.0 - far
        bal_acc = 0.5 * (tar + tnr)
        curve.append(
            {
                "threshold": float(th),
                "tar": round(tar, 4),
                "frr": round(frr, 4),
                "far": round(far, 4),
                "tnr": round(tnr, 4),
                "open_set_balanced_acc": round(bal_acc, 4),
            }
        )

    # Jointly optimize (min_similarity, min_margin) prioritizing low FAR (<= 0.06 if possible) and max balanced accuracy
    best = None
    for min_sim in np.round(np.linspace(0.22, 0.58, 37), 3):
        for min_margin in [0.0, 0.02, 0.03, 0.04, 0.05, 0.07]:
            pass_val = (val_top1_sim >= min_sim) & ((val_margin >= min_margin) | (val_top1_sim >= min_sim + 0.14))
            pass_unk = (unk_top1_sim >= min_sim) & ((unk_margin >= min_margin) | (unk_top1_sim >= min_sim + 0.14))
            tar = float((pass_val & val_correct).sum() / len(val_y))
            frr = float((~pass_val).sum() / len(val_y))
            far = float(pass_unk.sum() / len(unk_top1_sim))
            tnr = 1.0 - far
            # Penalize false acceptances slightly more (academic open-set safety)
            score = 0.48 * tar + 0.52 * tnr
            if far > 0.08:
                score -= (far - 0.08) * 1.5
            cand = {
                "min_similarity": float(min_sim),
                "min_margin": float(min_margin),
                "val_tar": round(tar, 4),
                "val_frr": round(frr, 4),
                "val_far": round(far, 4),
                "val_tnr": round(tnr, 4),
                "objective": round(score, 4),
            }
            if best is None or cand["objective"] > best["objective"]:
                best = cand

    # Fit Platt calibration on validation (known correct=1 vs wrong/unknown=0)
    cal_X = np.vstack(
        [
            np.column_stack([val_top1_sim, val_margin]),
            np.column_stack([unk_top1_sim, unk_margin]),
        ]
    )
    cal_y = np.concatenate([val_correct.astype(int), np.zeros(len(unk_top1_sim), dtype=int)])
    platt = LogisticRegression(C=2.0, max_iter=500)
    platt.fit(cal_X, cal_y)

    # Report what hardcoded 0.65 example would have done (Loop 4.2!)
    frr_at_065 = float((val_top1_sim < 0.65).sum() / len(val_y))
    far_at_065 = float((unk_top1_sim >= 0.65).sum() / len(unk_top1_sim))

    return {
        **best,
        "reference_065_comparison": {
            "threshold": 0.65,
            "val_frr": round(frr_at_065, 4),
            "val_far": round(far_at_065, 4),
            "note": "Demonstrates why 0.65 is overly strict for ArcFace cosine similarity across poses.",
        },
        "calibration": {
            "enabled": True,
            "method": "platt_logistic_on_val_similarity_and_margin",
            "coef_similarity": round(float(platt.coef_[0][0]), 6),
            "coef_margin": round(float(platt.coef_[0][1]), 6),
            "intercept": round(float(platt.intercept_[0]), 6),
        },
        "threshold_curve": curve,
    }


def main() -> None:
    npz_path = ARTIFACTS_DIR / "split_embeddings.npz"
    proto_path = ARTIFACTS_DIR / "player_prototypes.npy"
    if not npz_path.exists() or not proto_path.exists():
        raise FileNotFoundError("Run build_dataset.py before train_classifier.py")

    data = np.load(npz_path, allow_pickle=False)
    X_train = data["X_train"]
    y_train = data["y_train"]
    X_train_aug = data["X_train_aug"]
    y_train_aug = data["y_train_aug"]
    X_val = data["X_val"]
    y_val = data["y_val"]
    X_val_unk = data["X_val_unk"]

    prototypes = np.load(proto_path).astype(np.float32)
    num_classes = prototypes.shape[0]

    comparisons: List[dict] = []

    # A1. Cosine / FAISS Prototype
    val_proto_scores = _score_cosine_prototype(X_val, prototypes)
    val_proto_pred = np.argmax(val_proto_scores, axis=1)
    comparisons.append(
        {
            "name": "cosine_prototype",
            "label": "Cosine Similarity (FAISS Prototypes)",
            "features": "ArcFace 512-d L2",
            "val_top1_acc": round(float(accuracy_score(y_val, val_proto_pred)), 4),
            "val_macro_f1": round(float(f1_score(y_val, val_proto_pred, average="macro")), 4),
            "supports_incremental_enrol": True,
        }
    )

    # A2. Cosine / FAISS Gallery Top-3 + Prototype blend
    val_gal_scores = _score_cosine_gallery_top3(X_val, X_train, y_train, prototypes, num_classes)
    val_gal_pred = np.argmax(val_gal_scores, axis=1)
    comparisons.append(
        {
            "name": "cosine_gallery_top3",
            "label": "Cosine Similarity (FAISS Gallery Top-3)",
            "features": "ArcFace 512-d L2",
            "val_top1_acc": round(float(accuracy_score(y_val, val_gal_pred)), 4),
            "val_macro_f1": round(float(f1_score(y_val, val_gal_pred, average="macro")), 4),
            "supports_incremental_enrol": True,
        }
    )

    # B. Linear SVM (trained on augmented train embeddings)
    svm_rbf = SVC(C=2.5, kernel="rbf", probability=True, random_state=42)
    svm_rbf.fit(X_train_aug, y_train_aug)
    val_svm_pred = svm_rbf.predict(X_val)
    comparisons.append(
        {
            "name": "svm_rbf",
            "label": "SVM (RBF Kernel on 512-d Embeddings)",
            "features": "ArcFace 512-d L2",
            "val_top1_acc": round(float(accuracy_score(y_val, val_svm_pred)), 4),
            "val_macro_f1": round(float(f1_score(y_val, val_svm_pred, average="macro")), 4),
            "supports_incremental_enrol": False,
        }
    )

    # C. Logistic Regression
    logreg = LogisticRegression(C=4.0, max_iter=1000, random_state=42)
    logreg.fit(X_train_aug, y_train_aug)
    val_lr_pred = logreg.predict(X_val)
    comparisons.append(
        {
            "name": "logistic_regression",
            "label": "Logistic Regression (512-d Embeddings)",
            "features": "ArcFace 512-d L2",
            "val_top1_acc": round(float(accuracy_score(y_val, val_lr_pred)), 4),
            "val_macro_f1": round(float(f1_score(y_val, val_lr_pred, average="macro")), 4),
            "supports_incremental_enrol": False,
        }
    )

    # D. Handcrafted HOG + Linear SVM baseline (educational comparison)
    splits_csv = DATA_DIR / "metadata" / "splits_index.csv"
    X_hog_tr, y_hog_tr, X_hog_va, y_hog_va = _compute_hog_features(splits_csv)
    if len(X_hog_tr) > 0 and len(X_hog_va) > 0:
        hog_svm = make_pipeline(StandardScaler(), LinearSVC(C=0.1, max_iter=2000, random_state=42))
        hog_svm.fit(X_hog_tr, y_hog_tr)
        val_hog_pred = hog_svm.predict(X_hog_va)
        comparisons.append(
            {
                "name": "hog_svm_baseline",
                "label": "HOG + Linear SVM (Handcrafted Baseline)",
                "features": "HOG 1764-d (64x64)",
                "val_top1_acc": round(float(accuracy_score(y_hog_va, val_hog_pred)), 4),
                "val_macro_f1": round(float(f1_score(y_hog_va, val_hog_pred, average="macro")), 4),
                "supports_incremental_enrol": False,
            }
        )

    # Save sklearn classifier (LogReg/SVM) as auxiliary probability scorer
    with (ARTIFACTS_DIR / "winner_classifier.pkl").open("wb") as f:
        pickle.dump(logreg if comparisons[3]["val_macro_f1"] >= comparisons[2]["val_macro_f1"] else svm_rbf, f)

    # Pick cosine scoring mode between prototype and gallery_top3 strictly on validation macro_f1
    scoring_mode = (
        "cosine_gallery_top3"
        if comparisons[1]["val_macro_f1"] >= comparisons[0]["val_macro_f1"]
        else "cosine_prototype"
    )
    chosen_val_scores = val_gal_scores if scoring_mode == "cosine_gallery_top3" else val_proto_scores
    unk_scores = (
        _score_cosine_gallery_top3(X_val_unk, X_train, y_train, prototypes, num_classes)
        if scoring_mode == "cosine_gallery_top3"
        else _score_cosine_prototype(X_val_unk, prototypes)
    )

    threshold_payload = _tune_threshold(chosen_val_scores, y_val, unk_scores)
    threshold_payload["scoring_mode"] = scoring_mode
    threshold_payload["classifier_comparisons_val"] = comparisons
    (ARTIFACTS_DIR / "threshold.json").write_text(json.dumps(threshold_payload, indent=2), encoding="utf-8")

    logger.info("Validation classifier comparison:")
    for c in comparisons:
        logger.info("  %-38s | Top-1=%.4f | Macro-F1=%.4f", c["label"], c["val_top1_acc"], c["val_macro_f1"])
    logger.info(
        "Tuned open-set threshold (mode=%s): min_sim=%.3f, min_margin=%.3f | val TAR=%.4f, val FAR=%.4f, val FRR=%.4f",
        scoring_mode,
        threshold_payload["min_similarity"],
        threshold_payload["min_margin"],
        threshold_payload["val_tar"],
        threshold_payload["val_far"],
        threshold_payload["val_frr"],
    )


if __name__ == "__main__":
    main()
