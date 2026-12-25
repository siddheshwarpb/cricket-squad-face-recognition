"""Loop 5: Independent test & open-set evaluation, latency benchmarking, and Matplotlib/Seaborn plots."""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

ROOT_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import ARTIFACTS_DIR, DATA_DIR, get_settings
from app.core.logging import get_logger
from app.ml.classifier import OpenSetFaceClassifier
from app.ml.model_adapter import InsightFaceAdapter

logger = get_logger("evaluate_model")


def _benchmark_latency(adapter: InsightFaceAdapter, classifier: OpenSetFaceClassifier) -> dict:
    """Benchmark detection, alignment+embedding, and FAISS matching on real test images (Loop 12)."""
    samples = sorted((DATA_DIR / "samples").glob("*"))[:15]
    if not samples:
        return {}

    # Warm-up pass
    first_img = cv2.imread(str(samples[0]))
    if first_img is not None:
        faces = adapter.detect(first_img, max_faces=10, det_thresh=0.35)
        if faces:
            emb = adapter.embed_aligned(faces[0].aligned_crop)
            classifier.predict(emb)

    det_times, emb_times, match_times, total_times = [], [], [], []
    for p in samples:
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        t0 = time.perf_counter()
        faces = adapter.detect(bgr, max_faces=10, det_thresh=0.35)
        t1 = time.perf_counter()
        if len(faces) != 1:
            continue
        emb = adapter.embed_aligned(faces[0].aligned_crop)
        t2 = time.perf_counter()
        classifier.predict(emb)
        t3 = time.perf_counter()

        det_times.append((t1 - t0) * 1000.0)
        emb_times.append((t2 - t1) * 1000.0)
        match_times.append((t3 - t2) * 1000.0)
        total_times.append((t3 - t0) * 1000.0)

    return {
        "samples_measured": len(total_times),
        "det_size": adapter._det_size[0],
        "detection_ms_mean": round(float(np.mean(det_times)), 2) if det_times else 0.0,
        "embedding_ms_mean": round(float(np.mean(emb_times)), 2) if emb_times else 0.0,
        "matching_ms_mean": round(float(np.mean(match_times)), 2) if match_times else 0.0,
        "total_ms_mean": round(float(np.mean(total_times)), 2) if total_times else 0.0,
        "total_ms_p95": round(float(np.percentile(total_times, 95)), 2) if total_times else 0.0,
        "target_under_500ms": bool(total_times and float(np.mean(total_times)) < 500.0),
    }


def main() -> None:
    settings = get_settings()
    plots_dir = ARTIFACTS_DIR / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    npz = np.load(ARTIFACTS_DIR / "split_embeddings.npz", allow_pickle=False)
    X_test = npz["X_test"]
    y_test = npz["y_test"]
    X_test_unk = npz["X_test_unk"]

    class_names_data = json.loads((DATA_DIR / "metadata" / "class_names.json").read_text(encoding="utf-8"))
    slug_to_name = {c["slug"]: c["name"] for c in class_names_data["classes"]}

    adapter = InsightFaceAdapter(pack_name=settings.insightface_model, det_size=settings.det_size)
    classifier = OpenSetFaceClassifier(ARTIFACTS_DIR)
    classifier.load(adapter=adapter, class_name_map=slug_to_name)
    class_slugs = classifier.class_slugs
    display_names = [slug_to_name.get(s, s) for s in class_slugs]

    # 1. Closed-set predictions + Open-set predictions on held-out TEST set
    closed_preds = []
    closed_top3_hits = 0
    open_preds = []  # -1 means rejected as unknown
    test_top_sims = []
    test_margins = []
    test_cal_probs = []
    test_correct_known = []

    for i, emb in enumerate(X_test):
        ranked = classifier._score_per_player(emb)
        pred_idx = class_slugs.index(ranked[0][0])
        top3_idxs = [class_slugs.index(s) for s, _ in ranked[:3]]
        closed_preds.append(pred_idx)
        if int(y_test[i]) in top3_idxs:
            closed_top3_hits += 1

        res = classifier.predict(emb)
        test_top_sims.append(res.similarity)
        test_margins.append(res.margin)
        if res.status == "identified" and res.player_slug is not None:
            open_preds.append(class_slugs.index(res.player_slug))
        else:
            open_preds.append(-1)

        cal_p = classifier._calibrated_confidence(res.similarity, res.margin)
        test_cal_probs.append((cal_p or 0.0) / 100.0)
        test_correct_known.append(1 if pred_idx == int(y_test[i]) else 0)

    closed_preds_arr = np.array(closed_preds)
    top1_acc = float(accuracy_score(y_test, closed_preds_arr))
    top3_acc = float(closed_top3_hits / len(y_test))
    prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(y_test, closed_preds_arr, average="macro", zero_division=0)
    prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(y_test, closed_preds_arr, average="weighted", zero_division=0)

    cls_report = classification_report(
        y_test,
        closed_preds_arr,
        labels=list(range(len(class_slugs))),
        target_names=display_names,
        output_dict=True,
        zero_division=0,
    )
    per_player_metrics = [
        {
            "slug": class_slugs[i],
            "name": display_names[i],
            "precision": round(float(cls_report[display_names[i]]["precision"]), 4),
            "recall": round(float(cls_report[display_names[i]]["recall"]), 4),
            "f1": round(float(cls_report[display_names[i]]["f1-score"]), 4),
            "support": int(cls_report[display_names[i]]["support"]),
        }
        for i in range(len(class_slugs))
    ]

    cm = confusion_matrix(y_test, closed_preds_arr, labels=list(range(len(class_slugs))))
    confused_pairs = []
    for r in range(len(class_slugs)):
        for c in range(len(class_slugs)):
            if r != c and cm[r, c] > 0:
                confused_pairs.append(
                    {
                        "actual_slug": class_slugs[r],
                        "actual_name": display_names[r],
                        "predicted_slug": class_slugs[c],
                        "predicted_name": display_names[c],
                        "count": int(cm[r, c]),
                    }
                )
    confused_pairs.sort(key=lambda x: -x["count"])

    # 2. Open-set evaluation on held-out TEST_UNKNOWN identities
    unk_top_sims = []
    unk_margins = []
    unk_cal_probs = []
    unk_false_accepts = 0
    for emb in X_test_unk:
        res = classifier.predict(emb)
        unk_top_sims.append(res.similarity)
        unk_margins.append(res.margin)
        cal_p = classifier._calibrated_confidence(res.similarity, res.margin)
        unk_cal_probs.append((cal_p or 0.0) / 100.0)
        if res.status == "identified":
            unk_false_accepts += 1

    open_preds_arr = np.array(open_preds)
    tar = float(((open_preds_arr == y_test) & (open_preds_arr != -1)).sum() / len(y_test))
    frr = float((open_preds_arr == -1).sum() / len(y_test))
    far = float(unk_false_accepts / len(X_test_unk))
    tnr = 1.0 - far
    open_set_acc = float(
        (((open_preds_arr == y_test).sum()) + (len(X_test_unk) - unk_false_accepts))
        / (len(y_test) + len(X_test_unk))
    )

    auroc_labels = np.concatenate([np.ones(len(test_top_sims)), np.zeros(len(unk_top_sims))])
    auroc_scores = np.concatenate([np.array(test_top_sims), np.array(unk_top_sims)])
    open_set_auroc = float(roc_auc_score(auroc_labels, auroc_scores))

    brier_labels = np.concatenate([np.array(test_correct_known), np.zeros(len(unk_cal_probs), dtype=int)])
    brier_probs = np.concatenate([np.array(test_cal_probs), np.array(unk_cal_probs)])
    brier = float(brier_score_loss(brier_labels, brier_probs))

    # 3. Same-player vs different-player similarity histogram data
    same_sims = [float(s) for s, ok in zip(test_top_sims, test_correct_known) if ok == 1]
    diff_sims = [float(s) for s in unk_top_sims]
    bins = np.linspace(0.0, 1.0, 21)
    same_hist, _ = np.histogram(same_sims, bins=bins)
    diff_hist, _ = np.histogram(diff_sims, bins=bins)
    sim_dist_bins = [
        {
            "bin_label": f"{bins[i]:.2f}-{bins[i+1]:.2f}",
            "bin_mid": round(float(0.5 * (bins[i] + bins[i + 1])), 3),
            "same_player": int(same_hist[i]),
            "different_player": int(diff_hist[i]),
        }
        for i in range(len(bins) - 1)
    ]

    # 4. Latency benchmark
    latency = _benchmark_latency(adapter, classifier)

    # 5. Offline Matplotlib / Seaborn evaluation charts
    # 5a. Confusion matrix
    fig_dim = max(8, 0.45 * len(class_slugs))
    fig, ax = plt.subplots(figsize=(fig_dim, fig_dim * 0.85))
    sns.heatmap(
        cm,
        annot=len(class_slugs) <= 20,
        fmt="d",
        cmap="Blues",
        xticklabels=display_names,
        yticklabels=display_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted Player")
    ax.set_ylabel("Actual Player")
    ax.set_title("PAVILION AI — Held-Out Test Confusion Matrix")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()
    fig.savefig(plots_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # 5b. Similarity distribution (same vs unknown/different)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(same_sims, bins=20, alpha=0.65, color="#00D4FF", label="Same Player (Test Known)", density=True)
    ax.hist(diff_sims, bins=20, alpha=0.65, color="#B91C1C", label="Different Person (Test Unknown)", density=True)
    ax.axvline(classifier.min_similarity, color="#FFD166", linestyle="--", linewidth=2, label=f"Tuned Threshold ({classifier.min_similarity:.2f})")
    ax.set_xlabel("Cosine Similarity Score")
    ax.set_ylabel("Density")
    ax.set_title("Same-Player vs Unknown Cosine Similarity Distribution")
    ax.legend()
    plt.tight_layout()
    fig.savefig(plots_dir / "similarity_distributions.png", dpi=150)
    plt.close(fig)

    # 5c. Threshold curve (FAR vs FRR)
    curve = classifier.threshold_cfg.get("threshold_curve", [])
    if curve:
        th_x = [c["threshold"] for c in curve]
        far_y = [c["far"] for c in curve]
        frr_y = [c["frr"] for c in curve]
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(th_x, far_y, color="#B91C1C", marker="o", markersize=4, label="False Acceptance Rate (FAR)")
        ax.plot(th_x, frr_y, color="#00D4FF", marker="s", markersize=4, label="False Rejection Rate (FRR)")
        ax.axvline(classifier.min_similarity, color="#FFD166", linestyle="--", linewidth=2, label=f"Operating Threshold ({classifier.min_similarity:.2f})")
        ax.set_xlabel("Cosine Similarity Threshold")
        ax.set_ylabel("Rate")
        ax.set_title("Open-Set Threshold Trade-Off (Validation Sweep)")
        ax.legend()
        ax.grid(alpha=0.25)
        plt.tight_layout()
        fig.savefig(plots_dir / "threshold_curve.png", dpi=150)
        plt.close(fig)

    # 5d. Model comparison bar chart
    comp_list = classifier.threshold_cfg.get("classifier_comparisons_val", [])
    if comp_list:
        fig, ax = plt.subplots(figsize=(9, 4.5))
        labels = [c["label"] for c in comp_list]
        top1s = [c["val_top1_acc"] * 100 for c in comp_list]
        f1s = [c["val_macro_f1"] * 100 for c in comp_list]
        x = np.arange(len(labels))
        w = 0.35
        ax.bar(x - w / 2, top1s, w, label="Val Top-1 Acc (%)", color="#0B4EA2")
        ax.bar(x + w / 2, f1s, w, label="Val Macro-F1 (%)", color="#00D4FF")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=8)
        ax.set_ylim(0, 105)
        ax.set_ylabel("Percentage (%)")
        ax.set_title("Classifier Comparison on Leakage-Safe Validation Split")
        ax.legend()
        plt.tight_layout()
        fig.savefig(plots_dir / "model_comparison.png", dpi=150)
        plt.close(fig)

    summary = {
        "model_version": adapter.model_version,
        "scoring_mode": classifier.scoring_mode,
        "test_counts": {
            "known_images": int(len(y_test)),
            "unknown_images": int(len(X_test_unk)),
            "classes": len(class_slugs),
        },
        "closed_set_metrics": {
            "top1_accuracy": round(top1_acc, 4),
            "top3_accuracy": round(top3_acc, 4),
            "macro_precision": round(float(prec_m), 4),
            "macro_recall": round(float(rec_m), 4),
            "macro_f1": round(float(f1_m), 4),
            "weighted_f1": round(float(f1_w), 4),
        },
        "open_set_metrics": {
            "min_similarity": classifier.min_similarity,
            "min_margin": classifier.min_margin,
            "true_acceptance_rate": round(tar, 4),
            "false_rejection_rate": round(frr, 4),
            "false_acceptance_rate": round(far, 4),
            "unknown_rejection_rate": round(tnr, 4),
            "open_set_accuracy": round(open_set_acc, 4),
            "unknown_detection_auroc": round(open_set_auroc, 4),
            "calibration_brier_score": round(brier, 4),
        },
        "per_player_metrics": per_player_metrics,
        "confusion_matrix": {
            "labels": display_names,
            "slugs": class_slugs,
            "matrix": cm.tolist(),
        },
        "most_confused_pairs": confused_pairs[:15],
        "similarity_distributions": sim_dist_bins,
        "threshold_curve": curve,
        "classifier_comparisons_val": comp_list,
        "latency_benchmark": latency,
    }
    (ARTIFACTS_DIR / "evaluation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    logger.info(
        "TEST Closed-Set: Top-1=%.4f Top-3=%.4f Macro-F1=%.4f | Open-Set: TAR=%.4f FAR=%.4f FRR=%.4f AUROC=%.4f",
        top1_acc,
        top3_acc,
        f1_m,
        tar,
        far,
        frr,
        open_set_auroc,
    )
    if latency:
        logger.info("Latency (single-face): %s", latency)


if __name__ == "__main__":
    main()
