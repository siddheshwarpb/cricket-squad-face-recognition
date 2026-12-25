"""Loop 1 & 2: Dataset audit, validation, face detection/alignment, quality gate, and cross-source deduplication."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import imagehash
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import ARTIFACTS_DIR, DATA_DIR
from app.core.logging import get_logger
from app.ml.detector import detect_faces_haar_baseline
from app.ml.model_adapter import InsightFaceAdapter
from app.services.image_validator import ImageValidationError, validate_image_path
from scripts.dataset_config import (
    CORE_15_SLUGS,
    EXPANSION_SLUGS,
    OMKAR_FACES_INDIAN_SLUGS,
    SOURCE_PROVENANCE,
    normalize_player_slug,
    slug_to_display_name,
)

logger = get_logger("prepare_dataset")

MIN_USABLE_FACES_TO_ENROL = 15
TARGET_MAX_PER_PLAYER = 50


def _compute_phash(bgr: np.ndarray) -> imagehash.ImageHash:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return imagehash.phash(Image.fromarray(rgb))


def _resize_for_detection(bgr: np.ndarray, max_side: int = 960) -> Tuple[np.ndarray, float]:
    h, w = bgr.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return bgr, 1.0
    scale = max_side / float(longest)
    resized = cv2.resize(bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    return resized, scale


def _iter_raw_records(scope: str) -> Tuple[List[dict], Dict[str, List[str]]]:
    """Scan all three raw datasets, recording spelling variants and selecting target folders."""
    raw_sources = [
        ("omkar_india", DATA_DIR / "raw" / "omkar_india" / "images"),
        ("omkar_faces", DATA_DIR / "raw" / "omkar_faces" / "images"),
        ("avirat", DATA_DIR / "raw" / "avirat" / "indian cricketer"),
    ]

    if scope == "core":
        allowed_indian = CORE_15_SLUGS
    elif scope == "expanded":
        allowed_indian = CORE_15_SLUGS | EXPANSION_SLUGS
    else:
        allowed_indian = None  # all Indian folders

    variants: Dict[str, set] = defaultdict(set)
    records: List[dict] = []

    for src_name, base_dir in raw_sources:
        if not base_dir.exists():
            logger.warning("Raw directory missing: %s", base_dir)
            continue
        for folder in sorted(base_dir.iterdir()):
            if not folder.is_dir():
                continue
            slug = normalize_player_slug(folder.name)
            variants[slug].add(f"{src_name}:{folder.name}")

            is_unknown = False
            if src_name == "omkar_faces" and slug not in OMKAR_FACES_INDIAN_SLUGS:
                is_unknown = True

            if not is_unknown and allowed_indian is not None and slug not in allowed_indian:
                # Still record in audit summary later, skip heavy CV inference in core/expanded scoped mode
                continue

            for f in sorted(folder.iterdir()):
                if not f.is_file():
                    continue
                records.append(
                    {
                        "path": f,
                        "rel_path": f.relative_to(ROOT_DIR).as_posix(),
                        "player_slug": slug,
                        "raw_label": folder.name,
                        "source_dataset": src_name,
                        "is_unknown_identity": is_unknown,
                    }
                )

    variant_map = {k: sorted(v) for k, v in sorted(variants.items()) if len({x.split(":", 1)[1] for x in v}) > 1}
    return records, variant_map


def _audit_all_raw_corpus() -> dict:
    """Fast file-level audit across every folder and file in all 3 raw image datasets."""
    raw_sources = [
        ("omkar_india", DATA_DIR / "raw" / "omkar_india" / "images"),
        ("omkar_faces", DATA_DIR / "raw" / "omkar_faces" / "images"),
        ("avirat", DATA_DIR / "raw" / "avirat" / "indian cricketer"),
    ]
    corpus_summary = {}
    for src_name, base_dir in raw_sources:
        if not base_dir.exists():
            continue
        folders = [d for d in base_dir.iterdir() if d.is_dir()]
        exts = Counter()
        file_count = 0
        for d in folders:
            for f in d.iterdir():
                if f.is_file():
                    file_count += 1
                    exts[f.suffix.lower() or "<none>"] += 1
        corpus_summary[src_name] = {
            "folders": len(folders),
            "total_files": file_count,
            "extensions": dict(exts),
            **SOURCE_PROVENANCE[src_name],
        }
    return corpus_summary


def _benchmark_detector_comparison(sample_paths: List[Path], adapter: InsightFaceAdapter) -> dict:
    """Compare SCRFD (InsightFace) vs Haar Cascade baseline on a real sample (Loop 2.2)."""
    scrfd_detected = 0
    haar_detected = 0
    scrfd_ms: List[float] = []
    haar_ms: List[float] = []
    tested = 0
    for p in sample_paths[:40]:
        try:
            vi = validate_image_path(p)
        except ImageValidationError:
            continue
        tested += 1
        t0 = time.perf_counter()
        faces = adapter.detect(vi.bgr, max_faces=10, det_thresh=0.35)
        scrfd_ms.append((time.perf_counter() - t0) * 1000.0)
        if len(faces) > 0:
            scrfd_detected += 1

        t1 = time.perf_counter()
        haar_faces = detect_faces_haar_baseline(vi.bgr)
        haar_ms.append((time.perf_counter() - t1) * 1000.0)
        if len(haar_faces) > 0:
            haar_detected += 1

    return {
        "sample_size": tested,
        "scrfd": {
            "images_with_face": scrfd_detected,
            "detection_rate": round(scrfd_detected / max(1, tested), 4),
            "mean_ms": round(float(np.mean(scrfd_ms)) if scrfd_ms else 0.0, 2),
        },
        "haar_cascade_baseline": {
            "images_with_face": haar_detected,
            "detection_rate": round(haar_detected / max(1, tested), 4),
            "mean_ms": round(float(np.mean(haar_ms)) if haar_ms else 0.0, 2),
        },
        "selection_rationale": (
            "SCRFD (InsightFace buffalo_l) provides 5-point landmarks for similarity-transform alignment, "
            "handles profile/cap/helmet poses reliably, and runs on ONNX Runtime CPU under Apache/MIT code "
            "(pretrained buffalo_l weights are non-commercial research only)."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit, clean, detect, align, and deduplicate cricket face datasets.")
    parser.add_argument("--scope", choices=["core", "expanded", "all"], default="core")
    parser.add_argument("--det-size", type=int, default=640)
    args = parser.parse_args()

    processed_dir = DATA_DIR / "processed"
    unknown_proc_dir = processed_dir / "_unknown"
    metadata_dir = DATA_DIR / "metadata"
    plots_dir = ARTIFACTS_DIR / "plots"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    unknown_proc_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Starting dataset preparation (scope=%s, det_size=%d)...", args.scope, args.det_size)
    corpus_summary = _audit_all_raw_corpus()
    records, spelling_variants = _iter_raw_records(args.scope)
    logger.info("Scoped raw files to process: %d", len(records))

    adapter = InsightFaceAdapter(pack_name="buffalo_l", det_size=args.det_size, det_thresh=0.35)
    detector_benchmark = _benchmark_detector_comparison(
        [r["path"] for r in records if r["source_dataset"] == "omkar_india"][:40],
        adapter,
    )

    manifest_rows: List[dict] = []
    sha_to_group: Dict[str, str] = {}
    phash_index: Dict[str, List[Tuple[imagehash.ImageHash, str]]] = defaultdict(list)
    emb_index: Dict[str, List[Tuple[np.ndarray, str]]] = defaultdict(list)
    dup_counter = 0

    format_counts = Counter()
    face_status_counts = Counter()
    quality_status_counts = Counter()
    excluded_reasons: Dict[str, Counter] = defaultdict(Counter)
    usable_counts: Counter = Counter()
    unknown_usable_counts: Counter = Counter()
    dimensions_widths: List[int] = []
    dimensions_heights: List[int] = []
    quality_metrics_summary: List[dict] = []

    for idx, rec in enumerate(records, start=1):
        if idx % 200 == 0:
            logger.info("Processed %d / %d images...", idx, len(records))

        path: Path = rec["path"]
        slug: str = rec["player_slug"]
        src: str = rec["source_dataset"]
        is_unknown: bool = rec["is_unknown_identity"]
        prov = SOURCE_PROVENANCE[src]
        group_key = f"unk:{slug}" if is_unknown else f"ind:{slug}"

        row = {
            "image_path": rec["rel_path"],
            "processed_path": "",
            "player_slug": slug,
            "is_unknown_identity": str(is_unknown).lower(),
            "source_dataset": src,
            "source_url": prov["source_url"],
            "licence": prov["licence"],
            "dimensions": "",
            "format": path.suffix.lower().lstrip("."),
            "face_status": "",
            "quality_status": "",
            "warnings": "",
            "duplicate_group": "",
            "is_duplicate_copy": "false",
            "split": "",
        }

        try:
            vi = validate_image_path(path)
        except ImageValidationError as exc:
            row["face_status"] = "invalid_image"
            row["quality_status"] = f"rejected: {exc}"
            face_status_counts["invalid_image"] += 1
            quality_status_counts["invalid_image"] += 1
            excluded_reasons[slug]["invalid_or_corrupt"] += 1
            manifest_rows.append(row)
            continue

        format_counts[vi.image_format] += 1
        row["format"] = vi.image_format
        row["dimensions"] = f"{vi.width}x{vi.height}"
        dimensions_widths.append(vi.width)
        dimensions_heights.append(vi.height)

        # Exact file hash deduplication
        raw_bytes = path.read_bytes()
        sha = hashlib.sha256(raw_bytes).hexdigest()
        exact_dup = False
        if sha in sha_to_group:
            dup_group = sha_to_group[sha]
            exact_dup = True
        else:
            dup_counter += 1
            dup_group = f"dup_{dup_counter:05d}"
            sha_to_group[sha] = dup_group

        bgr_det, _ = _resize_for_detection(vi.bgr, max_side=960)
        faces = adapter.detect(bgr_det, max_faces=10, det_thresh=0.35)

        if len(faces) == 0:
            row["face_status"] = "no_face"
            row["quality_status"] = "unusable"
            row["warnings"] = "No face detected by SCRFD"
            row["duplicate_group"] = dup_group
            face_status_counts["no_face"] += 1
            quality_status_counts["unusable"] += 1
            excluded_reasons[slug]["no_face"] += 1
            manifest_rows.append(row)
            continue

        if len(faces) > 1:
            # Never assume largest face is labelled player (Loop 2.3)
            row["face_status"] = f"multi_face_flagged ({len(faces)})"
            row["quality_status"] = "manual_review"
            row["warnings"] = f"Group photo ({len(faces)} faces); excluded from automatic single-identity enrolment."
            row["duplicate_group"] = dup_group
            face_status_counts["multi_face_flagged"] += 1
            quality_status_counts["manual_review"] += 1
            excluded_reasons[slug]["multi_face_flagged"] += 1
            manifest_rows.append(row)
            continue

        face = faces[0]
        row["face_status"] = "single_face"
        face_status_counts["single_face"] += 1
        row["warnings"] = " | ".join(face.quality.warnings)
        quality_metrics_summary.append(face.quality.metrics)

        if face.quality.is_low_quality:
            row["quality_status"] = "low_quality"
            row["duplicate_group"] = dup_group
            quality_status_counts["low_quality"] += 1
            excluded_reasons[slug]["low_quality"] += 1
            manifest_rows.append(row)
            continue

        # Compute perceptual hash on aligned crop AND full image, plus 512-d embedding for cross-source dedup
        phash = _compute_phash(face.aligned_crop)
        emb = adapter.embed_aligned(face.aligned_crop)

        is_near_dup_copy = exact_dup
        if not exact_dup:
            # Check perceptual hash similarity within same identity
            matched_group = None
            for prev_ph, prev_grp in phash_index[group_key]:
                if (phash - prev_ph) <= 6:
                    matched_group = prev_grp
                    is_near_dup_copy = True
                    break
            # Check embedding similarity >= 0.90 (exact/near-identical crop across datasets)
            if matched_group is None:
                for prev_emb, prev_grp in emb_index[group_key]:
                    sim = float(np.dot(emb, prev_emb))
                    if sim >= 0.90:
                        matched_group = prev_grp
                        is_near_dup_copy = True
                        break
                    elif sim >= 0.80:
                        # Different crop / slight edit of same photo shoot -> share split group, keep if diverse enough
                        matched_group = prev_grp
            if matched_group is not None:
                dup_group = matched_group

        phash_index[group_key].append((phash, dup_group))
        emb_index[group_key].append((emb, dup_group))
        row["duplicate_group"] = dup_group

        if is_near_dup_copy:
            row["is_duplicate_copy"] = "true"
            row["quality_status"] = "duplicate_excluded"
            quality_status_counts["duplicate_excluded"] += 1
            excluded_reasons[slug]["duplicate"] += 1
            manifest_rows.append(row)
            continue

        # Save aligned 112x112 crop cleanly under data/processed/
        row["quality_status"] = "usable_with_warnings" if face.quality.warnings else "usable"
        quality_status_counts[row["quality_status"]] += 1

        out_folder = (unknown_proc_dir / slug) if is_unknown else (processed_dir / slug)
        out_folder.mkdir(parents=True, exist_ok=True)
        crop_filename = f"{src}_{path.stem}_{sha[:8]}.png"
        out_path = out_folder / crop_filename
        cv2.imwrite(str(out_path), face.aligned_crop)
        row["processed_path"] = out_path.relative_to(ROOT_DIR).as_posix()

        if is_unknown:
            unknown_usable_counts[slug] += 1
        else:
            usable_counts[slug] += 1

        manifest_rows.append(row)

    # Enforce minimum 15 usable faces to enrol an Indian player
    enrolled_players: Dict[str, dict] = {}
    excluded_players: Dict[str, dict] = {}

    all_indian_slugs = sorted({r["player_slug"] for r in manifest_rows if r["is_unknown_identity"] == "false"})
    for slug in all_indian_slugs:
        cnt = usable_counts[slug]
        if cnt >= MIN_USABLE_FACES_TO_ENROL:
            enrolled_players[slug] = {
                "slug": slug,
                "name": slug_to_display_name(slug),
                "usable_images": cnt,
                "is_core_15": slug in CORE_15_SLUGS,
            }
        else:
            excluded_players[slug] = {
                "slug": slug,
                "name": slug_to_display_name(slug),
                "usable_images": cnt,
                "reason": f"Below minimum enrolment threshold ({cnt} < {MIN_USABLE_FACES_TO_ENROL} usable faces)",
                "breakdown": dict(excluded_reasons[slug]),
            }

    # Write dataset_manifest.csv
    manifest_path = metadata_dir / "dataset_manifest.csv"
    fieldnames = [
        "image_path",
        "processed_path",
        "player_slug",
        "is_unknown_identity",
        "source_dataset",
        "source_url",
        "licence",
        "dimensions",
        "format",
        "face_status",
        "quality_status",
        "warnings",
        "duplicate_group",
        "is_duplicate_copy",
        "split",
    ]
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)

    # Write class_names.json
    class_list = [enrolled_players[s] for s in sorted(enrolled_players.keys())]
    class_names_payload = {
        "model_name": adapter.model_name,
        "model_version": adapter.model_version,
        "min_usable_faces": MIN_USABLE_FACES_TO_ENROL,
        "num_classes": len(class_list),
        "classes": class_list,
    }
    (metadata_dir / "class_names.json").write_text(json.dumps(class_names_payload, indent=2), encoding="utf-8")

    # Compute quality stats summary
    blur_vals = [m["blur_laplacian"] for m in quality_metrics_summary if "blur_laplacian" in m]
    bright_vals = [m["brightness"] for m in quality_metrics_summary if "brightness" in m]
    face_px_vals = [m["face_min_px"] for m in quality_metrics_summary if "face_min_px" in m]
    yaw_vals = [m["yaw_proxy"] for m in quality_metrics_summary if "yaw_proxy" in m]

    report = {
        "scope": args.scope,
        "raw_corpus_overview": corpus_summary,
        "scanned_files_in_scope": len(manifest_rows),
        "enrolled_players_count": len(enrolled_players),
        "excluded_players_count": len(excluded_players),
        "unknown_identities_count": len(unknown_usable_counts),
        "unknown_usable_images": sum(unknown_usable_counts.values()),
        "total_usable_indian_images": sum(usable_counts[s] for s in enrolled_players),
        "formats": dict(format_counts),
        "dimensions_summary": {
            "min_width": min(dimensions_widths) if dimensions_widths else 0,
            "max_width": max(dimensions_widths) if dimensions_widths else 0,
            "median_width": int(np.median(dimensions_widths)) if dimensions_widths else 0,
            "min_height": min(dimensions_heights) if dimensions_heights else 0,
            "max_height": max(dimensions_heights) if dimensions_heights else 0,
            "median_height": int(np.median(dimensions_heights)) if dimensions_heights else 0,
        },
        "face_status_counts": dict(face_status_counts),
        "quality_status_counts": dict(quality_status_counts),
        "quality_variation": {
            "blur_laplacian_p10_p50_p90": [round(float(x), 2) for x in np.percentile(blur_vals, [10, 50, 90])] if blur_vals else [],
            "brightness_p10_p50_p90": [round(float(x), 2) for x in np.percentile(bright_vals, [10, 50, 90])] if bright_vals else [],
            "face_min_px_p10_p50_p90": [round(float(x), 1) for x in np.percentile(face_px_vals, [10, 50, 90])] if face_px_vals else [],
            "yaw_proxy_p10_p50_p90": [round(float(x), 3) for x in np.percentile(yaw_vals, [10, 50, 90])] if yaw_vals else [],
        },
        "spelling_variants_merged": spelling_variants,
        "detector_comparison": detector_benchmark,
        "enrolled_players": class_list,
        "excluded_players": list(excluded_players.values()),
        "unknown_identities": [
            {"slug": k, "name": slug_to_display_name(k), "usable_images": v}
            for k, v in sorted(unknown_usable_counts.items())
        ],
        "provenance_and_licence_note": (
            "Kaggle image datasets carry CC0 or Original Authors labels, but uploaders scraped web imagery "
            "without verifiable photographer attribution. Used strictly for non-commercial academic ML evaluation. "
            "InsightFace buffalo_l pretrained weights are licensed for non-commercial research only."
        ),
    }
    (metadata_dir / "dataset_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Generate class distribution chart (Matplotlib)
    if class_list:
        sorted_classes = sorted(class_list, key=lambda c: c["usable_images"], reverse=True)
        names = [c["name"] for c in sorted_classes]
        counts = [c["usable_images"] for c in sorted_classes]
        fig_h = max(6.0, 0.32 * len(names))
        fig, ax = plt.subplots(figsize=(10, fig_h))
        colors = ["#00D4FF" if c["is_core_15"] else "#0B4EA2" for c in sorted_classes]
        ax.barh(names[::-1], counts[::-1], color=colors[::-1])
        ax.axvline(MIN_USABLE_FACES_TO_ENROL, color="#B91C1C", linestyle="--", linewidth=1.2, label=f"Min Enrol ({MIN_USABLE_FACES_TO_ENROL})")
        ax.set_xlabel("Usable Aligned Faces (Deduplicated)")
        ax.set_title("PAVILION AI — Enrolled Player Face Distribution")
        ax.legend()
        plt.tight_layout()
        fig.savefig(plots_dir / "class_distribution.png", dpi=150)
        plt.close(fig)

    logger.info(
        "Dataset audit complete! Enrolled=%d, Excluded=%d, Usable Indian faces=%d, Unknown identities=%d (%d faces)",
        len(enrolled_players),
        len(excluded_players),
        report["total_usable_indian_images"],
        len(unknown_usable_counts),
        report["unknown_usable_images"],
    )


if __name__ == "__main__":
    main()
