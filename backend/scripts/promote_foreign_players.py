"""Enrol qualifying foreign cricketers (>= 8 usable faces) from omkar_faces and add held-out avirat unknowns."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

import cv2
import imagehash
import numpy as np
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import ARTIFACTS_DIR, DATA_DIR
from app.core.logging import get_logger
from app.ml.model_adapter import InsightFaceAdapter
from app.services.image_validator import ImageValidationError, validate_image_path
from scripts.dataset_config import (
    CORE_15_SLUGS,
    FOREIGN_PLAYER_COUNTRIES,
    SOURCE_PROVENANCE,
    normalize_player_slug,
    slug_to_display_name,
)

logger = get_logger("promote_foreign")

MIN_FOREIGN_USABLE = 8
EXTRA_UNKNOWN_AVIRAT_FOLDERS = [
    "Ajay Jadeja",
    "Ajit Agarkar",
    "Ambati Rayudu",
    "Amit Mishra",
    "Javagal Srinath",
    "Venkatesh Prasad",
    "Murali Vijay",
    "Manish Pandey",
    "Mayank Agarwal",
    "Karun Nair",
    "Wasim Jaffer",
    "Nayan Mongia",
    "Dinesh Mongia",
    "Deep Dasgupta",
    "Hemang Badani",
]


def main() -> None:
    manifest_path = DATA_DIR / "metadata" / "dataset_manifest.csv"
    class_names_path = DATA_DIR / "metadata" / "class_names.json"
    report_path = DATA_DIR / "metadata" / "dataset_report.json"

    with manifest_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    fieldnames = list(rows[0].keys())

    # 1. Count usable aligned crops per foreign player in data/processed/_unknown/
    foreign_counts = Counter()
    for r in rows:
        if (
            r["is_unknown_identity"] == "true"
            and r["source_dataset"] == "omkar_faces"
            and r["is_duplicate_copy"] == "false"
            and r["quality_status"] in {"usable", "usable_with_warnings"}
            and r["processed_path"]
        ):
            foreign_counts[r["player_slug"]] += 1

    promoted_foreign = {slug for slug, cnt in foreign_counts.items() if cnt >= MIN_FOREIGN_USABLE}
    logger.info(
        "Promoting %d foreign players (>= %d usable faces) out of %d in omkar_faces.",
        len(promoted_foreign),
        MIN_FOREIGN_USABLE,
        len(foreign_counts),
    )

    # Move promoted foreign crops from data/processed/_unknown/<slug> -> data/processed/<slug>
    for r in rows:
        slug = r["player_slug"]
        if r["is_unknown_identity"] == "true" and slug in promoted_foreign:
            r["is_unknown_identity"] = "false"
            if r["processed_path"]:
                src_crop = ROOT_DIR / r["processed_path"]
                dest_dir = DATA_DIR / "processed" / slug
                dest_dir.mkdir(parents=True, exist_ok=True)
                dest_crop = dest_dir / src_crop.name
                if src_crop.exists():
                    shutil.move(str(src_crop), str(dest_crop))
                r["processed_path"] = dest_crop.relative_to(ROOT_DIR).as_posix()

    for slug in promoted_foreign:
        old_dir = DATA_DIR / "processed" / "_unknown" / slug
        if old_dir.exists() and not any(old_dir.iterdir()):
            old_dir.rmdir()

    # 2. Extract 15 held-out non-enrolled avirat folders as additional unknown identities (skip if already in manifest)
    existing_paths = {r["image_path"] for r in rows}
    adapter = InsightFaceAdapter(pack_name="buffalo_l", det_size=640, det_thresh=0.35)
    prov = SOURCE_PROVENANCE["avirat"]
    unknown_proc_dir = DATA_DIR / "processed" / "_unknown"
    unknown_proc_dir.mkdir(parents=True, exist_ok=True)

    sha_seen = set()
    added_unknowns = 0
    for folder_name in EXTRA_UNKNOWN_AVIRAT_FOLDERS:
        folder = DATA_DIR / "raw" / "avirat" / "indian cricketer" / folder_name
        if not folder.is_dir():
            continue
        slug = normalize_player_slug(folder_name)
        phash_list = []
        for idx_f, f in enumerate(sorted(folder.iterdir())):
            if not f.is_file():
                continue
            rel = f.relative_to(ROOT_DIR).as_posix()
            if rel in existing_paths:
                continue
            row = {
                "image_path": rel,
                "processed_path": "",
                "player_slug": slug,
                "is_unknown_identity": "true",
                "source_dataset": "avirat",
                "source_url": prov["source_url"],
                "licence": prov["licence"],
                "dimensions": "",
                "format": f.suffix.lower().lstrip("."),
                "face_status": "",
                "quality_status": "",
                "warnings": "",
                "duplicate_group": f"unk_av_{slug}_{idx_f:03d}",
                "is_duplicate_copy": "false",
                "split": "",
            }
            try:
                vi = validate_image_path(f)
            except ImageValidationError as exc:
                row["face_status"] = "invalid_image"
                row["quality_status"] = f"rejected: {exc}"
                rows.append(row)
                continue

            row["format"] = vi.image_format
            row["dimensions"] = f"{vi.width}x{vi.height}"
            sha = hashlib.sha256(f.read_bytes()).hexdigest()
            if sha in sha_seen:
                row["face_status"] = "single_face"
                row["quality_status"] = "duplicate_excluded"
                row["is_duplicate_copy"] = "true"
                rows.append(row)
                continue
            sha_seen.add(sha)

            h, w = vi.bgr.shape[:2]
            bgr_det = vi.bgr if max(h, w) <= 960 else cv2.resize(vi.bgr, (int(w * 960 / max(h, w)), int(h * 960 / max(h, w))))
            faces = adapter.detect(bgr_det, max_faces=10, det_thresh=0.35)
            if len(faces) != 1:
                row["face_status"] = "no_face" if len(faces) == 0 else f"multi_face_flagged ({len(faces)})"
                row["quality_status"] = "unusable" if len(faces) == 0 else "manual_review"
                rows.append(row)
                continue

            face = faces[0]
            row["face_status"] = "single_face"
            row["warnings"] = " | ".join(face.quality.warnings)
            if face.quality.is_low_quality:
                row["quality_status"] = "low_quality"
                rows.append(row)
                continue

            ph = imagehash.phash(Image.fromarray(cv2.cvtColor(face.aligned_crop, cv2.COLOR_BGR2RGB)))
            if any((ph - prev) <= 6 for prev in phash_list):
                row["quality_status"] = "duplicate_excluded"
                row["is_duplicate_copy"] = "true"
                rows.append(row)
                continue
            phash_list.append(ph)

            row["quality_status"] = "usable_with_warnings" if face.quality.warnings else "usable"
            out_folder = unknown_proc_dir / slug
            out_folder.mkdir(parents=True, exist_ok=True)
            out_path = out_folder / f"avirat_{f.stem}_{sha[:8]}.png"
            cv2.imwrite(str(out_path), face.aligned_crop)
            row["processed_path"] = out_path.relative_to(ROOT_DIR).as_posix()
            added_unknowns += 1
            rows.append(row)

    logger.info("Added %d usable unknown faces from held-out avirat folders.", added_unknowns)

    # 3. Rebuild class_names.json for ALL enrolled players (49 Indian + 38 Foreign)
    usable_by_slug = Counter()
    unknown_by_slug = Counter()
    for r in rows:
        if r["is_duplicate_copy"] == "true" or r["quality_status"] not in {"usable", "usable_with_warnings"}:
            continue
        if not r["processed_path"]:
            continue
        if r["is_unknown_identity"] == "true":
            unknown_by_slug[r["player_slug"]] += 1
        else:
            usable_by_slug[r["player_slug"]] += 1

    enrolled_classes = []
    for slug in sorted(usable_by_slug.keys()):
        cnt = usable_by_slug[slug]
        is_foreign = slug in FOREIGN_PLAYER_COUNTRIES
        if (not is_foreign and cnt >= 15) or (is_foreign and cnt >= MIN_FOREIGN_USABLE):
            enrolled_classes.append(
                {
                    "slug": slug,
                    "name": slug_to_display_name(slug),
                    "country": FOREIGN_PLAYER_COUNTRIES.get(slug, "India"),
                    "usable_images": cnt,
                    "is_core_15": slug in CORE_15_SLUGS,
                }
            )

    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    cn_data = json.loads(class_names_path.read_text(encoding="utf-8"))
    cn_data["num_classes"] = len(enrolled_classes)
    cn_data["classes"] = enrolled_classes
    class_names_path.write_text(json.dumps(cn_data, indent=2), encoding="utf-8")

    if report_path.exists():
        rep = json.loads(report_path.read_text(encoding="utf-8"))
        rep["scope"] = "indian_and_international"
        rep["scanned_files_in_scope"] = len(rows)
        rep["enrolled_players_count"] = len(enrolled_classes)
        rep["total_usable_indian_images"] = sum(c["usable_images"] for c in enrolled_classes if c["country"] == "India")
        rep["total_usable_international_images"] = sum(c["usable_images"] for c in enrolled_classes if c["country"] != "India")
        rep["unknown_identities_count"] = len(unknown_by_slug)
        rep["unknown_usable_images"] = sum(unknown_by_slug.values())
        rep["enrolled_players"] = enrolled_classes
        rep["unknown_identities"] = [
            {"slug": k, "name": slug_to_display_name(k), "usable_images": v}
            for k, v in sorted(unknown_by_slug.items())
        ]
        report_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")

    logger.info(
        "Updated roster: %d total enrolled (%d India + %d Foreign), %d unknown identities (%d faces)",
        len(enrolled_classes),
        sum(1 for c in enrolled_classes if c["country"] == "India"),
        sum(1 for c in enrolled_classes if c["country"] != "India"),
        len(unknown_by_slug),
        sum(unknown_by_slug.values()),
    )


if __name__ == "__main__":
    main()
