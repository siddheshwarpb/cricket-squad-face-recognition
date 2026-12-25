"""Loop 5.1: Leakage-safe grouped splits (train/validation/test) and identity-disjoint unknown splits."""

from __future__ import annotations

import csv
import json
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

ROOT_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import DATA_DIR
from app.core.logging import get_logger

logger = get_logger("create_splits")
RANDOM_SEED = 42


def _split_groups_for_player(
    groups: List[List[dict]],
    rng: random.Random,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> Dict[str, List[dict]]:
    """Split a player's duplicate-groups into train/validation/test without splitting any group."""
    shuffled = list(groups)
    rng.shuffle(shuffled)
    total_imgs = sum(len(g) for g in shuffled)

    # Sort larger groups slightly first or greedy assign to hit ~70/15/15 while guaranteeing >=1 (>=2 for >=12 imgs) in val & test
    min_each = 2 if total_imgs >= 12 else 1
    target_val = max(min_each, round(total_imgs * val_ratio))
    target_test = max(min_each, round(total_imgs * val_ratio))
    min_train_keep = max(5, int(total_imgs * 0.55))

    val_rows: List[dict] = []
    test_rows: List[dict] = []
    train_rows: List[dict] = []

    # Reserve val and test first from smaller groups if available so train keeps bulk
    by_size = sorted(shuffled, key=len)
    remaining: List[List[dict]] = []
    for g in by_size:
        if len(test_rows) < target_test and (total_imgs - len(test_rows) - len(g)) >= min_train_keep:
            test_rows.extend(g)
        elif len(val_rows) < target_val and (total_imgs - len(test_rows) - len(val_rows) - len(g)) >= min_train_keep:
            val_rows.extend(g)
        else:
            remaining.append(g)

    for g in remaining:
        train_rows.extend(g)

    # Safety fallback if a class had few large groups
    if not val_rows and len(train_rows) > 4:
        val_rows.append(train_rows.pop())
    if not test_rows and len(train_rows) > 4:
        test_rows.append(train_rows.pop())

    return {"train": train_rows, "validation": val_rows, "test": test_rows}


def main() -> None:
    rng = random.Random(RANDOM_SEED)
    manifest_path = DATA_DIR / "metadata" / "dataset_manifest.csv"
    class_names_path = DATA_DIR / "metadata" / "class_names.json"

    if not manifest_path.exists() or not class_names_path.exists():
        raise FileNotFoundError("Run prepare_dataset.py before create_splits.py")

    class_data = json.loads(class_names_path.read_text(encoding="utf-8"))
    enrolled_slugs = {c["slug"] for c in class_data["classes"]}

    with manifest_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # Clear existing split directories
    splits_root = DATA_DIR / "splits"
    for sub in ("train", "validation", "test", "unknown"):
        sub_dir = splits_root / sub
        if sub_dir.exists():
            shutil.rmtree(sub_dir)
        sub_dir.mkdir(parents=True, exist_ok=True)

    # Group usable non-duplicate Indian rows by player -> duplicate_group
    indian_by_player: Dict[str, Dict[str, List[dict]]] = defaultdict(lambda: defaultdict(list))
    unknown_by_identity: Dict[str, List[dict]] = defaultdict(list)

    for r in rows:
        if r["is_duplicate_copy"] == "true":
            continue
        if r["quality_status"] not in {"usable", "usable_with_warnings"}:
            continue
        if not r["processed_path"]:
            continue

        if r["is_unknown_identity"] == "true":
            unknown_by_identity[r["player_slug"]].append(r)
        elif r["player_slug"] in enrolled_slugs:
            indian_by_player[r["player_slug"]][r["duplicate_group"]].append(r)

    split_records: List[dict] = []
    split_counts: Dict[str, int] = defaultdict(int)

    # Assign train / validation / test for enrolled Indian players
    for slug in sorted(enrolled_slugs):
        groups = list(indian_by_player[slug].values())
        assigned = _split_groups_for_player(groups, rng)
        for split_name, items in assigned.items():
            dest_dir = splits_root / split_name / slug
            dest_dir.mkdir(parents=True, exist_ok=True)
            for item in items:
                item["split"] = split_name
                src_crop = ROOT_DIR / item["processed_path"]
                shutil.copy2(src_crop, dest_dir / src_crop.name)
                split_records.append(
                    {
                        "split": split_name,
                        "player_slug": slug,
                        "is_unknown": "false",
                        "cropped_path": (dest_dir / src_crop.name).relative_to(ROOT_DIR).as_posix(),
                        "raw_path": item["image_path"],
                        "source_dataset": item["source_dataset"],
                        "duplicate_group": item["duplicate_group"],
                        "warnings": item["warnings"],
                    }
                )
                split_counts[split_name] += 1

    # Assign identity-disjoint unknown identities: half to validation_unknown, half to test_unknown
    unk_identities = sorted([k for k, v in unknown_by_identity.items() if len(v) > 0])
    rng.shuffle(unk_identities)
    mid = len(unk_identities) // 2
    val_unk_ids = set(unk_identities[:mid])
    test_unk_ids = set(unk_identities[mid:])

    for unk_slug in unk_identities:
        split_name = "validation_unknown" if unk_slug in val_unk_ids else "test_unknown"
        dest_dir = splits_root / "unknown" / split_name / unk_slug
        dest_dir.mkdir(parents=True, exist_ok=True)
        for item in unknown_by_identity[unk_slug]:
            item["split"] = split_name
            src_crop = ROOT_DIR / item["processed_path"]
            shutil.copy2(src_crop, dest_dir / src_crop.name)
            split_records.append(
                {
                    "split": split_name,
                    "player_slug": unk_slug,
                    "is_unknown": "true",
                    "cropped_path": (dest_dir / src_crop.name).relative_to(ROOT_DIR).as_posix(),
                    "raw_path": item["image_path"],
                    "source_dataset": item["source_dataset"],
                    "duplicate_group": item["duplicate_group"],
                    "warnings": item["warnings"],
                }
            )
            split_counts[split_name] += 1

    # Update dataset_manifest.csv with assigned splits
    fieldnames = list(rows[0].keys())
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # Save clean split index CSV
    splits_csv = DATA_DIR / "metadata" / "splits_index.csv"
    with splits_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "split",
                "player_slug",
                "is_unknown",
                "cropped_path",
                "raw_path",
                "source_dataset",
                "duplicate_group",
                "warnings",
            ],
        )
        writer.writeheader()
        writer.writerows(split_records)

    # Also copy 1 clean test raw photo per player into data/samples/ for Scanner quick-picks (unseen by train!)
    samples_dir = DATA_DIR / "samples"
    if samples_dir.exists():
        shutil.rmtree(samples_dir)
    samples_dir.mkdir(parents=True, exist_ok=True)
    test_by_player: Dict[str, List[dict]] = defaultdict(list)
    for rec in split_records:
        if rec["split"] == "test":
            test_by_player[rec["player_slug"]].append(rec)

    quick_picks = []
    for slug in sorted(test_by_player.keys()):
        # Prefer warning-free test image for quick-pick preview
        candidates = sorted(test_by_player[slug], key=lambda x: (len(x["warnings"]), x["raw_path"]))
        chosen = candidates[0]
        raw_file = ROOT_DIR / chosen["raw_path"]
        out_name = f"{slug}{raw_file.suffix.lower()}"
        shutil.copy2(raw_file, samples_dir / out_name)
        quick_picks.append(
            {
                "slug": slug,
                "filename": out_name,
                "source_raw_path": chosen["raw_path"],
                "split": "test",
            }
        )
    (DATA_DIR / "metadata" / "sample_quick_picks.json").write_text(json.dumps(quick_picks, indent=2), encoding="utf-8")

    # Update dataset_report.json with split summary
    report_path = DATA_DIR / "metadata" / "dataset_report.json"
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        report["splits_summary"] = dict(split_counts)
        report["unknown_split_identities"] = {
            "validation_unknown": len(val_unk_ids),
            "test_unknown": len(test_unk_ids),
        }
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    logger.info("Leakage-safe splits created: %s", dict(split_counts))


if __name__ == "__main__":
    main()
