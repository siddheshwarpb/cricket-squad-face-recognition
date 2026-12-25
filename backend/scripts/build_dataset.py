"""Loop 3.2: Precompute 512-d L2-normalized embeddings, player prototypes, and FAISS indexes."""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import faiss
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import ARTIFACTS_DIR, DATA_DIR, get_settings
from app.core.logging import get_logger
from app.ml.model_adapter import InsightFaceAdapter

logger = get_logger("build_dataset")


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms > 0, norms, 1.0)
    return (mat / norms).astype(np.float32)


def _augment_train_crop(crop_bgr: np.ndarray) -> List[np.ndarray]:
    """Generate mild, realistic training-only augmentations (horizontal flip + slight brightness)."""
    flipped = cv2.flip(crop_bgr, 1)
    brighter = cv2.convertScaleAbs(crop_bgr, alpha=1.08, beta=8)
    darker = cv2.convertScaleAbs(crop_bgr, alpha=0.92, beta=-8)
    return [crop_bgr, flipped, brighter, darker]


def main() -> None:
    settings = get_settings()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    splits_csv = DATA_DIR / "metadata" / "splits_index.csv"
    class_names_path = DATA_DIR / "metadata" / "class_names.json"
    if not splits_csv.exists() or not class_names_path.exists():
        raise FileNotFoundError("Run create_splits.py before build_dataset.py")

    class_data = json.loads(class_names_path.read_text(encoding="utf-8"))
    class_slugs = [c["slug"] for c in class_data["classes"]]
    slug_to_idx = {s: i for i, s in enumerate(class_slugs)}

    adapter = InsightFaceAdapter(pack_name=settings.insightface_model, det_size=settings.det_size)
    adapter.assert_compatible(
        {
            "model_name": class_data["model_name"],
            "model_version": class_data["model_version"],
            "embedding_dim": 512,
        }
    )

    with splits_csv.open("r", encoding="utf-8") as f:
        records = list(csv.DictReader(f))

    split_X: Dict[str, List[np.ndarray]] = defaultdict(list)
    split_y: Dict[str, List[int]] = defaultdict(list)
    split_slugs: Dict[str, List[str]] = defaultdict(list)
    gallery_meta: List[dict] = []

    # Augmented train embeddings (used ONLY for training supervised classifiers, never leaked into val/test)
    train_aug_X: List[np.ndarray] = []
    train_aug_y: List[int] = []

    batch_crops: List[np.ndarray] = []
    batch_meta: List[Tuple[str, str, str, int]] = []  # (split, slug, is_unknown, cls_idx)
    aug_crops: List[np.ndarray] = []
    aug_labels: List[int] = []

    def _flush_batches() -> None:
        if batch_crops:
            feats = adapter._rec_model.get_feat(batch_crops)
            for feat, (sp, slug, is_unk, cls_idx) in zip(feats, batch_meta):
                vec = np.asarray(feat, dtype=np.float32).reshape(-1)
                n = float(np.linalg.norm(vec))
                if n > 0:
                    vec = vec / n
                split_X[sp].append(vec)
                split_slugs[sp].append(slug)
                split_y[sp].append(cls_idx if is_unk == "false" else -1)
            batch_crops.clear()
            batch_meta.clear()
        if aug_crops:
            feats_aug = adapter._rec_model.get_feat(aug_crops)
            for feat, cls_idx in zip(feats_aug, aug_labels):
                vec = np.asarray(feat, dtype=np.float32).reshape(-1)
                n = float(np.linalg.norm(vec))
                if n > 0:
                    vec = vec / n
                train_aug_X.append(vec)
                train_aug_y.append(cls_idx)
            aug_crops.clear()
            aug_labels.clear()

    for rec in records:
        crop_path = ROOT_DIR / rec["cropped_path"]
        bgr = cv2.imread(str(crop_path))
        if bgr is None:
            logger.warning("Failed to read crop %s", crop_path)
            continue
        if bgr.shape[:2] != (112, 112):
            bgr = cv2.resize(bgr, (112, 112), interpolation=cv2.INTER_LINEAR)

        sp = rec["split"]
        slug = rec["player_slug"]
        cls_idx = slug_to_idx[slug] if rec["is_unknown"] == "false" else -1

        batch_crops.append(bgr)
        batch_meta.append((sp, slug, rec["is_unknown"], cls_idx))

        if rec["is_unknown"] == "false" and sp == "train":
            gallery_meta.append(
                {
                    "player_slug": slug,
                    "class_idx": cls_idx,
                    "cropped_path": rec["cropped_path"],
                    "raw_path": rec["raw_path"],
                    "source_dataset": rec["source_dataset"],
                }
            )
            for aug_img in _augment_train_crop(bgr):
                aug_crops.append(aug_img)
                aug_labels.append(cls_idx)

        if len(batch_crops) >= 32 or len(aug_crops) >= 64:
            _flush_batches()

    _flush_batches()

    X_train = _l2_normalize(np.vstack(split_X["train"]))
    y_train = np.array(split_y["train"], dtype=np.int64)
    X_val = _l2_normalize(np.vstack(split_X["validation"]))
    y_val = np.array(split_y["validation"], dtype=np.int64)
    X_test = _l2_normalize(np.vstack(split_X["test"]))
    y_test = np.array(split_y["test"], dtype=np.int64)
    X_val_unk = _l2_normalize(np.vstack(split_X["validation_unknown"]))
    X_test_unk = _l2_normalize(np.vstack(split_X["test_unknown"]))
    X_train_aug = _l2_normalize(np.vstack(train_aug_X))
    y_train_aug = np.array(train_aug_y, dtype=np.int64)

    # Compute L2-normalized per-player prototype vectors from train split
    prototypes = []
    prototype_slugs = []
    for idx, slug in enumerate(class_slugs):
        mask = y_train == idx
        if not np.any(mask):
            raise RuntimeError(f"Enrolled player '{slug}' has 0 train embeddings!")
        mean_vec = X_train[mask].mean(axis=0)
        mean_vec = mean_vec / max(1e-12, float(np.linalg.norm(mean_vec)))
        prototypes.append(mean_vec.astype(np.float32))
        prototype_slugs.append(slug)

    P_mat = _l2_normalize(np.vstack(prototypes))

    # Build FAISS IndexFlatIP (cosine similarity for L2-normalized vectors)
    gallery_index = faiss.IndexFlatIP(512)
    gallery_index.add(X_train)
    faiss.write_index(gallery_index, str(ARTIFACTS_DIR / "faiss_gallery.index"))

    proto_index = faiss.IndexFlatIP(512)
    proto_index.add(P_mat)
    faiss.write_index(proto_index, str(ARTIFACTS_DIR / "faiss_prototypes.index"))

    np.save(ARTIFACTS_DIR / "gallery_embeddings.npy", X_train)
    np.save(ARTIFACTS_DIR / "player_prototypes.npy", P_mat)
    (ARTIFACTS_DIR / "gallery_labels.json").write_text(json.dumps(gallery_meta, indent=2), encoding="utf-8")
    (ARTIFACTS_DIR / "prototype_labels.json").write_text(json.dumps(prototype_slugs, indent=2), encoding="utf-8")

    np.savez(
        ARTIFACTS_DIR / "split_embeddings.npz",
        X_train=X_train,
        y_train=y_train,
        X_train_aug=X_train_aug,
        y_train_aug=y_train_aug,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        X_val_unk=X_val_unk,
        X_test_unk=X_test_unk,
        val_unk_slugs=np.array(split_slugs["validation_unknown"]),
        test_unk_slugs=np.array(split_slugs["test_unknown"]),
    )

    model_meta = {
        **adapter.metadata_dict(),
        "num_classes": len(class_slugs),
        "class_slugs": class_slugs,
        "gallery_vectors": int(X_train.shape[0]),
        "prototype_vectors": int(P_mat.shape[0]),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (ARTIFACTS_DIR / "model_meta.json").write_text(json.dumps(model_meta, indent=2), encoding="utf-8")
    logger.info(
        "Built FAISS indexes & .npy embeddings: train=%d (aug=%d), val=%d, test=%d, val_unk=%d, test_unk=%d, classes=%d",
        len(X_train),
        len(X_train_aug),
        len(X_val),
        len(X_test),
        len(X_val_unk),
        len(X_test_unk),
        len(class_slugs),
    )


if __name__ == "__main__":
    main()
