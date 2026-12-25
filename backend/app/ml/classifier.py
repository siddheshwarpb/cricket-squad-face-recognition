"""Open-set face recognition classifier: Cosine/FAISS scoring, margin rejection, and calibrated confidence."""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import faiss
import numpy as np

from app.core.config import ARTIFACTS_DIR
from app.core.logging import get_logger
from app.ml.model_adapter import FaceModelAdapter

logger = get_logger(__name__)


@dataclass
class MatchCandidate:
    slug: str
    name: str
    similarity: float


@dataclass
class ClassificationResult:
    status: str  # "identified" | "unknown" | "low_quality"
    player_slug: Optional[str]
    player_name: Optional[str]
    similarity: float
    second_similarity: float
    margin: float
    confidence_pct: Optional[float]
    classifier_score: Optional[float]
    top_matches: List[MatchCandidate]


class OpenSetFaceClassifier:
    """Loads FAISS index, prototypes, threshold config, and optional sklearn head."""

    def __init__(self, artifacts_dir: Path = ARTIFACTS_DIR):
        self.artifacts_dir = artifacts_dir
        self.model_meta: dict = {}
        self.class_slugs: List[str] = []
        self.slug_to_name: Dict[str, str] = {}
        self.gallery_meta: List[dict] = []
        self.gallery_index: Optional[faiss.Index] = None
        self.proto_index: Optional[faiss.Index] = None
        self.prototypes: Optional[np.ndarray] = None
        self.threshold_cfg: dict = {}
        self.sklearn_model = None
        self.loaded = False

    def load(self, adapter: Optional[FaceModelAdapter] = None, class_name_map: Optional[Dict[str, str]] = None) -> None:
        meta_path = self.artifacts_dir / "model_meta.json"
        threshold_path = self.artifacts_dir / "threshold.json"
        proto_path = self.artifacts_dir / "player_prototypes.npy"
        proto_labels_path = self.artifacts_dir / "prototype_labels.json"
        gallery_idx_path = self.artifacts_dir / "faiss_gallery.index"
        gallery_labels_path = self.artifacts_dir / "gallery_labels.json"
        proto_idx_path = self.artifacts_dir / "faiss_prototypes.index"

        required = [meta_path, threshold_path, proto_path, proto_labels_path, gallery_idx_path, gallery_labels_path, proto_idx_path]
        missing = [p.name for p in required if not p.exists()]
        if missing:
            raise FileNotFoundError(f"Missing recognition artifacts in {self.artifacts_dir}: {missing}")

        self.model_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if adapter is not None:
            adapter.assert_compatible(self.model_meta)

        self.class_slugs = json.loads(proto_labels_path.read_text(encoding="utf-8"))
        self.gallery_meta = json.loads(gallery_labels_path.read_text(encoding="utf-8"))
        self.prototypes = np.load(proto_path).astype(np.float32)
        self.gallery_index = faiss.read_index(str(gallery_idx_path))
        self.proto_index = faiss.read_index(str(proto_idx_path))
        self.threshold_cfg = json.loads(threshold_path.read_text(encoding="utf-8"))

        if class_name_map:
            self.slug_to_name = dict(class_name_map)
        else:
            self.slug_to_name = {s: " ".join(p.capitalize() for p in s.split("_")) for s in self.class_slugs}

        clf_pkl = self.artifacts_dir / "winner_classifier.pkl"
        if clf_pkl.exists():
            with clf_pkl.open("rb") as f:
                self.sklearn_model = pickle.load(f)

        self.loaded = True
        logger.info(
            "Loaded OpenSetFaceClassifier: classes=%d gallery_vectors=%d min_sim=%.3f min_margin=%.3f",
            len(self.class_slugs),
            self.gallery_index.ntotal,
            self.min_similarity,
            self.min_margin,
        )

    @property
    def min_similarity(self) -> float:
        return float(self.threshold_cfg.get("min_similarity", 0.36))

    @property
    def min_margin(self) -> float:
        return float(self.threshold_cfg.get("min_margin", 0.04))

    @property
    def scoring_mode(self) -> str:
        return str(self.threshold_cfg.get("scoring_mode", "cosine_gallery_top3"))

    def _score_per_player(self, emb: np.ndarray) -> List[Tuple[str, float]]:
        """Compute per-player cosine similarity vector using FAISS."""
        q = emb.reshape(1, -1).astype(np.float32)
        mode = self.scoring_mode

        if mode == "cosine_prototype" or self.gallery_index is None or self.gallery_index.ntotal == 0:
            sims, idxs = self.proto_index.search(q, len(self.class_slugs))
            pairs = []
            for sim, idx in zip(sims[0], idxs[0]):
                if 0 <= idx < len(self.class_slugs):
                    pairs.append((self.class_slugs[idx], float(sim)))
            return sorted(pairs, key=lambda x: x[1], reverse=True)

        # Gallery-based top-k similarity per player (handles intra-class pose/beard/cap diversity better than single mean)
        k_search = min(self.gallery_index.ntotal, max(40, len(self.class_slugs) * 4))
        sims, idxs = self.gallery_index.search(q, k_search)
        per_player_sims: Dict[str, List[float]] = {s: [] for s in self.class_slugs}
        for sim, idx in zip(sims[0], idxs[0]):
            if 0 <= idx < len(self.gallery_meta):
                slug = self.gallery_meta[idx]["player_slug"]
                per_player_sims[slug].append(float(sim))

        # Combine top-3 gallery hits + prototype score for any player not in top k_search
        proto_sims, proto_idxs = self.proto_index.search(q, len(self.class_slugs))
        proto_map = {
            self.class_slugs[int(i)]: float(s)
            for s, i in zip(proto_sims[0], proto_idxs[0])
            if 0 <= int(i) < len(self.class_slugs)
        }

        scored: List[Tuple[str, float]] = []
        for slug in self.class_slugs:
            hits = sorted(per_player_sims.get(slug, []), reverse=True)
            if mode == "cosine_gallery_max" and hits:
                val = hits[0]
            elif hits:
                top_k = hits[:3]
                val = 0.7 * float(np.mean(top_k)) + 0.3 * proto_map.get(slug, float(np.mean(top_k)))
            else:
                val = proto_map.get(slug, -1.0)
            scored.append((slug, float(val)))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    def _calibrated_confidence(self, top_sim: float, margin: float) -> Optional[float]:
        cal = self.threshold_cfg.get("calibration")
        if not cal or not cal.get("enabled"):
            return None
        w0 = float(cal["coef_similarity"])
        w1 = float(cal["coef_margin"])
        b = float(cal["intercept"])
        logit = w0 * top_sim + w1 * margin + b
        prob = 1.0 / (1.0 + float(np.exp(-np.clip(logit, -30.0, 30.0))))
        return round(prob * 100.0, 1)

    def predict(self, emb: np.ndarray) -> ClassificationResult:
        if not self.loaded:
            raise RuntimeError("OpenSetFaceClassifier is not loaded.")

        ranked = self._score_per_player(emb)
        top_slug, top_sim = ranked[0]
        second_sim = ranked[1][1] if len(ranked) > 1 else -1.0
        margin = float(top_sim - second_sim)

        classifier_score: Optional[float] = None
        if self.sklearn_model is not None and hasattr(self.sklearn_model, "predict_proba"):
            probs = self.sklearn_model.predict_proba(emb.reshape(1, -1))[0]
            if top_slug in self.class_slugs:
                classifier_score = round(float(probs[self.class_slugs.index(top_slug)]), 4)

        top_matches = [
            MatchCandidate(
                slug=s,
                name=self.slug_to_name.get(s, s),
                similarity=round(float(sim), 4),
            )
            for s, sim in ranked[:3]
        ]

        # Open-set rejection rule (Loop 4.1)
        passes_sim = top_sim >= self.min_similarity
        passes_margin = margin >= self.min_margin or top_sim >= (self.min_similarity + 0.14)

        if passes_sim and passes_margin:
            conf_pct = self._calibrated_confidence(top_sim, margin)
            return ClassificationResult(
                status="identified",
                player_slug=top_slug,
                player_name=self.slug_to_name.get(top_slug, top_slug),
                similarity=round(float(top_sim), 4),
                second_similarity=round(float(second_sim), 4),
                margin=round(margin, 4),
                confidence_pct=conf_pct,
                classifier_score=classifier_score,
                top_matches=top_matches,
            )

        return ClassificationResult(
            status="unknown",
            player_slug=None,
            player_name=None,
            similarity=round(float(top_sim), 4),
            second_similarity=round(float(second_sim), 4),
            margin=round(margin, 4),
            confidence_pct=None,
            classifier_score=classifier_score,
            top_matches=top_matches,
        )
