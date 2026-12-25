"""Singleton recognition service managing loaded CV models, FAISS index, and safe enrolment."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import faiss
import numpy as np
from sqlalchemy.orm import Session

from app.core.config import ARTIFACTS_DIR, DATA_DIR, ROOT_DIR, get_settings
from app.core.logging import get_logger
from app.db.models import Player
from app.ml.classifier import OpenSetFaceClassifier
from app.ml.model_adapter import DetectedFace, InsightFaceAdapter
from app.schemas.api import (
    BoundingBox,
    CareerSummary,
    DetectFaceItem,
    DetectResponse,
    IdentifyFaceItem,
    IdentifyResponse,
    ImageDimensions,
    PlayerRef,
    TopMatchItem,
)
from app.services.image_validator import ImageValidationError, validate_image_bytes

logger = get_logger(__name__)


class RecognitionService:
    """Thread-safe service that loads models once at startup and runs inference off the event loop."""

    def __init__(self) -> None:
        self.adapter: Optional[InsightFaceAdapter] = None
        self.classifier: Optional[OpenSetFaceClassifier] = None
        self.model_loaded = False
        self.classifier_loaded = False
        self.load_error: Optional[str] = None
        self._lock = asyncio.Lock()

    def startup_load(self, slug_to_name: Optional[Dict[str, str]] = None) -> None:
        settings = get_settings()
        try:
            self.adapter = InsightFaceAdapter(
                pack_name=settings.insightface_model,
                det_size=settings.det_size,
                det_thresh=0.35,
            )
            self.model_loaded = True
        except Exception as exc:
            self.load_error = f"Failed to load face model: {exc}"
            logger.error(self.load_error)
            return

        try:
            if not slug_to_name:
                cn_path = DATA_DIR / "metadata" / "class_names.json"
                if cn_path.exists():
                    cn_data = json.loads(cn_path.read_text(encoding="utf-8"))
                    slug_to_name = {c["slug"]: c["name"] for c in cn_data.get("classes", [])}
            clf = OpenSetFaceClassifier(ARTIFACTS_DIR)
            clf.load(adapter=self.adapter, class_name_map=slug_to_name)
            self.classifier = clf
            self.classifier_loaded = True
        except Exception as exc:
            self.load_error = f"Classifier artifacts unavailable or incompatible: {exc}"
            logger.warning(self.load_error)

    def _run_detect_sync(self, bgr: np.ndarray) -> Tuple[List[DetectedFace], float]:
        if not self.adapter:
            raise RuntimeError("Face detection model is not loaded.")
        settings = get_settings()
        t0 = time.perf_counter()
        faces = self.adapter.detect(bgr, max_faces=settings.max_faces_per_image, det_thresh=0.35)
        ms = (time.perf_counter() - t0) * 1000.0
        return faces, ms

    def _run_identify_sync(self, bgr: np.ndarray) -> Tuple[List[Tuple[DetectedFace, Optional[object]]], float]:
        if not self.adapter or not self.classifier or not self.classifier.loaded:
            raise RuntimeError("Recognition engine or artifacts are not loaded.")
        settings = get_settings()
        t0 = time.perf_counter()
        faces = self.adapter.detect_and_embed(
            bgr,
            max_faces=settings.max_faces_per_image,
            det_thresh=0.35,
            embed_low_quality=False,
        )
        results = []
        for face in faces:
            if face.quality.is_low_quality or face.embedding is None:
                results.append((face, None))
            else:
                pred = self.classifier.predict(face.embedding)
                results.append((face, pred))
        ms = (time.perf_counter() - t0) * 1000.0
        return results, ms

    async def detect_image(self, data: bytes, filename: Optional[str] = None) -> DetectResponse:
        vi = validate_image_bytes(data, filename=filename)
        faces, ms = await asyncio.to_thread(self._run_detect_sync, vi.bgr)
        items = [
            DetectFaceItem(
                face_id=f.face_id,
                bbox=BoundingBox(x=f.bbox[0], y=f.bbox[1], width=f.bbox[2], height=f.bbox[3]),
                det_score=round(f.det_score, 4),
                is_low_quality=f.quality.is_low_quality,
                warnings=f.quality.warnings,
                quality_metrics=f.quality.metrics,
            )
            for f in faces
        ]
        return DetectResponse(
            image=ImageDimensions(width=vi.width, height=vi.height),
            processing_ms=round(ms, 2),
            detector=self.adapter.detector_name if self.adapter else "unavailable",
            faces=items,
        )

    def _build_career_summary(self, db: Session, slug: str) -> Optional[CareerSummary]:
        player = db.query(Player).filter(Player.slug == slug).first()
        if not player:
            return None
        by_fmt = {s.format_name: s for s in player.format_stats}
        total_runs = sum((s.runs or 0) for s in player.format_stats)
        total_wickets = sum((s.wickets or 0) for s in player.format_stats)
        return CareerSummary(
            role=player.role,
            era=player.era,
            country=player.country,
            jersey_number=player.jersey_number,
            test_matches=by_fmt["Test"].matches if "Test" in by_fmt else None,
            odi_matches=by_fmt["ODI"].matches if "ODI" in by_fmt else None,
            t20i_matches=by_fmt["T20I"].matches if "T20I" in by_fmt else None,
            total_runs=total_runs,
            total_wickets=total_wickets,
            portrait_url=f"/api/media/portrait/{player.slug}",
            as_of=player.as_of,
        )

    async def identify_image(self, data: bytes, db: Session, filename: Optional[str] = None) -> IdentifyResponse:
        vi = validate_image_bytes(data, filename=filename)
        paired, ms = await asyncio.to_thread(self._run_identify_sync, vi.bgr)

        face_items: List[IdentifyFaceItem] = []
        for face, pred in paired:
            bbox = BoundingBox(x=face.bbox[0], y=face.bbox[1], width=face.bbox[2], height=face.bbox[3])
            if face.quality.is_low_quality or pred is None:
                # Scenario E: Low quality — warn user and withhold unreliable identities
                face_items.append(
                    IdentifyFaceItem(
                        face_id=face.face_id,
                        bbox=bbox,
                        status="low_quality",
                        player=None,
                        similarity=0.0,
                        confidence_pct=None,
                        margin=0.0,
                        top_matches=[],
                        career_summary=None,
                        warnings=face.quality.warnings,
                    )
                )
                continue

            top_matches = [
                TopMatchItem(slug=m.slug, name=m.name, similarity=m.similarity)
                for m in pred.top_matches
            ]

            if pred.status == "identified" and pred.player_slug:
                career = self._build_career_summary(db, pred.player_slug)
                face_items.append(
                    IdentifyFaceItem(
                        face_id=face.face_id,
                        bbox=bbox,
                        status="identified",
                        player=PlayerRef(slug=pred.player_slug, name=pred.player_name or pred.player_slug),
                        similarity=pred.similarity,
                        confidence_pct=pred.confidence_pct,
                        margin=pred.margin,
                        top_matches=top_matches,
                        career_summary=career,
                        warnings=face.quality.warnings,
                    )
                )
            else:
                # Scenario B: Unknown — never present any candidate as identified
                face_items.append(
                    IdentifyFaceItem(
                        face_id=face.face_id,
                        bbox=bbox,
                        status="unknown",
                        player=None,
                        similarity=pred.similarity,
                        confidence_pct=None,
                        margin=pred.margin,
                        top_matches=top_matches,
                        career_summary=None,
                        warnings=face.quality.warnings,
                    )
                )

        return IdentifyResponse(
            image=ImageDimensions(width=vi.width, height=vi.height),
            processing_ms=round(ms, 2),
            model_version=self.adapter.model_version if self.adapter else "unknown",
            threshold=self.classifier.min_similarity if self.classifier else 0.0,
            faces=face_items,
        )

    async def enroll_player_images(
        self,
        db: Session,
        slug: str,
        name: str,
        role: str,
        era: str,
        images_bytes: List[Tuple[str, bytes]],
    ) -> dict:
        """Protected admin enrolment: validate, quality-gate, deduplicate, and update FAISS index & DB."""
        if not self.adapter or not self.classifier or not self.classifier.loaded:
            raise RuntimeError("Recognition engine must be loaded before enrolment.")

        async with self._lock:
            accepted_embs: List[np.ndarray] = []
            accepted_crops: List[Tuple[str, np.ndarray]] = []
            warnings: List[str] = []
            rejected = 0

            # Load existing gallery embeddings to prevent duplicate enrolment
            gallery_path = ARTIFACTS_DIR / "gallery_embeddings.npy"
            gallery_labels_path = ARTIFACTS_DIR / "gallery_labels.json"
            existing_embs = np.load(gallery_path).astype(np.float32)
            existing_meta = json.loads(gallery_labels_path.read_text(encoding="utf-8"))

            for fname, raw_bytes in images_bytes:
                try:
                    vi = validate_image_bytes(raw_bytes, filename=fname)
                except ImageValidationError as exc:
                    rejected += 1
                    warnings.append(f"{fname}: {exc}")
                    continue

                faces = await asyncio.to_thread(self.adapter.detect_and_embed, vi.bgr, 5, 0.40, False)
                if len(faces) == 0:
                    rejected += 1
                    warnings.append(f"{fname}: No face detected.")
                    continue
                if len(faces) > 1:
                    rejected += 1
                    warnings.append(f"{fname}: Multiple faces ({len(faces)}) detected; upload a single-player portrait.")
                    continue

                face = faces[0]
                if face.quality.is_low_quality or face.embedding is None:
                    rejected += 1
                    warnings.append(f"{fname}: Low quality ({'; '.join(face.quality.warnings)}).")
                    continue

                # Duplicate check against existing gallery + current batch
                sims_existing = existing_embs @ face.embedding
                if len(sims_existing) > 0 and float(np.max(sims_existing)) >= 0.94:
                    rejected += 1
                    warnings.append(f"{fname}: Near-duplicate of an existing gallery face (sim >= 0.94).")
                    continue
                if accepted_embs and max(float(np.dot(face.embedding, e)) for e in accepted_embs) >= 0.94:
                    rejected += 1
                    warnings.append(f"{fname}: Duplicate within uploaded batch.")
                    continue

                sha8 = hashlib.sha256(raw_bytes).hexdigest()[:8]
                accepted_embs.append(face.embedding)
                accepted_crops.append((f"enrol_{sha8}.png", face.aligned_crop))

            if not accepted_embs:
                return {
                    "status": "rejected",
                    "slug": slug,
                    "name": name,
                    "images_accepted": 0,
                    "images_rejected": rejected,
                    "warnings": warnings,
                    "total_gallery_vectors": int(existing_embs.shape[0]),
                    "re_evaluation_recommended": False,
                    "message": "No uploaded images passed face quality and duplicate checks.",
                }

            # Persist aligned crops to data/processed/<slug>/
            proc_dir = DATA_DIR / "processed" / slug
            proc_dir.mkdir(parents=True, exist_ok=True)
            is_new_class = slug not in self.classifier.class_slugs

            if is_new_class:
                self.classifier.class_slugs.append(slug)
            cls_idx = self.classifier.class_slugs.index(slug)
            self.classifier.slug_to_name[slug] = name

            new_rows = []
            for crop_name, crop_img in accepted_crops:
                out_crop = proc_dir / crop_name
                cv2.imwrite(str(out_crop), crop_img)
                new_rows.append(
                    {
                        "player_slug": slug,
                        "class_idx": cls_idx,
                        "cropped_path": out_crop.relative_to(ROOT_DIR).as_posix(),
                        "raw_path": "admin_enrolment",
                        "source_dataset": "admin_enrol",
                    }
                )

            new_mat = np.vstack(accepted_embs).astype(np.float32)
            updated_gallery = np.vstack([existing_embs, new_mat]).astype(np.float32)
            updated_meta = existing_meta + new_rows

            # Recompute prototypes cleanly
            all_slugs = list(self.classifier.class_slugs)
            proto_list = []
            for s in all_slugs:
                idxs = [i for i, m in enumerate(updated_meta) if m["player_slug"] == s]
                mean_vec = updated_gallery[idxs].mean(axis=0)
                mean_vec = mean_vec / max(1e-12, float(np.linalg.norm(mean_vec)))
                proto_list.append(mean_vec.astype(np.float32))
            updated_protos = np.vstack(proto_list).astype(np.float32)

            # Update FAISS indexes & .npy/.json artifacts
            new_gal_idx = faiss.IndexFlatIP(512)
            new_gal_idx.add(updated_gallery)
            faiss.write_index(new_gal_idx, str(ARTIFACTS_DIR / "faiss_gallery.index"))

            new_proto_idx = faiss.IndexFlatIP(512)
            new_proto_idx.add(updated_protos)
            faiss.write_index(new_proto_idx, str(ARTIFACTS_DIR / "faiss_prototypes.index"))

            np.save(gallery_path, updated_gallery)
            np.save(ARTIFACTS_DIR / "player_prototypes.npy", updated_protos)
            gallery_labels_path.write_text(json.dumps(updated_meta, indent=2), encoding="utf-8")
            (ARTIFACTS_DIR / "prototype_labels.json").write_text(json.dumps(all_slugs, indent=2), encoding="utf-8")

            # Sync class_names.json & model_meta.json
            cn_path = DATA_DIR / "metadata" / "class_names.json"
            if cn_path.exists():
                cn_data = json.loads(cn_path.read_text(encoding="utf-8"))
                by_slug = {c["slug"]: c for c in cn_data.get("classes", [])}
                cnt = sum(1 for m in updated_meta if m["player_slug"] == slug)
                by_slug[slug] = {
                    "slug": slug,
                    "name": name,
                    "usable_images": cnt,
                    "is_core_15": by_slug.get(slug, {}).get("is_core_15", False),
                }
                cn_data["classes"] = [by_slug[s] for s in all_slugs if s in by_slug]
                cn_data["num_classes"] = len(cn_data["classes"])
                cn_path.write_text(json.dumps(cn_data, indent=2), encoding="utf-8")

            meta_path = ARTIFACTS_DIR / "model_meta.json"
            if meta_path.exists():
                mm = json.loads(meta_path.read_text(encoding="utf-8"))
                mm["num_classes"] = len(all_slugs)
                mm["class_slugs"] = all_slugs
                mm["gallery_vectors"] = int(updated_gallery.shape[0])
                mm["prototype_vectors"] = int(updated_protos.shape[0])
                meta_path.write_text(json.dumps(mm, indent=2), encoding="utf-8")

            # Reload in-memory classifier state
            self.classifier.gallery_meta = updated_meta
            self.classifier.prototypes = updated_protos
            self.classifier.gallery_index = new_gal_idx
            self.classifier.proto_index = new_proto_idx

            # Upsert SQLite player record
            player = db.query(Player).filter(Player.slug == slug).first()
            total_for_player = sum(1 for m in updated_meta if m["player_slug"] == slug)
            if player:
                player.reference_image_count = total_for_player
                player.is_enrolled = True
            else:
                player = Player(
                    slug=slug,
                    name=name,
                    full_name=name,
                    role=role or "Not available",
                    era=era or "Current Squad",
                    reference_image_count=total_for_player,
                    is_core_15=False,
                    is_enrolled=True,
                    portrait_path=(proc_dir / accepted_crops[0][0]).relative_to(ROOT_DIR).as_posix(),
                )
                db.add(player)
            db.commit()

            return {
                "status": "enrolled",
                "slug": slug,
                "name": name,
                "images_accepted": len(accepted_embs),
                "images_rejected": rejected,
                "warnings": warnings,
                "total_gallery_vectors": int(updated_gallery.shape[0]),
                "re_evaluation_recommended": True,
                "message": (
                    f"Enrolled {len(accepted_embs)} face(s) for {name}. "
                    "Re-run threshold evaluation before production deployment."
                ),
            }


recognition_service = RecognitionService()
