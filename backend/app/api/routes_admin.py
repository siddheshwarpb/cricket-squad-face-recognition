"""Protected admin enrolment and deletion endpoints (Loop 10)."""

from __future__ import annotations

import hmac
import json
import re
import shutil
from typing import List, Optional

import faiss
import numpy as np
from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, UploadFile
from sqlalchemy.orm import Session

from app.core.config import ARTIFACTS_DIR, DATA_DIR, get_settings
from app.db.models import Player, get_db
from app.schemas.api import EnrolResponse
from app.services.recognition_service import recognition_service

router = APIRouter(prefix="/api/admin", tags=["Admin Enrolment"])


def _verify_admin_token(x_admin_token: Optional[str] = Header(default=None)) -> None:
    settings = get_settings()
    if not x_admin_token or not hmac.compare_digest(x_admin_token, settings.admin_enrol_token):
        raise HTTPException(status_code=401, detail="Invalid or missing X-Admin-Token.")


def _sanitize_slug(raw: str) -> str:
    slug = re.sub(r"[^a-z0-9_]+", "_", raw.strip().lower().replace(" ", "_")).strip("_")
    if not slug or len(slug) < 2:
        raise HTTPException(status_code=400, detail="Invalid player slug.")
    return slug


@router.post("/enroll", response_model=EnrolResponse, dependencies=[Depends(_verify_admin_token)])
async def enroll_player(
    name: str = Form(..., min_length=2, max_length=120),
    slug: Optional[str] = Form(default=None),
    role: str = Form(default="Batter"),
    era: str = Form(default="Current Squad"),
    confirm_indian_cricketer: bool = Form(default=False),
    files: List[UploadFile] = File(...),
    db: Session = Depends(get_db),
):
    """Enrol a new Indian cricketer or add verified reference photos to an existing player."""
    if not confirm_indian_cricketer:
        raise HTTPException(
            status_code=400,
            detail="Enrolment scope requires confirming the subject is an Indian cricketer.",
        )
    if not files or len(files) > 20:
        raise HTTPException(status_code=400, detail="Upload between 1 and 20 face photos per enrolment request.")

    settings = get_settings()
    target_slug = _sanitize_slug(slug or name)
    images_bytes = []
    for f in files:
        raw = await f.read(settings.max_upload_bytes + 1)
        await f.close()
        if len(raw) > settings.max_upload_bytes:
            raise HTTPException(status_code=413, detail=f"File {f.filename} exceeds size limit.")
        images_bytes.append((f.filename or "upload.jpg", raw))

    try:
        res = await recognition_service.enroll_player_images(
            db=db,
            slug=target_slug,
            name=name.strip(),
            role=role.strip(),
            era=era.strip(),
            images_bytes=images_bytes,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return EnrolResponse(**res)


@router.delete("/players/{slug}", dependencies=[Depends(_verify_admin_token)])
async def delete_enrolled_player(slug: str, db: Session = Depends(get_db)):
    """Remove an enrolled player's gallery embeddings, crops, and DB enrolment flag."""
    target_slug = _sanitize_slug(slug)
    if not recognition_service.classifier or not recognition_service.classifier.loaded:
        raise HTTPException(status_code=503, detail="Recognition engine not loaded.")

    async with recognition_service._lock:
        gallery_path = ARTIFACTS_DIR / "gallery_embeddings.npy"
        gallery_labels_path = ARTIFACTS_DIR / "gallery_labels.json"
        existing_embs = np.load(gallery_path).astype(np.float32)
        existing_meta = json.loads(gallery_labels_path.read_text(encoding="utf-8"))

        keep_indices = [i for i, m in enumerate(existing_meta) if m["player_slug"] != target_slug]
        if len(keep_indices) == len(existing_meta):
            raise HTTPException(status_code=404, detail=f"Player '{target_slug}' is not in the gallery index.")
        if not keep_indices:
            raise HTTPException(status_code=400, detail="Cannot delete the final remaining player from the index.")

        updated_gallery = existing_embs[keep_indices].astype(np.float32)
        updated_meta = [existing_meta[i] for i in keep_indices]
        new_slugs = [s for s in recognition_service.classifier.class_slugs if s != target_slug]
        slug_to_idx = {s: idx for idx, s in enumerate(new_slugs)}
        for m in updated_meta:
            m["class_idx"] = slug_to_idx[m["player_slug"]]

        proto_list = []
        for s in new_slugs:
            idxs = [i for i, m in enumerate(updated_meta) if m["player_slug"] == s]
            mean_vec = updated_gallery[idxs].mean(axis=0)
            mean_vec = mean_vec / max(1e-12, float(np.linalg.norm(mean_vec)))
            proto_list.append(mean_vec.astype(np.float32))
        updated_protos = np.vstack(proto_list).astype(np.float32)

        gal_idx = faiss.IndexFlatIP(512)
        gal_idx.add(updated_gallery)
        faiss.write_index(gal_idx, str(ARTIFACTS_DIR / "faiss_gallery.index"))

        proto_idx = faiss.IndexFlatIP(512)
        proto_idx.add(updated_protos)
        faiss.write_index(proto_idx, str(ARTIFACTS_DIR / "faiss_prototypes.index"))

        np.save(gallery_path, updated_gallery)
        np.save(ARTIFACTS_DIR / "player_prototypes.npy", updated_protos)
        gallery_labels_path.write_text(json.dumps(updated_meta, indent=2), encoding="utf-8")
        (ARTIFACTS_DIR / "prototype_labels.json").write_text(json.dumps(new_slugs, indent=2), encoding="utf-8")

        recognition_service.classifier.class_slugs = new_slugs
        recognition_service.classifier.gallery_meta = updated_meta
        recognition_service.classifier.prototypes = updated_protos
        recognition_service.classifier.gallery_index = gal_idx
        recognition_service.classifier.proto_index = proto_idx

        proc_dir = DATA_DIR / "processed" / target_slug
        if proc_dir.exists():
            shutil.rmtree(proc_dir, ignore_errors=True)

        player = db.query(Player).filter(Player.slug == target_slug).first()
        if player:
            db.delete(player)
            db.commit()

        return {
            "status": "deleted",
            "slug": target_slug,
            "remaining_players": len(new_slugs),
            "remaining_gallery_vectors": int(updated_gallery.shape[0]),
        }
