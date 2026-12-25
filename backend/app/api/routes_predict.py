"""Prediction endpoints: /api/detect and /api/identify (file upload or safe public URL)."""

from __future__ import annotations

import time
from collections import defaultdict, deque
from typing import Deque, Dict, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.models import get_db
from app.schemas.api import DetectResponse, IdentifyResponse
from app.services.image_validator import ImageValidationError, fetch_public_image_url
from app.services.recognition_service import recognition_service

router = APIRouter(prefix="/api", tags=["Recognition"])

_rate_buckets: Dict[str, Deque[float]] = defaultdict(deque)


def _enforce_rate_limit(request: Request) -> None:
    settings = get_settings()
    client_ip = request.client.host if request.client else "unknown"
    now = time.monotonic()
    bucket = _rate_buckets[client_ip]
    while bucket and (now - bucket[0]) > 60.0:
        bucket.popleft()
    if len(bucket) >= settings.rate_limit_per_min:
        raise HTTPException(status_code=429, detail="Rate limit exceeded. Please wait before retrying.")
    bucket.append(now)


async def _extract_image_bytes(
    request: Request,
    file: Optional[UploadFile],
    url: Optional[str],
) -> tuple[bytes, Optional[str]]:
    if file is not None:
        settings = get_settings()
        # Read with cap (+1 byte to detect oversize cleanly without unbounded RAM allocation)
        raw = await file.read(settings.max_upload_bytes + 1)
        await file.close()
        if len(raw) > settings.max_upload_bytes:
            raise HTTPException(status_code=413, detail="Uploaded file exceeds maximum allowed size.")
        return raw, file.filename

    target_url = url
    if not target_url and request.headers.get("content-type", "").startswith("application/json"):
        try:
            body = await request.json()
            if isinstance(body, dict):
                target_url = body.get("url")
        except Exception:
            target_url = None

    if target_url:
        raw, resolved = await fetch_public_image_url(target_url)
        return raw, resolved

    raise HTTPException(status_code=400, detail="Provide either an image 'file' upload or a public 'url'.")


@router.post("/detect", response_model=DetectResponse)
async def detect_faces_endpoint(
    request: Request,
    file: Optional[UploadFile] = File(default=None),
    url: Optional[str] = Form(default=None),
):
    """Detect all faces in an uploaded image or public URL and return bounding boxes + quality warnings."""
    _enforce_rate_limit(request)
    if not recognition_service.model_loaded:
        raise HTTPException(status_code=503, detail="Face detection model is not loaded yet.")

    try:
        raw, fname = await _extract_image_bytes(request, file, url)
        return await recognition_service.detect_image(raw, filename=fname)
    except ImageValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


@router.post("/identify", response_model=IdentifyResponse)
async def identify_faces_endpoint(
    request: Request,
    file: Optional[UploadFile] = File(default=None),
    url: Optional[str] = Form(default=None),
    db: Session = Depends(get_db),
):
    """Detect, align, embed, and identify all Indian cricketers in a photo with open-set rejection."""
    _enforce_rate_limit(request)
    if not recognition_service.model_loaded or not recognition_service.classifier_loaded:
        raise HTTPException(
            status_code=503,
            detail=recognition_service.load_error or "Recognition engine or index artifacts are not ready.",
        )

    try:
        raw, fname = await _extract_image_bytes(request, file, url)
        return await recognition_service.identify_image(raw, db=db, filename=fname)
    except ImageValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
