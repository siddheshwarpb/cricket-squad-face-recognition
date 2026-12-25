"""Standalone unit tests (no downloaded datasets or ONNX weights required)."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.ml.quality import assess_face_quality
from app.services.image_validator import ImageValidationError, _assert_public_url, validate_image_bytes
from scripts.dataset_config import normalize_player_slug, slug_to_display_name


def _png_bytes(width: int = 160, height: int = 160, color=(40, 90, 170)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def test_slug_normalization_variants():
    assert normalize_player_slug("k._l._rahul") == "kl_rahul"
    assert normalize_player_slug("KL Rahul") == "kl_rahul"
    assert normalize_player_slug("M.S. Dhoni1") == "ms_dhoni"
    assert normalize_player_slug("Anil Kumble1") == "anil_kumble"
    assert slug_to_display_name("kl_rahul") == "KL Rahul"


def test_validator_magic_bytes_and_exif():
    vi = validate_image_bytes(_png_bytes(200, 150), "sample.png")
    assert (vi.width, vi.height, vi.image_format) == (200, 150, "PNG")

    with pytest.raises(ImageValidationError):
        validate_image_bytes(b"fake-jpeg-payload", "photo.jpg")


def test_url_ssrf_blocks_private_networks():
    for bad in ("http://127.0.0.1/a.jpg", "http://localhost:8000/a.png", "http://10.0.0.1/x.jpg", "ftp://host/x.jpg"):
        with pytest.raises(ImageValidationError):
            _assert_public_url(bad)


def test_quality_gate_flags_dark_and_tiny_crops():
    dark_bgr = np.full((200, 200, 3), 10, dtype=np.uint8)
    qa_dark = assess_face_quality(dark_bgr, (20, 20, 100, 100), det_score=0.85)
    assert qa_dark.is_low_quality is True
    assert any("dark" in w.lower() for w in qa_dark.warnings)

    tiny_bgr = np.full((100, 100, 3), 128, dtype=np.uint8)
    qa_tiny = assess_face_quality(tiny_bgr, (10, 10, 24, 24), det_score=0.85)
    assert qa_tiny.is_low_quality is True
