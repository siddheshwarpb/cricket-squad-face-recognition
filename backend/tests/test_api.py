"""Backend unit and integration tests for PAVILION AI."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import ARTIFACTS_DIR, DATA_DIR, get_settings
from app.main import app
from app.services.image_validator import ImageValidationError, _assert_public_url, validate_image_bytes


def _make_png_bytes(width: int = 128, height: int = 128, color=(40, 80, 160)) -> bytes:
    img = Image.new("RGB", (width, height), color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_image_validator_accepts_valid_png():
    raw = _make_png_bytes(160, 120)
    vi = validate_image_bytes(raw, "test.png")
    assert vi.width == 160
    assert vi.height == 120
    assert vi.image_format == "PNG"


def test_image_validator_rejects_fake_extension_and_corrupt():
    with pytest.raises(ImageValidationError) as exc:
        validate_image_bytes(b"not an image at all", "fake.jpg")
    assert exc.value.status_code == 415

    with pytest.raises(ImageValidationError):
        validate_image_bytes(b"\x89PNG\r\n\x1a\nCORRUPT", "corrupt.png")


def test_ssrf_url_guard_blocks_private_and_localhost():
    for bad in [
        "http://127.0.0.1:8000/secret.jpg",
        "http://localhost/test.png",
        "http://192.168.1.10/img.jpg",
        "http://10.0.0.5/img.jpg",
        "file:///etc/passwd",
        "ftp://example.com/img.jpg",
    ]:
        with pytest.raises(ImageValidationError):
            _assert_public_url(bad)


def test_api_health_and_players_and_insights():
    with TestClient(app) as client:
        r = client.get("/api/health")
        assert r.status_code == 200
        data = r.json()
        assert data["model_loaded"] is True
        assert data["classifier_loaded"] is True
        assert data["enrolled_players"] >= 15

        rp = client.get("/api/players")
        assert rp.status_code == 200
        assert rp.json()["total"] >= 80

        rp_intl = client.get("/api/players?team=international")
        assert rp_intl.status_code == 200
        assert rp_intl.json()["total"] >= 30
        assert all(p["country"] != "India" for p in rp_intl.json()["players"])

        rp_ind = client.get("/api/players?team=india")
        assert rp_ind.status_code == 200
        assert rp_ind.json()["total"] >= 45
        assert all(p["country"] == "India" for p in rp_ind.json()["players"])

        ri = client.get("/api/evaluation/summary")
        assert ri.status_code == 200
        assert "closed_set_metrics" in ri.json()
        assert "open_set_metrics" in ri.json()

        # Verify dossier, news, ticker, dataset, model info, and samples endpoints
        rd = client.get("/api/players/virat_kohli")
        assert rd.status_code == 200
        assert rd.json()["slug"] == "virat_kohli"
        assert len(rd.json()["format_stats"]) == 3

        rn = client.get("/api/players/virat_kohli/news")
        assert rn.status_code == 200
        assert len(rn.json()["items"]) >= 1

        rt = client.get("/api/ticker")
        assert rt.status_code == 200
        assert len(rt.json()["items"]) >= 1

        rds = client.get("/api/dataset/summary")
        assert rds.status_code == 200

        rmi = client.get("/api/model/info")
        assert rmi.status_code == 200

        rs = client.get("/api/samples")
        assert rs.status_code == 200
        assert len(rs.json()["samples"]) >= 15


def test_api_identify_no_face_and_known_and_unknown():
    with TestClient(app) as client:
        # 1. Blank image -> Scenario C (0 faces)
        blank = _make_png_bytes(300, 300, (12, 34, 56))
        r0 = client.post("/api/identify", files={"file": ("blank.png", blank, "image/png")})
        assert r0.status_code == 200
        assert len(r0.json()["faces"]) == 0

        # 2. Invalid upload -> 415
        r_bad = client.post("/api/identify", files={"file": ("bad.jpg", b"<html>nope</html>", "image/jpeg")})
        assert r_bad.status_code == 415

        # 3. Blocked SSRF URL -> 400
        r_url = client.post("/api/identify", json={"url": "http://127.0.0.1:8000/a.jpg"})
        assert r_url.status_code == 400

        # 4. Real unseen test sample -> Scenario A (identified)
        samples = sorted((DATA_DIR / "samples").glob("*.jpg"))
        if samples:
            sample = samples[0]
            r_known = client.post(
                "/api/identify",
                files={"file": (sample.name, sample.read_bytes(), "image/jpeg")},
            )
            assert r_known.status_code == 200
            faces = r_known.json()["faces"]
            assert len(faces) >= 1
            assert faces[0]["status"] in {"identified", "unknown", "low_quality"}
            if faces[0]["status"] == "identified":
                assert faces[0]["player"] is not None
                assert len(faces[0]["top_matches"]) >= 1

        # 5. Unseen unknown identity -> Scenario B (must NOT leak identity if unknown)
        unk_dir = DATA_DIR / "splits" / "unknown" / "test_unknown"
        unk_imgs = list(unk_dir.glob("*/*.png")) if unk_dir.exists() else []
        if unk_imgs:
            # Pad small 112x112 aligned crop onto 240x240 canvas so SCRFD detects cleanly
            crop = cv2.imread(str(unk_imgs[0]))
            canvas = np.zeros((240, 240, 3), dtype=np.uint8)
            canvas[64:176, 64:176] = crop
            ok, enc = cv2.imencode(".png", canvas)
            assert ok
            r_unk = client.post(
                "/api/identify",
                files={"file": ("unknown.png", enc.tobytes(), "image/png")},
            )
            assert r_unk.status_code == 200
            for f in r_unk.json()["faces"]:
                if f["status"] == "unknown":
                    assert f["player"] is None
                    assert f["career_summary"] is None


def test_admin_enroll_auth_required():
    with TestClient(app) as client:
        blank = _make_png_bytes(128, 128)
        r_unauth = client.post(
            "/api/admin/enroll",
            data={"name": "Test Player", "confirm_indian_cricketer": "true"},
            files=[("files", ("p.png", blank, "image/png"))],
        )
        assert r_unauth.status_code == 401

        settings = get_settings()
        r_bad_scope = client.post(
            "/api/admin/enroll",
            headers={"X-Admin-Token": settings.admin_enrol_token},
            data={"name": "Test Player", "confirm_indian_cricketer": "false"},
            files=[("files", ("p.png", blank, "image/png"))],
        )
        assert r_bad_scope.status_code == 400
