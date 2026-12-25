"""Strict image validation, EXIF normalization, decompression-bomb protection, and safe URL fetching."""

from __future__ import annotations

import ipaddress
import socket
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Tuple
from urllib.parse import urljoin, urlparse

import cv2
import httpx
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from app.core.config import get_settings

ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


class ImageValidationError(ValueError):
    """Raised when an image fails format, size, safety, or integrity checks."""

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


@dataclass
class ValidatedImage:
    bgr: np.ndarray
    width: int
    height: int
    image_format: str
    size_bytes: int


def _detect_magic_format(data: bytes) -> str | None:
    if len(data) < 12:
        return None
    if data[:3] == b"\xff\xd8\xff":
        return "JPEG"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "PNG"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "WEBP"
    return None


def validate_image_bytes(data: bytes, filename: str | None = None) -> ValidatedImage:
    """Validate magic bytes, size, pixel bounds, decode integrity, and apply EXIF orientation."""
    settings = get_settings()
    if not data:
        raise ImageValidationError("Uploaded file is empty.", status_code=400)

    size_bytes = len(data)
    if size_bytes > settings.max_upload_bytes:
        max_mb = settings.max_upload_bytes / (1024 * 1024)
        raise ImageValidationError(
            f"Image exceeds maximum allowed size of {max_mb:.1f} MB.",
            status_code=413,
        )

    magic_fmt = _detect_magic_format(data)
    if magic_fmt not in ALLOWED_FORMATS:
        raise ImageValidationError(
            "Unsupported or invalid image file signature. Accepted formats: JPG, JPEG, PNG, WEBP.",
            status_code=415,
        )

    # Guard against Pillow decompression bombs before decoding full pixel data
    Image.MAX_IMAGE_PIXELS = settings.max_image_pixels
    try:
        with Image.open(BytesIO(data)) as probe:
            probe_fmt = (probe.format or "").upper()
            if probe_fmt not in ALLOWED_FORMATS or probe_fmt != magic_fmt:
                raise ImageValidationError(
                    f"Image header mismatch (signature={magic_fmt}, decoded={probe_fmt}).",
                    status_code=415,
                )
            w, h = probe.size
            if w <= 0 or h <= 0:
                raise ImageValidationError("Image has invalid zero dimensions.", status_code=400)
            if w * h > settings.max_image_pixels:
                raise ImageValidationError(
                    f"Image resolution ({w}x{h}) exceeds maximum {settings.max_image_pixels:,} pixels.",
                    status_code=413,
                )
            probe.verify()

        with Image.open(BytesIO(data)) as img:
            img = ImageOps.exif_transpose(img)
            rgb = img.convert("RGB")
            arr_rgb = np.asarray(rgb, dtype=np.uint8)
    except Image.DecompressionBombError as exc:
        raise ImageValidationError("Image rejected by decompression-bomb guard.", status_code=413) from exc
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageValidationError(f"Corrupted or unreadable image file: {exc}", status_code=400) from exc

    bgr = cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2BGR)
    height, width = bgr.shape[:2]
    return ValidatedImage(
        bgr=bgr,
        width=int(width),
        height=int(height),
        image_format=magic_fmt,
        size_bytes=size_bytes,
    )


def validate_image_path(path: Path) -> ValidatedImage:
    """Read and validate an image file from disk."""
    if not path.is_file():
        raise ImageValidationError(f"Image file not found: {path}", status_code=404)
    if path.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise ImageValidationError(
            f"Unsupported extension '{path.suffix}'. Allowed: JPG, JPEG, PNG, WEBP.",
            status_code=415,
        )
    data = path.read_bytes()
    return validate_image_bytes(data, filename=path.name)


def _is_public_ip(ip_str: str) -> bool:
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    if (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    ):
        return False
    # Handle IPv4-mapped IPv6 addresses explicitly
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return _is_public_ip(str(ip.ipv4_mapped))
    return ip.is_global


def _assert_public_url(url: str) -> str:
    parsed = urlparse(url.strip())
    if parsed.scheme.lower() not in {"http", "https"}:
        raise ImageValidationError("Only http:// and https:// image URLs are allowed.", status_code=400)
    if not parsed.hostname:
        raise ImageValidationError("Image URL must include a valid hostname.", status_code=400)
    if parsed.username or parsed.password:
        raise ImageValidationError("Credentials in image URLs are not permitted.", status_code=400)

    hostname = parsed.hostname.strip("[]").lower()
    if hostname in {"localhost", "localhost.localdomain"} or hostname.endswith(".local") or hostname.endswith(".internal"):
        raise ImageValidationError("Local and internal network URLs are blocked.", status_code=400)

    port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
    try:
        addr_info = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ImageValidationError(f"Could not resolve URL hostname '{hostname}'.", status_code=400) from exc

    if not addr_info:
        raise ImageValidationError("Hostname resolved to no network addresses.", status_code=400)

    for family, _, _, _, sockaddr in addr_info:
        ip_str = sockaddr[0].split("%")[0]
        if not _is_public_ip(ip_str):
            raise ImageValidationError(
                "URL resolves to a private, loopback, or restricted network address.",
                status_code=400,
            )

    return parsed.geturl()


async def fetch_public_image_url(url: str, timeout_s: float = 10.0, max_redirects: int = 3) -> Tuple[bytes, str]:
    """Fetch an image from a validated public HTTP/HTTPS URL, checking every redirect target."""
    settings = get_settings()
    current_url = _assert_public_url(url)

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(timeout_s, connect=5.0),
        follow_redirects=False,
        headers={"User-Agent": "PavilionAI/1.0 (+academic-cv-demo)"},
    ) as client:
        for _ in range(max_redirects + 1):
            _assert_public_url(current_url)
            async with client.stream("GET", current_url) as resp:
                if resp.status_code in {301, 302, 303, 307, 308}:
                    location = resp.headers.get("location")
                    if not location:
                        raise ImageValidationError("Redirect response missing Location header.", status_code=400)
                    current_url = urljoin(current_url, location)
                    continue

                if resp.status_code >= 400:
                    raise ImageValidationError(
                        f"Remote server returned HTTP {resp.status_code} for image URL.",
                        status_code=400,
                    )

                content_length = resp.headers.get("content-length")
                if content_length and content_length.isdigit() and int(content_length) > settings.max_upload_bytes:
                    raise ImageValidationError("Remote image exceeds maximum allowed file size.", status_code=413)

                chunks: list[bytes] = []
                total = 0
                async for chunk in resp.aiter_bytes(chunk_size=65536):
                    total += len(chunk)
                    if total > settings.max_upload_bytes:
                        raise ImageValidationError("Remote image exceeds maximum allowed file size.", status_code=413)
                    chunks.append(chunk)
                return b"".join(chunks), current_url

    raise ImageValidationError("Too many redirects while fetching image URL.", status_code=400)
