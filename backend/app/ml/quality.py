"""Face quality assessment: blur, size, brightness, pose estimation, and occlusion heuristics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import cv2
import numpy as np


@dataclass
class QualityAssessment:
    is_usable: bool
    is_low_quality: bool
    warnings: List[str] = field(default_factory=list)
    metrics: Dict[str, float] = field(default_factory=dict)


def assess_face_quality(
    bgr: np.ndarray,
    bbox: Tuple[int, int, int, int] | List[int],
    det_score: float,
    landmarks: Optional[np.ndarray] = None,
) -> QualityAssessment:
    """Assess face crop quality across size, blur, illumination, pose, and detector confidence.

    bbox is [x, y, width, height] in pixel coordinates.
    """
    img_h, img_w = bgr.shape[:2]
    x, y, w, h = [int(v) for v in bbox]
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(img_w, x + max(1, w))
    y2 = min(img_h, y + max(1, h))

    crop = bgr[y1:y2, x1:x2]
    if crop.size == 0 or (x2 - x1) < 12 or (y2 - y1) < 12:
        return QualityAssessment(
            is_usable=False,
            is_low_quality=True,
            warnings=["Face region is too small or clipped at the image edge."],
            metrics={"face_min_px": float(min(w, h)), "det_score": float(det_score)},
        )

    min_dim = float(min(w, h))
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    # Normalize crop to 112x112 for scale-consistent Laplacian blur measurement
    gray_norm = cv2.resize(gray, (112, 112), interpolation=cv2.INTER_AREA)
    blur_laplacian = float(cv2.Laplacian(gray_norm, cv2.CV_64F).var())
    brightness = float(gray_norm.mean())
    contrast = float(gray_norm.std())

    warnings: List[str] = []
    severe_flags = 0

    # 1. Size check
    if min_dim < 36:
        warnings.append(f"Face resolution is very low ({w}x{h}px); move closer or use a higher-resolution photo.")
        severe_flags += 1
    elif min_dim < 60:
        warnings.append(f"Small face region ({w}x{h}px); fine facial detail may be reduced.")

    # 2. Blur check
    if blur_laplacian < 22.0:
        warnings.append("Image appears severely blurred or out of focus.")
        severe_flags += 1
    elif blur_laplacian < 45.0:
        warnings.append("Slight motion blur or soft focus detected.")

    # 3. Brightness / exposure check
    if brightness < 35.0:
        warnings.append("Face region is very dark / underexposed.")
        severe_flags += 1
    elif brightness < 55.0:
        warnings.append("Low lighting on face; recognition confidence may be lower.")
    elif brightness > 225.0:
        warnings.append("Face region is heavily overexposed / blown out.")
        severe_flags += 1

    if contrast < 16.0:
        warnings.append("Very low facial contrast.")

    # 4. Detection confidence (often drops with helmets, caps, sunglasses, heavy occlusion)
    if det_score < 0.42:
        warnings.append("Low face detection confidence — possible helmet, cap, visor, or heavy occlusion.")
        severe_flags += 1
    elif det_score < 0.62:
        warnings.append("Moderate occlusion or headgear (cap/helmet/sunglasses) may affect accuracy.")

    # 5. Pose heuristics from 5 landmarks: [left_eye, right_eye, nose, left_mouth, right_mouth]
    yaw_proxy = 0.0
    roll_deg = 0.0
    if landmarks is not None and len(landmarks) >= 5:
        le, re, nose = landmarks[0], landmarks[1], landmarks[2]
        dx = float(re[0] - le[0])
        dy = float(re[1] - le[1])
        eye_dist = float(np.hypot(dx, dy)) + 1e-6
        roll_deg = float(np.degrees(np.arctan2(dy, dx)))

        eye_mid_x = 0.5 * (float(le[0]) + float(re[0]))
        yaw_proxy = abs(float(nose[0]) - eye_mid_x) / eye_dist

        if abs(roll_deg) > 32.0:
            warnings.append(f"Head is strongly tilted ({roll_deg:+.0f}°).")
            severe_flags += 1
        elif abs(roll_deg) > 18.0:
            warnings.append(f"Noticeable head tilt ({roll_deg:+.0f}°).")

        if yaw_proxy > 0.48:
            warnings.append("Extreme side-profile angle; both eyes and nose bridge should be clearer.")
            severe_flags += 1
        elif yaw_proxy > 0.32:
            warnings.append("Partial side-profile pose detected.")

    is_low_quality = severe_flags > 0
    is_usable = not is_low_quality

    return QualityAssessment(
        is_usable=is_usable,
        is_low_quality=is_low_quality,
        warnings=warnings,
        metrics={
            "face_width_px": float(w),
            "face_height_px": float(h),
            "face_min_px": min_dim,
            "blur_laplacian": round(blur_laplacian, 2),
            "brightness": round(brightness, 2),
            "contrast": round(contrast, 2),
            "det_score": round(float(det_score), 4),
            "yaw_proxy": round(yaw_proxy, 4),
            "roll_deg": round(roll_deg, 2),
        },
    )
