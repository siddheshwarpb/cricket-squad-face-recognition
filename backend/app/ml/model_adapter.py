"""Model adapter abstraction for face detection, alignment, and 512-d embedding extraction."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import os
import cv2
import insightface
from insightface.utils import face_align
import numpy as np
import onnxruntime as ort

from app.core.logging import get_logger
from app.ml.quality import QualityAssessment, assess_face_quality

logger = get_logger(__name__)


@dataclass
class DetectedFace:
    face_id: int
    bbox: Tuple[int, int, int, int]  # (x, y, width, height) in original image coords
    det_score: float
    landmarks: np.ndarray  # shape (5, 2)
    aligned_crop: np.ndarray  # 112x112 BGR aligned face
    quality: QualityAssessment
    embedding: Optional[np.ndarray] = None  # L2-normalized 512-d float32


class FaceModelAdapter(ABC):
    """Interface that decouples the ML pipeline from a specific backbone."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        ...

    @property
    @abstractmethod
    def model_version(self) -> str:
        ...

    @property
    @abstractmethod
    def detector_name(self) -> str:
        ...

    @property
    @abstractmethod
    def embedding_dim(self) -> int:
        ...

    @property
    @abstractmethod
    def input_size(self) -> Tuple[int, int]:
        ...

    @abstractmethod
    def detect(self, bgr: np.ndarray, max_faces: int = 25, det_thresh: float = 0.35) -> List[DetectedFace]:
        ...

    @abstractmethod
    def embed_aligned(self, aligned_bgr: np.ndarray) -> np.ndarray:
        ...

    def detect_and_embed(
        self,
        bgr: np.ndarray,
        max_faces: int = 25,
        det_thresh: float = 0.35,
        embed_low_quality: bool = False,
    ) -> List[DetectedFace]:
        faces = self.detect(bgr, max_faces=max_faces, det_thresh=det_thresh)
        for face in faces:
            if face.quality.is_low_quality and not embed_low_quality:
                continue
            face.embedding = self.embed_aligned(face.aligned_crop)
        return faces

    def metadata_dict(self) -> Dict[str, object]:
        return {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "detector": self.detector_name,
            "embedding_dim": self.embedding_dim,
            "input_size": list(self.input_size),
        }

    def assert_compatible(self, artifact_meta: Dict[str, object]) -> None:
        """Refuse to load embeddings/classifiers produced by a different model or version."""
        art_version = artifact_meta.get("model_version")
        art_name = artifact_meta.get("model_name")
        art_dim = artifact_meta.get("embedding_dim")
        if art_name != self.model_name or art_version != self.model_version or art_dim != self.embedding_dim:
            raise RuntimeError(
                f"Model artifact mismatch! Loaded model is ({self.model_name}, {self.model_version}, "
                f"dim={self.embedding_dim}) but artifact expects ({art_name}, {art_version}, dim={art_dim}). "
                "Rebuild the index with matching model."
            )


class InsightFaceAdapter(FaceModelAdapter):
    """InsightFace buffalo_l (SCRFD detector + ArcFace R100 512-d) on ONNX Runtime CPU."""

    def __init__(self, pack_name: str = "buffalo_l", det_size: int = 640, det_thresh: float = 0.35):
        self._pack_name = pack_name
        self._det_size = (det_size, det_size)
        self._det_thresh = det_thresh
        self._app = insightface.app.FaceAnalysis(
            name=pack_name,
            allowed_modules=["detection", "recognition"],
            providers=["CPUExecutionProvider"],
        )
        self._app.prepare(ctx_id=-1, det_size=self._det_size, det_thresh=det_thresh)
        # Tune ONNX Runtime intra-op threads to avoid hybrid P/E-core thread contention on CPU
        n_threads = min(6, max(2, os.cpu_count() or 4))
        for model in self._app.models.values():
            model_file = getattr(model, "model_file", None)
            if model_file:
                so = ort.SessionOptions()
                so.intra_op_num_threads = n_threads
                so.inter_op_num_threads = 1
                model.session = ort.InferenceSession(model_file, sess_options=so, providers=["CPUExecutionProvider"])
        self._rec_model = self._app.models["recognition"]
        logger.info(
            "Loaded InsightFace adapter pack=%s det_size=%s ort_threads=%d providers=CPUExecutionProvider",
            pack_name,
            self._det_size,
            n_threads,
        )

    @property
    def model_name(self) -> str:
        return f"insightface-{self._pack_name}"

    @property
    def model_version(self) -> str:
        # Version tracks the embedding backbone + alignment spec; det_size affects detection scale only
        return f"{self._pack_name}:arcface_r100_v1:112x112"

    @property
    def detector_name(self) -> str:
        return f"SCRFD_10G_KPS (det_size={self._det_size[0]})"

    @property
    def embedding_dim(self) -> int:
        return 512

    @property
    def input_size(self) -> Tuple[int, int]:
        return (112, 112)

    def detect(self, bgr: np.ndarray, max_faces: int = 25, det_thresh: float = 0.35) -> List[DetectedFace]:
        img_h, img_w = bgr.shape[:2]
        bboxes, kpss = self._app.det_model.detect(bgr, max_num=0, det_thresh=det_thresh)
        if bboxes is None or len(bboxes) == 0:
            return []

        # Sort faces left-to-right, top-to-bottom (or by area/score, let's sort by x1 then y1 after keeping top max_faces by score)
        order = np.argsort(-bboxes[:, 4])[:max_faces]
        bboxes = bboxes[order]
        kpss = kpss[order]

        # Re-order left-to-right so face_id 0..N-1 matches visual left-to-right scan
        lr_order = np.argsort(bboxes[:, 0])
        bboxes = bboxes[lr_order]
        kpss = kpss[lr_order]

        faces: List[DetectedFace] = []
        for idx, (box, kps) in enumerate(zip(bboxes, kpss)):
            x1, y1, x2, y2, score = box
            bx1 = max(0, int(round(float(x1))))
            by1 = max(0, int(round(float(y1))))
            bx2 = min(img_w, int(round(float(x2))))
            by2 = min(img_h, int(round(float(y2))))
            bw = max(1, bx2 - bx1)
            bh = max(1, by2 - by1)

            aligned = face_align.norm_crop(bgr, kps, image_size=112, mode="arcface")
            quality = assess_face_quality(bgr, (bx1, by1, bw, bh), float(score), landmarks=kps)
            faces.append(
                DetectedFace(
                    face_id=idx,
                    bbox=(bx1, by1, bw, bh),
                    det_score=float(score),
                    landmarks=np.asarray(kps, dtype=np.float32),
                    aligned_crop=aligned,
                    quality=quality,
                )
            )
        return faces

    def embed_aligned(self, aligned_bgr: np.ndarray) -> np.ndarray:
        if aligned_bgr.shape[:2] != (112, 112):
            aligned_bgr = cv2.resize(aligned_bgr, (112, 112), interpolation=cv2.INTER_LINEAR)
        feat = self._rec_model.get_feat([aligned_bgr])
        vec = np.asarray(feat[0], dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec = vec / norm
        return vec
