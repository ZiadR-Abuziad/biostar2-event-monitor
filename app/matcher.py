"""
FaceMatcher — loads InsightFace, runs liveness check, then 1:N cosine similarity search.
"""

import base64
import logging
from typing import Optional

import cv2
import numpy as np

from app.cache import EmbeddingCache
from app.config import settings
from app.liveness import LivenessDetector

logger = logging.getLogger(__name__)


class FaceMatcher:
    def __init__(self, cache: EmbeddingCache):
        self._cache = cache
        self._model = None
        self._liveness = LivenessDetector()

    def load_model(self) -> None:
        from insightface.app import FaceAnalysis

        logger.info("Initialising InsightFace buffalo_l model...")
        app = FaceAnalysis(
            name="buffalo_l",
            providers=["CPUExecutionProvider"],
        )
        app.prepare(ctx_id=0, det_size=(640, 640))
        self._model = app
        self._cache.set_model(app)

        # Load liveness detector
        self._liveness.load()
        logger.info("InsightFace model ready.")

    def verify(self, image_b64: str) -> dict:
        # Decode image
        img = self._decode_image(image_b64)
        if img is None:
            return {
                "matched": False,
                "user_id": None,
                "user_name": None,
                "confidence": None,
                "liveness": None,
                "message": "Could not decode the submitted image.",
            }

        # --- Step 1: Detect face and get bbox ---
        face_bbox = None
        try:
            faces = self._model.get(img)
            if faces:
                best_face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
                face_bbox = best_face.bbox.tolist()
        except Exception as e:
            logger.debug(f"Face detection error: {e}")

        # --- Step 2: Liveness check ---
        is_live, liveness_score, liveness_reason = self._liveness.check(img, face_bbox)
        logger.info(f"Liveness check — live: {is_live}, score: {liveness_score:.3f}, reason: {liveness_reason}")

        if not is_live:
            return {
                "matched": False,
                "user_id": None,
                "user_name": None,
                "confidence": None,
                "liveness": round(liveness_score, 4),
                "message": f"Spoof detected — {liveness_reason}",
            }

        # --- Step 3: Extract embedding ---
        probe_embedding = self._cache.embed_probe_image(img)
        if probe_embedding is None:
            return {
                "matched": False,
                "user_id": None,
                "user_name": None,
                "confidence": None,
                "liveness": round(liveness_score, 4),
                "message": "No face detected in the submitted image.",
            }

        # --- Step 4: 1:N matching ---
        best_user_id: Optional[str] = None
        best_name: Optional[str] = None
        best_score: float = -1.0

        for user_id, meta in self._cache.get_all().items():
            for enrolled_embedding in meta["embeddings"]:
                score = float(np.dot(probe_embedding, enrolled_embedding))
                if score > best_score:
                    best_score = score
                    best_user_id = user_id
                    best_name = meta["name"]

        logger.info(f"Best match: user={best_user_id} score={best_score:.4f} threshold={settings.MATCH_THRESHOLD}")

        if best_score >= settings.MATCH_THRESHOLD:
            return {
                "matched": True,
                "user_id": best_user_id,
                "user_name": best_name,
                "confidence": round(best_score, 4),
                "liveness": round(liveness_score, 4),
                "message": "Authentication successful.",
            }
        else:
            return {
                "matched": False,
                "user_id": None,
                "user_name": None,
                "confidence": round(best_score, 4),
                "liveness": round(liveness_score, 4),
                "message": "No authentication — face did not match any enrolled user.",
            }

    def _decode_image(self, image_b64: str) -> Optional[np.ndarray]:
        try:
            img_bytes = base64.b64decode(image_b64)
            arr = np.frombuffer(img_bytes, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                return None
            if len(img.shape) == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            elif img.shape[2] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            return img
        except Exception as e:
            logger.error(f"Image decode error: {e}")
            return None
