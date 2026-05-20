"""
Embedding cache.

For enrolled BioStar2 faces (pre-cropped normalized images), we bypass
InsightFace's internal pipeline and run the ArcFace ONNX model directly
using onnxruntime to avoid OpenCV DNN channel issues.
"""

import base64
import logging
import os
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import onnxruntime as ort

from app.biostar_client import BioStar2Client

logger = logging.getLogger(__name__)

# Path to the ArcFace recognition model downloaded by InsightFace
ARCFACE_MODEL = Path.home() / ".insightface" / "models" / "buffalo_l" / "w600k_r50.onnx"


class EmbeddingCache:
    def __init__(self):
        self._data: dict[str, dict] = {}
        self._model = None          # InsightFace app (for probe images)
        self._ort_session = None    # Direct ONNX session (for enrolled images)

    def set_model(self, model) -> None:
        self._model = model
        self._load_ort_session()

    def _load_ort_session(self) -> None:
        """Load ArcFace ONNX model directly with onnxruntime."""
        try:
            if ARCFACE_MODEL.exists():
                self._ort_session = ort.InferenceSession(
                    str(ARCFACE_MODEL),
                    providers=["CPUExecutionProvider"],
                )
                logger.info(f"ArcFace ONNX session loaded from {ARCFACE_MODEL}")
            else:
                logger.warning(f"ArcFace model not found at {ARCFACE_MODEL}")
        except Exception as e:
            logger.error(f"Failed to load ONNX session: {e}")

    def size(self) -> int:
        return sum(len(v["embeddings"]) for v in self._data.values())

    def list_users(self) -> list[dict]:
        return [
            {"user_id": uid, "name": meta["name"], "face_count": len(meta["embeddings"])}
            for uid, meta in self._data.items()
        ]

    def get_all(self) -> dict[str, dict]:
        return self._data

    async def refresh(self) -> None:
        if self._model is None:
            logger.warning("Model not loaded yet — skipping cache refresh.")
            return

        client = BioStar2Client()
        try:
            users = await client.get_all_users()
        finally:
            await client.logout()

        new_cache: dict[str, dict] = {}
        skipped = 0

        for record in users:
            uid = record["user_id"]
            name = record["user_name"]
            img_b64 = record["normalized_image"]

            embedding = self._embed_enrolled_face(img_b64, name)
            if embedding is None:
                skipped += 1
                continue

            if uid not in new_cache:
                new_cache[uid] = {"name": name, "embeddings": []}
            new_cache[uid]["embeddings"].append(embedding)

        self._data = new_cache
        total = self.size()
        logger.info(f"Cache refreshed — {len(self._data)} users, {total} embeddings. ({skipped} skipped)")

    def _embed_enrolled_face(self, b64_str: str, name: str = "") -> Optional[np.ndarray]:
        """
        Process a BioStar2 pre-cropped face image.
        Uses onnxruntime directly to avoid InsightFace's DNN pipeline issues.
        """
        try:
            # Decode base64 → numpy array
            img_bytes = base64.b64decode(b64_str)
            arr = np.frombuffer(img_bytes, dtype=np.uint8)

            # Decode as color — force 3 channels
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                logger.warning(f"Could not decode image for {name}")
                return None

            # Ensure 3 channels explicitly
            if len(img.shape) == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            elif img.shape[2] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

            logger.debug(f"Decoded image shape for {name}: {img.shape}, dtype: {img.dtype}")

            # Run ArcFace directly via onnxruntime
            embedding = self._arcface_onnx(img)
            if embedding is not None:
                logger.info(f"Embedding extracted (onnx direct) for {name}")
                return embedding

            logger.warning(f"Could not extract embedding for {name}")
            return None

        except Exception as e:
            logger.error(f"Embedding error for {name}: {e}")
            return None

    def _arcface_onnx(self, img_bgr: np.ndarray) -> Optional[np.ndarray]:
        """
        Run ArcFace recognition model directly via onnxruntime.
        Input: BGR image (any size) — will be resized to 112x112
        Output: L2-normalised 512-dim embedding
        """
        if self._ort_session is None:
            logger.error("ONNX session not loaded")
            return None

        try:
            # Resize to 112x112 (ArcFace input size)
            face = cv2.resize(img_bgr, (112, 112))

            # BGR → RGB
            face = face[:, :, ::-1].astype(np.float32)

            # Normalize to [-1, 1]
            face = (face - 127.5) / 127.5

            # HWC → NCHW  (1, 3, 112, 112)
            face = np.transpose(face, (2, 0, 1))
            face = np.expand_dims(face, axis=0)

            # Run inference
            input_name = self._ort_session.get_inputs()[0].name
            outputs = self._ort_session.run(None, {input_name: face})
            embedding = outputs[0].flatten()

            # L2 normalize
            norm = np.linalg.norm(embedding)
            if norm == 0:
                return None
            return embedding / norm

        except Exception as e:
            logger.error(f"ONNX inference error: {e}")
            return None

    def embed_probe_image(self, img_bgr: np.ndarray) -> Optional[np.ndarray]:
        """
        For incoming probe images (full photos from client).
        Uses InsightFace detection first, falls back to direct ONNX.
        """
        # Try InsightFace detection pipeline first
        try:
            faces = self._model.get(img_bgr)
            if faces:
                face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
                return face.normed_embedding
        except Exception as e:
            logger.debug(f"Detection pipeline failed: {e}")

        # Fallback: treat whole image as face
        return self._arcface_onnx(img_bgr)
