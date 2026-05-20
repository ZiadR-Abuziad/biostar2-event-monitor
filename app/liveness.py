"""
Liveness Detection (Anti-Spoofing)
------------------------------------
Detects if the face in the image is a real live person
or a spoof (printed photo, screen, video replay).

Uses InsightFace's buffalo_l anti-spoofing model.
Falls back to a passive texture analysis if model not available.
"""

import logging
import os
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort

logger = logging.getLogger(__name__)

# InsightFace anti-spoofing model path
ANTISPOOF_MODEL = Path.home() / ".insightface" / "models" / "buffalo_l" / "antispoof_1.onnx"


class LivenessDetector:
    def __init__(self):
        self._session = None
        self._available = False

    def load(self) -> None:
        """Load the anti-spoofing model."""
        if ANTISPOOF_MODEL.exists():
            try:
                self._session = ort.InferenceSession(
                    str(ANTISPOOF_MODEL),
                    providers=["CPUExecutionProvider"],
                )
                self._available = True
                logger.info(f"Anti-spoofing model loaded from {ANTISPOOF_MODEL}")
            except Exception as e:
                logger.warning(f"Could not load anti-spoofing model: {e} — using texture analysis fallback")
        else:
            logger.warning("Anti-spoofing ONNX model not found — using texture analysis fallback")

    def check(self, img_bgr: np.ndarray, face_bbox: Optional[list] = None) -> Tuple[bool, float, str]:
        """
        Check if the face is live or spoofed.

        Returns:
            (is_live, confidence, reason)
            is_live: True if real person, False if spoof
            confidence: 0.0 - 1.0 (how confident we are)
            reason: explanation string
        """
        if self._available and self._session is not None:
            return self._check_with_model(img_bgr, face_bbox)
        else:
            return self._check_with_texture(img_bgr, face_bbox)

    def _check_with_model(self, img_bgr: np.ndarray, face_bbox: Optional[list]) -> Tuple[bool, float, str]:
        """Use ONNX anti-spoofing model."""
        try:
            face = self._crop_face(img_bgr, face_bbox, size=128)
            face = face[:, :, ::-1].astype(np.float32)  # BGR → RGB
            face = (face - 127.5) / 127.5
            face = np.transpose(face, (2, 0, 1))
            face = np.expand_dims(face, axis=0)

            input_name = self._session.get_inputs()[0].name
            outputs = self._session.run(None, {input_name: face})
            score = float(outputs[0].flatten()[0])

            is_live = score > 0.5
            reason = "Live face detected" if is_live else "Spoof detected (fake photo or screen)"
            return is_live, score, reason

        except Exception as e:
            logger.warning(f"Anti-spoof model inference failed: {e} — falling back to texture analysis")
            return self._check_with_texture(img_bgr, face_bbox)

    def _check_with_texture(self, img_bgr: np.ndarray, face_bbox: Optional[list]) -> Tuple[bool, float, str]:
        """
        Passive texture analysis fallback.
        Analyzes image sharpness, noise patterns, and frequency content
        to distinguish real faces from printed/screen fakes.
        """
        try:
            face = self._crop_face(img_bgr, face_bbox, size=128)
            gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)

            # --- Check 1: Laplacian variance (sharpness / blur) ---
            laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()

            # --- Check 2: FFT frequency analysis ---
            # Real faces have natural high-frequency content
            # Printed/screen images often have moiré patterns or are too uniform
            fft = np.fft.fft2(gray)
            fft_shift = np.fft.fftshift(fft)
            magnitude = np.log(np.abs(fft_shift) + 1)
            h, w = magnitude.shape
            center_energy = magnitude[h//4:3*h//4, w//4:3*w//4].mean()
            edge_energy = magnitude.mean()
            freq_ratio = center_energy / (edge_energy + 1e-6)

            # --- Check 3: Color variance (screens often have uniform colors) ---
            color_var = img_bgr.std()

            # --- Score combination ---
            # Higher sharpness + natural frequency + good color variance = more likely real
            sharpness_score = min(laplacian_var / 500.0, 1.0)
            freq_score = min(freq_ratio / 2.0, 1.0)
            color_score = min(color_var / 50.0, 1.0)

            combined_score = (sharpness_score * 0.4 + freq_score * 0.4 + color_score * 0.2)
            is_live = combined_score > 0.35

            if not is_live:
                reason = "Possible spoof — image appears to be a photo or screen capture"
            else:
                reason = "Face texture analysis passed"

            logger.debug(
                f"Texture analysis — sharpness: {sharpness_score:.2f}, "
                f"freq: {freq_score:.2f}, color: {color_score:.2f}, "
                f"combined: {combined_score:.2f}"
            )

            return is_live, combined_score, reason

        except Exception as e:
            logger.error(f"Texture analysis error: {e}")
            # If analysis fails, allow through (fail open) and log
            return True, 0.5, "Liveness check skipped — analysis error"

    @staticmethod
    def _crop_face(img_bgr: np.ndarray, face_bbox: Optional[list], size: int = 128) -> np.ndarray:
        """Crop face region or use whole image if no bbox provided."""
        if face_bbox is not None:
            x1, y1, x2, y2 = [int(v) for v in face_bbox]
            # Add 20% padding around the face
            pad_x = int((x2 - x1) * 0.2)
            pad_y = int((y2 - y1) * 0.2)
            h, w = img_bgr.shape[:2]
            x1 = max(0, x1 - pad_x)
            y1 = max(0, y1 - pad_y)
            x2 = min(w, x2 + pad_x)
            y2 = min(h, y2 + pad_y)
            face = img_bgr[y1:y2, x1:x2]
        else:
            face = img_bgr

        return cv2.resize(face, (size, size))
