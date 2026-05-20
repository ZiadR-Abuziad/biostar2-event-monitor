"""
Active Liveness Detection
--------------------------
Analyzes a short video clip to detect real human movement.

Checks for:
  1. Eye blink detection (most reliable)
  2. Head movement (nod or turn)
  3. Micro-movements (natural face micro-expressions)

A static photo or screen replay cannot pass all three checks.
"""

import base64
import logging
import tempfile
import os
from typing import Tuple, List

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Eye aspect ratio threshold for blink detection
EAR_THRESHOLD = 0.25
# Minimum frames to analyze
MIN_FRAMES = 10
# Minimum blinks required
MIN_BLINKS = 1
# Minimum head movement in pixels
MIN_HEAD_MOVEMENT = 8


class ActiveLivenessDetector:

    def check_video(self, video_b64: str) -> Tuple[bool, str]:
        """
        Analyze a base64-encoded video for liveness.

        Returns:
            (is_live, message)
        """
        try:
            # Decode base64 video to temp file
            video_bytes = base64.b64decode(video_b64)
            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
                tmp.write(video_bytes)
                tmp_path = tmp.name

            try:
                return self._analyze_video(tmp_path)
            finally:
                os.unlink(tmp_path)

        except Exception as e:
            logger.error(f"Active liveness error: {e}")
            return False, "Could not process video — please try again."

    def _analyze_video(self, video_path: str) -> Tuple[bool, str]:
        """Extract frames and run liveness checks."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return False, "Could not open video file."

        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        cap.release()

        if len(frames) < MIN_FRAMES:
            return False, f"Video too short — need at least {MIN_FRAMES} frames, got {len(frames)}."

        logger.info(f"Analyzing {len(frames)} frames for liveness...")

        # Load face detector
        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_eye.xml"
        )

        # Run checks
        blink_detected, blink_msg = self._check_blink(frames, face_cascade, eye_cascade)
        movement_detected, movement_msg = self._check_head_movement(frames, face_cascade)
        micro_detected, micro_msg = self._check_micro_movement(frames, face_cascade)

        logger.info(
            f"Liveness — blink: {blink_detected}, "
            f"movement: {movement_detected}, "
            f"micro: {micro_detected}"
        )

        # Need at least 2 out of 3 checks to pass
        passed = sum([blink_detected, movement_detected, micro_detected])

        if passed >= 2:
            return True, "Liveness confirmed — real person detected."
        elif blink_detected:
            return True, "Liveness confirmed — blink detected."
        elif movement_detected and micro_detected:
            return True, "Liveness confirmed — natural movement detected."
        else:
            reasons = []
            if not blink_detected:
                reasons.append(blink_msg)
            if not movement_detected:
                reasons.append(movement_msg)
            return False, f"Liveness failed — {'; '.join(reasons)}"

    def _check_blink(
        self,
        frames: List[np.ndarray],
        face_cascade,
        eye_cascade,
    ) -> Tuple[bool, str]:
        """
        Detect eye blink by tracking eye presence across frames.
        Eyes disappear briefly during a blink.
        """
        eye_counts = []

        for frame in frames:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.1, 4, minSize=(60, 60))

            if len(faces) == 0:
                continue

            # Use largest face
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
            face_roi = gray[y:y+h, x:x+w]
            eyes = eye_cascade.detectMultiScale(face_roi, 1.1, 4)
            eye_counts.append(len(eyes))

        if len(eye_counts) < MIN_FRAMES // 2:
            return False, "Could not detect face consistently in video."

        # A blink = eyes go from 2 → 0 or 1 → 2
        blink_count = 0
        for i in range(1, len(eye_counts)):
            if eye_counts[i-1] >= 2 and eye_counts[i] <= 1:
                blink_count += 1
            elif eye_counts[i-1] <= 1 and eye_counts[i] >= 2:
                pass  # eye reopening, not a new blink

        logger.debug(f"Eye counts per frame: {eye_counts}, blinks: {blink_count}")

        if blink_count >= MIN_BLINKS:
            return True, f"Blink detected ({blink_count} blink(s))"
        return False, "No blink detected — please blink naturally during recording."

    def _check_head_movement(
        self,
        frames: List[np.ndarray],
        face_cascade,
    ) -> Tuple[bool, str]:
        """
        Detect head movement by tracking face position across frames.
        A static photo will have zero movement.
        """
        face_centers = []

        for frame in frames:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.1, 4, minSize=(60, 60))
            if len(faces) > 0:
                x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
                center_x = x + w // 2
                center_y = y + h // 2
                face_centers.append((center_x, center_y))

        if len(face_centers) < MIN_FRAMES // 2:
            return False, "Face not consistently visible in video."

        # Calculate total movement
        movements = []
        for i in range(1, len(face_centers)):
            dx = face_centers[i][0] - face_centers[i-1][0]
            dy = face_centers[i][1] - face_centers[i-1][1]
            movements.append(np.sqrt(dx**2 + dy**2))

        total_movement = sum(movements)
        max_movement = max(movements) if movements else 0

        logger.debug(f"Head movement — total: {total_movement:.1f}px, max: {max_movement:.1f}px")

        if total_movement >= MIN_HEAD_MOVEMENT or max_movement >= 5:
            return True, f"Head movement detected ({total_movement:.1f}px total)"
        return False, "No head movement detected — please move slightly during recording."

    def _check_micro_movement(
        self,
        frames: List[np.ndarray],
        face_cascade,
    ) -> Tuple[bool, str]:
        """
        Detect micro-movements using optical flow.
        Real faces have natural micro-expressions and subtle movements.
        Static photos or screens have near-zero optical flow.
        """
        face_frames = []

        for frame in frames:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.1, 4, minSize=(60, 60))
            if len(faces) > 0:
                x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
                face_roi = cv2.resize(gray[y:y+h, x:x+w], (64, 64))
                face_frames.append(face_roi)

        if len(face_frames) < 5:
            return False, "Not enough face frames for micro-movement analysis."

        # Calculate optical flow between consecutive face frames
        flow_magnitudes = []
        for i in range(1, len(face_frames)):
            flow = cv2.calcOpticalFlowFarneback(
                face_frames[i-1], face_frames[i],
                None, 0.5, 3, 15, 3, 5, 1.2, 0
            )
            magnitude = np.sqrt(flow[..., 0]**2 + flow[..., 1]**2).mean()
            flow_magnitudes.append(magnitude)

        avg_flow = np.mean(flow_magnitudes)
        logger.debug(f"Optical flow average: {avg_flow:.4f}")

        # Real faces: avg_flow > 0.1 due to natural micro-movements
        # Static photos: avg_flow ≈ 0.0
        if avg_flow > 0.08:
            return True, f"Natural micro-movements detected (flow: {avg_flow:.3f})"
        return False, "No natural movement — may be a static image."
