"""
Face Verification Middleware
------------------------------
Two endpoints:
  POST /verify        → single image (passive liveness)
  POST /verify-video  → short video (active liveness — more secure)
"""

import logging
import base64
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional

from app.cache import EmbeddingCache
from app.matcher import FaceMatcher
from app.active_liveness import ActiveLivenessDetector
from app.models import VerifyRequest, VerifyResponse
from app.scheduler import start_scheduler

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

cache = EmbeddingCache()
matcher = FaceMatcher(cache)
active_liveness = ActiveLivenessDetector()


class VideoVerifyRequest(BaseModel):
    video_base64: str          # short mp4/webm video (2-4 seconds)
    frame_for_matching: Optional[str] = None  # optional: best frame for face matching


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading InsightFace model...")
    matcher.load_model()
    logger.info("Building initial embedding cache from BioStar2...")
    await cache.refresh()
    logger.info(f"Cache ready — {cache.size()} enrolled faces loaded.")
    scheduler = start_scheduler(cache)
    yield
    scheduler.shutdown()


app = FastAPI(
    title="Face Verification API",
    description="1:N face identification against BioStar2 enrolled users",
    version="2.0.0",
    lifespan=lifespan,
)


# ----------------------------------------------------------------
# POST /verify — single image with passive liveness
# ----------------------------------------------------------------
@app.post("/verify", response_model=VerifyResponse)
async def verify_face(request: VerifyRequest):
    """
    Standard verification — single photo with passive liveness check.
    Good for most cases. Cannot detect high quality screen replays.
    """
    if cache.size() == 0:
        raise HTTPException(status_code=503, detail="Cache empty — check BioStar2 connection.")
    result = matcher.verify(request.image_base64)
    return JSONResponse(content=result)


# ----------------------------------------------------------------
# POST /verify-video — short video with active liveness
# ----------------------------------------------------------------
@app.post("/verify-video")
async def verify_face_video(request: VideoVerifyRequest):
    """
    Secure verification — analyzes a short video for:
      - Eye blink detection
      - Head movement
      - Micro-expression optical flow

    A static photo or screen replay cannot pass this check.

    Send a 2-4 second video of the person.
    Optionally send a specific frame for face matching (best quality frame).
    """
    if cache.size() == 0:
        raise HTTPException(status_code=503, detail="Cache empty — check BioStar2 connection.")

    # Step 1: Active liveness check on video
    is_live, liveness_message = active_liveness.check_video(request.video_base64)
    logger.info(f"Active liveness — live: {is_live}, message: {liveness_message}")

    if not is_live:
        return JSONResponse(content={
            "matched": False,
            "user_id": None,
            "user_name": None,
            "confidence": None,
            "liveness_passed": False,
            "liveness_message": liveness_message,
            "message": f"Liveness check failed — {liveness_message}",
        })

    # Step 2: Extract best frame for face matching
    if request.frame_for_matching:
        # Use provided frame
        match_image_b64 = request.frame_for_matching
    else:
        # Extract middle frame from video
        match_image_b64 = _extract_best_frame(request.video_base64)

    if not match_image_b64:
        return JSONResponse(content={
            "matched": False,
            "user_id": None,
            "user_name": None,
            "confidence": None,
            "liveness_passed": True,
            "liveness_message": liveness_message,
            "message": "Liveness passed but could not extract frame for matching.",
        })

    # Step 3: Face matching on the extracted frame
    result = matcher.verify(match_image_b64)
    result["liveness_passed"] = True
    result["liveness_message"] = liveness_message
    return JSONResponse(content=result)


# ----------------------------------------------------------------
# Cache management
# ----------------------------------------------------------------
@app.get("/cache/status")
async def cache_status():
    return {"enrolled_faces": cache.size(), "users": cache.list_users()}


@app.post("/cache/refresh")
async def refresh_cache():
    before = cache.size()
    await cache.refresh()
    after = cache.size()
    return {"status": "refreshed", "before": before, "after": after}


# ----------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------
def _extract_best_frame(video_b64: str) -> Optional[str]:
    """Extract the sharpest frame from the video for face matching."""
    import tempfile
    import os

    try:
        video_bytes = base64.b64decode(video_b64)
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp.write(video_bytes)
            tmp_path = tmp.name

        cap = cv2.VideoCapture(tmp_path)
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        cap.release()
        os.unlink(tmp_path)

        if not frames:
            return None

        # Pick sharpest frame using Laplacian variance
        best_frame = max(
            frames[len(frames)//4: 3*len(frames)//4],  # middle half of video
            key=lambda f: cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
        )

        _, buffer = cv2.imencode(".jpg", best_frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        return base64.b64encode(buffer).decode("utf-8")

    except Exception as e:
        logger.error(f"Frame extraction error: {e}")
        return None
