from pydantic import BaseModel
from typing import Optional


class VerifyRequest(BaseModel):
    image_base64: str


class VerifyResponse(BaseModel):
    matched: bool
    user_id: Optional[str] = None
    user_name: Optional[str] = None
    confidence: Optional[float] = None
    liveness: Optional[float] = None
    message: str
