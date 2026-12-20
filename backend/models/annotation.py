from __future__ import annotations

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field


class AnnotationPointModel(BaseModel):
    coords: tuple[float, float]
    type: Literal["positive", "negative"]


class MaskGenerationResponse(BaseModel):
    session_id: UUID
    mask_base64: str
    width: int
    height: int
    score: float
    coverage_ratio: float = Field(ge=0.0, le=1.0)
    generator: Literal["sam2", "mock"] = "sam2"
