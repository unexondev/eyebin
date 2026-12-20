from __future__ import annotations

import asyncio
import base64
import json
import logging
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import TypeAdapter, ValidationError

from ..models.annotation import AnnotationPointModel, MaskGenerationResponse
from ..models.response import StatusResponse
from ..training.factory import MaskService
from ..training.unet import decode_image_bytes, encode_mask_png
from ..util.state import mask_service_from_request

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/annotation")

_points_adapter = TypeAdapter(list[AnnotationPointModel])


@router.post("/mask", response_model=MaskGenerationResponse)
async def generate_mask(
    image: UploadFile = File(...),
    points: str = Form(...),
    session_id: UUID | None = Form(default=None),
    reset_logits: bool = Form(default=False),
    mask_service: MaskService = Depends(mask_service_from_request),
):
    """
    Generate or iteratively refine a binary segmentation mask for an uploaded
    snapshot using positive and negative point prompts.
    """
    try:
        parsed_raw = json.loads(points)
        point_models = _points_adapter.validate_python(parsed_raw)
    except (json.JSONDecodeError, ValidationError) as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid points payload: {exc}",
        ) from exc

    include_points = [
        (int(round(p.coords[0])), int(round(p.coords[1])))
        for p in point_models
        if p.type == "positive"
    ]
    exclude_points = [
        (int(round(p.coords[0])), int(round(p.coords[1])))
        for p in point_models
        if p.type == "negative"
    ]

    if not include_points and not exclude_points:
        raise HTTPException(
            status_code=400,
            detail="Please place at least one positive or negative point before generating a mask.",
        )

    image_bytes = await image.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")

    def _run_mask_generation():
        rgb = decode_image_bytes(image_bytes)
        sid, pred = mask_service.generate_mask(
            image=rgb,
            include_points=include_points,
            exclude_points=exclude_points,
            session_id=session_id,
            reset_logits=reset_logits,
        )
        png_bytes = encode_mask_png(pred.mask)
        h, w = pred.mask.shape[:2]
        return sid, pred, png_bytes, w, h

    try:
        sid, pred, png_bytes, width, height = await asyncio.to_thread(_run_mask_generation)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        logger.exception("SAM-2 checkpoint/config missing")
        raise HTTPException(
            status_code=503,
            detail=f"Mask generator checkpoint not found: {exc}",
        ) from exc
    except Exception as exc:
        logger.exception("Failed to generate mask")
        raise HTTPException(
            status_code=500,
            detail=f"Mask generation failed: {exc}",
        ) from exc

    return MaskGenerationResponse(
        session_id=sid,
        mask_base64=base64.b64encode(png_bytes).decode("ascii"),
        width=width,
        height=height,
        score=pred.score,
        coverage_ratio=pred.coverage_ratio,
        generator=pred.generator,
    )


@router.delete("/session/{session_id}", response_model=StatusResponse)
async def clear_annotation_session(
    session_id: UUID,
    mask_service: MaskService = Depends(mask_service_from_request),
):
    mask_service.clear_session(session_id)
    return StatusResponse(message="Annotation session cleared.")
