from __future__ import annotations

import asyncio
import base64
import logging
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from ..models.response import StatusResponse
from ..models.training import (
    CreateModelRequest,
    ModelPredictionResponse,
    SegmentationModelResponse,
)
from ..training.registry import (
    ModelAlreadyExistsError,
    ModelNotFoundError,
    ModelRegistry,
)
from ..training.trainer import TrainingManager
from ..training.unet import decode_image_bytes, encode_mask_png, mask_coverage_ratio
from ..util.state import model_registry_from_request, training_manager_from_request

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/models")


@router.get("", response_model=list[SegmentationModelResponse])
def list_models(
    registry: ModelRegistry = Depends(model_registry_from_request),
    trainer: TrainingManager = Depends(training_manager_from_request),
):
    return [
        SegmentationModelResponse.from_record(
            record,
            is_training=trainer.is_model_busy(record.id),
        )
        for record in registry.list_models()
    ]


@router.post("", response_model=SegmentationModelResponse, status_code=201)
def create_model(
    req: CreateModelRequest,
    registry: ModelRegistry = Depends(model_registry_from_request),
):
    try:
        config = req.config.to_config()
        record = registry.create_model(
            name=req.name,
            description=req.description,
            architecture=req.architecture,
            config=config,
            tags=req.tags,
        )
    except ModelAlreadyExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return SegmentationModelResponse.from_record(record, is_training=False)


@router.get("/{model_id}", response_model=SegmentationModelResponse)
def get_model(
    model_id: UUID,
    registry: ModelRegistry = Depends(model_registry_from_request),
    trainer: TrainingManager = Depends(training_manager_from_request),
):
    record = registry.get_model(model_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Model not found.")
    return SegmentationModelResponse.from_record(
        record,
        is_training=trainer.is_model_busy(record.id),
    )


@router.delete("/{model_id}", response_model=StatusResponse)
def delete_model(
    model_id: UUID,
    registry: ModelRegistry = Depends(model_registry_from_request),
    trainer: TrainingManager = Depends(training_manager_from_request),
):
    if trainer.is_model_busy(model_id):
        raise HTTPException(
            status_code=409,
            detail="Cannot delete a model while training is active. Cancel training first.",
        )

    try:
        registry.delete_model(model_id)
    except ModelNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return StatusResponse(message="Model has been deleted successfully.")


@router.post("/{model_id}/predict", response_model=ModelPredictionResponse)
async def predict_with_model(
    model_id: UUID,
    image: UploadFile = File(...),
    threshold: float = Form(default=0.5),
    registry: ModelRegistry = Depends(model_registry_from_request),
):
    """
    Run U-Net segmentation inference on an uploaded image using the model's
    latest committed checkpoint. Safe to call during active live-training.
    """
    if threshold <= 0.0 or threshold >= 1.0:
        raise HTTPException(status_code=400, detail="threshold must be in (0, 1).")

    image_bytes = await image.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")

    def _run_predict():
        runtime = registry.load_runtime_model(model_id)
        rgb = decode_image_bytes(image_bytes)
        mask = runtime.predict(rgb, threshold=threshold)
        png_bytes = encode_mask_png(mask)
        h, w = mask.shape[:2]
        return runtime, mask, png_bytes, w, h

    try:
        runtime, mask, png_bytes, width, height = await asyncio.to_thread(_run_predict)
    except ModelNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Prediction failed for model %s", model_id)
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc

    return ModelPredictionResponse(
        model_id=model_id,
        model_name=runtime.model_name or "",
        mask_base64=base64.b64encode(png_bytes).decode("ascii"),
        width=width,
        height=height,
        coverage_ratio=mask_coverage_ratio(mask),
        threshold=threshold,
    )
