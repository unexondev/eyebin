from __future__ import annotations

import asyncio
import logging
from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)

from ..models.training import TrainingJobResponse
from ..training.registry import ModelBusyError, ModelNotFoundError
from ..training.trainer import (
    TrainingHyperparams,
    TrainingManager,
    TrainingSample,
)
from ..training.unet import decode_image_bytes, decode_mask_bytes
from ..util.state import (
    training_manager_from_request,
    training_manager_from_websocket,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/training")


@router.post("/jobs", response_model=TrainingJobResponse, status_code=202)
async def start_training_job(
    model_id: UUID = Form(...),
    images: list[UploadFile] = File(...),
    masks: list[UploadFile] = File(...),
    epochs: int = Form(default=10),
    batch_size: int = Form(default=4),
    learning_rate: float = Form(default=3e-4),
    val_split: float = Form(default=0.2),
    reset_weights: bool = Form(default=False),
    dataset_id: str | None = Form(default=None),
    dataset_name: str | None = Form(default=None),
    trainer: TrainingManager = Depends(training_manager_from_request),
):
    """
    Start a non-blocking live-training job on a backend U-Net model using
    annotated `(image, mask)` pairs sent from the frontend dataset store.
    """
    if not images or not masks:
        raise HTTPException(
            status_code=400,
            detail="At least one image and mask pair must be provided.",
        )
    if len(images) != len(masks):
        raise HTTPException(
            status_code=400,
            detail=f"Image count ({len(images)}) must match mask count ({len(masks)}).",
        )

    try:
        params = TrainingHyperparams(
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            val_split=val_split,
            reset_weights=reset_weights,
            dataset_id=dataset_id,
            dataset_name=dataset_name,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    raw_pairs: list[tuple[bytes, bytes]] = []
    for img_file, mask_file in zip(images, masks):
        img_bytes = await img_file.read()
        mask_bytes = await mask_file.read()
        if not img_bytes or not mask_bytes:
            raise HTTPException(
                status_code=400,
                detail="Uploaded training image or mask is empty.",
            )
        raw_pairs.append((img_bytes, mask_bytes))

    def _decode_samples() -> list[TrainingSample]:
        return [
            TrainingSample(
                image=decode_image_bytes(img_b),
                mask=decode_mask_bytes(mask_b),
            )
            for img_b, mask_b in raw_pairs
        ]

    try:
        samples = await asyncio.to_thread(_decode_samples)
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Failed to decode training image/mask: {exc}",
        ) from exc

    try:
        snapshot = trainer.start_training(
            model_id=model_id,
            samples=samples,
            params=params,
        )
    except ModelNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ModelBusyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return TrainingJobResponse.from_snapshot(snapshot)


@router.get("/jobs", response_model=list[TrainingJobResponse])
def list_training_jobs(
    model_id: UUID | None = Query(default=None),
    trainer: TrainingManager = Depends(training_manager_from_request),
):
    return [
        TrainingJobResponse.from_snapshot(snap)
        for snap in trainer.list_jobs(model_id=model_id)
    ]


@router.get("/jobs/{job_id}", response_model=TrainingJobResponse)
def get_training_job(
    job_id: UUID,
    trainer: TrainingManager = Depends(training_manager_from_request),
):
    snap = trainer.get_job(job_id)
    if snap is None:
        raise HTTPException(status_code=404, detail="Training job not found.")
    return TrainingJobResponse.from_snapshot(snap)


@router.post("/jobs/{job_id}/cancel", response_model=TrainingJobResponse)
def cancel_training_job(
    job_id: UUID,
    trainer: TrainingManager = Depends(training_manager_from_request),
):
    snap = trainer.cancel_job(job_id)
    if snap is None:
        raise HTTPException(status_code=404, detail="Training job not found.")
    return TrainingJobResponse.from_snapshot(snap)


@router.websocket("/jobs/{job_id}/ws")
async def ws_training_progress(
    socket: WebSocket,
    job_id: UUID,
    trainer: TrainingManager = Depends(training_manager_from_websocket),
):
    await socket.accept()

    subscriber = trainer.subscribe(job_id)
    if subscriber is None:
        try:
            await socket.close(reason="Training job not found.")
        except (RuntimeError, WebSocketDisconnect):
            pass
        return

    try:
        while True:
            snapshot = await subscriber.wait(timeout_ms=15_000)
            if snapshot is None:
                # Either job reached terminal state or timed out waiting
                current = trainer.get_job(job_id)
                if current is None or current.status.value in (
                    "completed",
                    "cancelled",
                    "failed",
                ):
                    break
                continue

            await socket.send_json(
                TrainingJobResponse.from_snapshot(snapshot).model_dump(mode="json")
            )

            if snapshot.status.value in ("completed", "cancelled", "failed"):
                break
    except (RuntimeError, WebSocketDisconnect):
        pass
    finally:
        subscriber.unsubscribe()
        try:
            await socket.close()
        except (RuntimeError, WebSocketDisconnect):
            pass
