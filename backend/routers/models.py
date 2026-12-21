from __future__ import annotations

import asyncio
import base64
import logging
import os
import time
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

from comcam.stream import Stream

from ..models.response import StatusResponse
from ..models.training import (
    CreateModelRequest,
    LiveStreamPredictionFrame,
    ModelPredictionResponse,
    SegmentationModelResponse,
)
from ..training.registry import (
    ModelAlreadyExistsError,
    ModelNotFoundError,
    ModelRegistry,
)
from ..training.trainer import TrainingManager
from ..training.unet import (
    UNetRuntime,
    decode_image_bytes,
    encode_mask_overlay_png,
    encode_mask_png,
    mask_coverage_ratio,
    release_torch_memory,
)
from ..util.broadcast import BroadcastManager
from ..util.cache import CacheManager
from ..util.state import (
    broadcast_manager_from_websocket,
    model_registry_from_request,
    model_registry_from_websocket,
    training_manager_from_request,
)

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
        device = os.getenv("EYEBIN_OVERLAY_DEVICE") or None
        runtime = registry.load_runtime_model(model_id, device=device)
        try:
            rgb = decode_image_bytes(image_bytes)
            mask = runtime.predict(rgb, threshold=threshold)
            png_bytes = encode_mask_png(mask)
            h, w = mask.shape[:2]
            return runtime.model_name or "", mask, png_bytes, w, h
        finally:
            del runtime
            release_torch_memory()

    try:
        model_name, mask, png_bytes, width, height = await asyncio.to_thread(_run_predict)
    except ModelNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Prediction failed for model %s", model_id)
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc

    return ModelPredictionResponse(
        model_id=model_id,
        model_name=model_name,
        mask_base64=base64.b64encode(png_bytes).decode("ascii"),
        width=width,
        height=height,
        coverage_ratio=mask_coverage_ratio(mask),
        threshold=threshold,
    )


@router.websocket("/{model_id}/stream")
async def ws_live_model_stream(
    socket: WebSocket,
    model_id: UUID,
    stream_id: UUID = Query(...),
    threshold: float = Query(default=0.5, gt=0.0, lt=1.0),
    max_fps: float = Query(default=15.0, gt=0.0, le=60.0),
    registry: ModelRegistry = Depends(model_registry_from_websocket),
    bc_manager: BroadcastManager = Depends(broadcast_manager_from_websocket),
):
    """
    Live U-Net prediction overlay stream over WebSocket.

    Subscribes to an active BroadcastManager sensor stream, always processes only
    the latest frame (dropping stale queued frames to prevent latency buildup),
    and hot-reloads model weights automatically when live-training bumps `version`.
    Clients may send `{"threshold": 0.35}` JSON messages to adjust threshold live.
    """
    await socket.accept()

    stream: Stream | None = CacheManager.get(stream_id)
    if stream is None:
        try:
            await socket.close(reason="Stream not found. Please start the stream first.")
        except (RuntimeError, WebSocketDisconnect):
            pass
        return

    record = registry.get_model(model_id)
    if record is None:
        try:
            await socket.close(reason="Model not found.")
        except (RuntimeError, WebSocketDisconnect):
            pass
        return

    subscriber = bc_manager.subscribe(stream)
    if subscriber is None:
        try:
            await socket.close(reason="Stream is not mounted.")
        except (RuntimeError, WebSocketDisconnect):
            pass
        return

    runtime_state: dict[str, object] = {
        "runtime": None,
        "version": -1,
        "threshold": threshold,
    }
    disconnected = asyncio.Event()

    async def _listen_client_controls() -> None:
        try:
            while True:
                msg = await socket.receive_json()
                if isinstance(msg, dict) and "threshold" in msg:
                    try:
                        val = float(msg["threshold"])
                        if 0.0 < val < 1.0:
                            runtime_state["threshold"] = val
                    except (TypeError, ValueError):
                        pass
        except (RuntimeError, WebSocketDisconnect):
            disconnected.set()

    control_task = asyncio.create_task(_listen_client_controls())
    min_interval = 1.0 / max_fps

    def _infer_frame(frame_bytes: bytes, cur_threshold: float) -> LiveStreamPredictionFrame | None:
        latest_rec = registry.get_model(model_id)
        if latest_rec is None:
            return None

        # Hot-reload weights whenever live-training commits a new model version
        if runtime_state["runtime"] is None or runtime_state["version"] != latest_rec.version:
            if runtime_state["runtime"] is not None:
                runtime_state["runtime"] = None
                release_torch_memory()
            overlay_device = os.getenv("EYEBIN_OVERLAY_DEVICE") or None
            runtime_state["runtime"] = registry.load_runtime_model(model_id, device=overlay_device)
            runtime_state["version"] = latest_rec.version
            logger.info(
                "[LiveOverlay] Loaded model '%s' v%d for live stream %s",
                latest_rec.name,
                latest_rec.version,
                stream_id,
            )

        runtime: UNetRuntime = runtime_state["runtime"]  # type: ignore[assignment]
        t0 = time.perf_counter()
        rgb = decode_image_bytes(frame_bytes)
        mask_native, orig_hw = runtime.predict_native(rgb, threshold=cur_threshold)
        overlay_png = encode_mask_overlay_png(mask_native, target_hw=orig_hw, max_dim=512)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return LiveStreamPredictionFrame(
            model_id=model_id,
            model_name=latest_rec.name,
            model_version=latest_rec.version,
            mask_base64=base64.b64encode(overlay_png).decode("ascii"),
            coverage_ratio=mask_coverage_ratio(mask_native),
            inference_ms=round(elapsed_ms, 2),
            threshold=cur_threshold,
        )

    try:
        while not disconnected.is_set():
            frame_bytes = await subscriber.wait(timeout_ms=1500)
            if frame_bytes is None:
                if stream not in bc_manager.mounted_streams():
                    break
                continue

            # Drain any backlog and keep only the newest frame for minimal latency
            while True:
                try:
                    frame_bytes = subscriber.queue.get_nowait()
                except asyncio.QueueEmpty:
                    break

            loop_start = time.monotonic()
            cur_threshold = float(runtime_state["threshold"])  # type: ignore[arg-type]

            try:
                payload = await asyncio.to_thread(_infer_frame, frame_bytes, cur_threshold)
            except ModelNotFoundError:
                break
            except Exception:
                logger.exception("Live model inference error on model %s", model_id)
                continue

            if payload is None:
                break

            await socket.send_json(payload.model_dump(mode="json"))

            # Pace inference loop to max_fps
            spent = time.monotonic() - loop_start
            if spent < min_interval:
                await asyncio.sleep(min_interval - spent)
    except (RuntimeError, WebSocketDisconnect):
        pass
    finally:
        control_task.cancel()
        try:
            await control_task
        except asyncio.CancelledError:
            pass
        subscriber.unsubscribe()
        runtime_state["runtime"] = None
        release_torch_memory()
        try:
            await socket.close()
        except (RuntimeError, WebSocketDisconnect):
            pass
