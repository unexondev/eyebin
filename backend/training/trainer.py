from __future__ import annotations

import asyncio
from asyncio import AbstractEventLoop, Queue, QueueFull, wait_for
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
import logging
import os
import random
from threading import Event, RLock
import time
from typing import Any, Callable
from uuid import UUID, uuid4

import numpy as np
from numpy.typing import NDArray
import torch
import torch.nn as nn
import torch.optim as optim

from .registry import ModelBusyError, ModelRegistry, TrainingRunSummary
from .unet import (
    UNetModel,
    bce_dice_loss,
    dice_coefficient,
    preprocess_image,
    preprocess_mask,
    release_torch_memory,
)

logger = logging.getLogger(__name__)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class TrainingJobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    FAILED = "failed"


@dataclass(frozen=True)
class TrainingSample:
    """In-memory annotated (RGB image, binary/grayscale mask) training pair."""

    image: NDArray[np.uint8]
    mask: NDArray[np.uint8]


@dataclass(frozen=True)
class TrainingHyperparams:
    epochs: int = 10
    batch_size: int = 4
    learning_rate: float = 3e-4
    val_split: float = 0.2
    reset_weights: bool = False
    dataset_id: str | None = None
    dataset_name: str | None = None
    seed: int = 42
    yield_interval_sec: float = 0.002

    def __post_init__(self) -> None:
        if self.epochs < 1 or self.epochs > 500:
            raise ValueError("epochs must be between 1 and 500")
        if self.batch_size < 1 or self.batch_size > 128:
            raise ValueError("batch_size must be between 1 and 128")
        if self.learning_rate <= 0 or self.learning_rate > 1.0:
            raise ValueError("learning_rate must be in (0, 1]")
        if self.val_split < 0.0 or self.val_split >= 0.9:
            raise ValueError("val_split must be in [0.0, 0.9)")


@dataclass(frozen=True)
class EpochMetrics:
    epoch: int
    total_epochs: int
    train_loss: float
    train_dice: float
    val_loss: float | None
    val_dice: float | None
    elapsed_sec: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TrainingJobSnapshot:
    job_id: UUID
    model_id: UUID
    model_name: str
    status: TrainingJobStatus
    current_epoch: int
    total_epochs: int
    sample_count: int
    dataset_id: str | None
    dataset_name: str | None
    created_at: str
    started_at: str | None
    completed_at: str | None
    history: list[EpochMetrics] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": str(self.job_id),
            "model_id": str(self.model_id),
            "model_name": self.model_name,
            "status": self.status.value,
            "current_epoch": self.current_epoch,
            "total_epochs": self.total_epochs,
            "sample_count": self.sample_count,
            "dataset_id": self.dataset_id,
            "dataset_name": self.dataset_name,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "history": [m.to_dict() for m in self.history],
            "error": self.error,
        }


class TrainingSubscriber:
    """Asyncio subscriber receiving live training job status & epoch snapshots."""

    def __init__(
        self,
        on_unsubscribe: Callable[[], None] | None = None,
        event_loop: AbstractEventLoop | None = None,
    ):
        self.queue: Queue[TrainingJobSnapshot | None] = Queue(maxsize=128)
        self._unsub_cb = on_unsubscribe
        self.event_loop: AbstractEventLoop | None = event_loop

    async def wait(self, timeout_ms: float | None = None) -> TrainingJobSnapshot | None:
        if timeout_ms is None:
            return await self.queue.get()
        try:
            return await wait_for(self.queue.get(), timeout_ms / 1000.0)
        except TimeoutError:
            return None

    def unsubscribe(self) -> None:
        if self._unsub_cb is not None:
            self._unsub_cb()

    def set_on_unsubscribe(self, cb: Callable[[], None]) -> None:
        self._unsub_cb = cb

    def __enter__(self) -> TrainingSubscriber:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.unsubscribe()


@dataclass
class _InternalJob:
    snapshot: TrainingJobSnapshot
    cancel_event: Event = field(default_factory=Event)
    done_event: Event = field(default_factory=Event)
    subscribers: set[TrainingSubscriber] = field(default_factory=set)


class TrainingManager:
    """
    Non-blocking background training orchestrator designed for live-training:
    runs U-Net training in dedicated worker threads so FastAPI's asyncio event loop
    and real-time camera streaming (`BroadcastManager`) stay responsive.
    """

    def __init__(
        self,
        registry: ModelRegistry,
        event_loop: AbstractEventLoop | None = None,
        max_workers: int = 1,
        device: str | None = None,
    ):
        self._registry = registry
        self._loop = event_loop
        resolved_device = (
            device
            if device is not None
            else (
                os.getenv("EYEBIN_TRAIN_DEVICE")
                or ("cuda" if torch.cuda.is_available() else "cpu")
            )
        )
        self._device = torch.device(resolved_device)
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, max_workers),
            thread_name_prefix="eyebin-trainer",
        )
        self._lock = RLock()
        self._jobs: dict[UUID, _InternalJob] = {}
        self._active_models: set[UUID] = set()
        self._shutdown = False

    def init_event_loop(self, event_loop: AbstractEventLoop) -> None:
        self._loop = event_loop

    def is_model_busy(self, model_id: UUID) -> bool:
        with self._lock:
            return model_id in self._active_models

    def start_training(
        self,
        model_id: UUID,
        samples: list[TrainingSample],
        params: TrainingHyperparams | None = None,
    ) -> TrainingJobSnapshot:
        if self._shutdown:
            raise RuntimeError("TrainingManager has been shut down.")
        if not samples:
            raise ValueError("At least one annotated sample is required for training.")

        hyper = params or TrainingHyperparams()
        record = self._registry.resolve_model(model_id)

        with self._lock:
            if record.id in self._active_models:
                raise ModelBusyError(
                    f"Model '{record.name}' is already being trained."
                )

            job_id = uuid4()
            snapshot = TrainingJobSnapshot(
                job_id=job_id,
                model_id=record.id,
                model_name=record.name,
                status=TrainingJobStatus.PENDING,
                current_epoch=0,
                total_epochs=hyper.epochs,
                sample_count=len(samples),
                dataset_id=hyper.dataset_id,
                dataset_name=hyper.dataset_name,
                created_at=_utc_now_iso(),
                started_at=None,
                completed_at=None,
                history=[],
                error=None,
            )
            job = _InternalJob(snapshot=snapshot)
            self._jobs[job_id] = job
            self._active_models.add(record.id)

        # Copy sample list reference so caller mutations cannot affect training
        job_samples = list(samples)
        self._executor.submit(self._run_job, job_id, job_samples, hyper)
        return self._clone_snapshot(snapshot)

    def get_job(self, job_id: UUID) -> TrainingJobSnapshot | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return self._clone_snapshot(job.snapshot) if job is not None else None

    def list_jobs(self, model_id: UUID | None = None) -> list[TrainingJobSnapshot]:
        with self._lock:
            jobs = [
                self._clone_snapshot(job.snapshot)
                for job in self._jobs.values()
                if model_id is None or job.snapshot.model_id == model_id
            ]
        jobs.sort(key=lambda s: s.created_at, reverse=True)
        return jobs

    def cancel_job(self, job_id: UUID) -> TrainingJobSnapshot | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            job.cancel_event.set()
            if job.snapshot.status == TrainingJobStatus.PENDING:
                job.snapshot.status = TrainingJobStatus.CANCELLED
                job.snapshot.completed_at = _utc_now_iso()
                self._active_models.discard(job.snapshot.model_id)
                job.done_event.set()
                snap = self._clone_snapshot(job.snapshot)
                self._notify_subscribers_locked(job, snap, close=True)
                return snap
            return self._clone_snapshot(job.snapshot)

    def wait_for_job(self, job_id: UUID, timeout_sec: float | None = None) -> TrainingJobSnapshot | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            done_event = job.done_event
        done_event.wait(timeout=timeout_sec)
        return self.get_job(job_id)

    def subscribe(self, job_id: UUID) -> TrainingSubscriber | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None

            try:
                running_loop = asyncio.get_running_loop()
            except RuntimeError:
                running_loop = None

            sub = TrainingSubscriber(event_loop=running_loop or self._loop)

            def _unsubscribe() -> None:
                with self._lock:
                    target = self._jobs.get(job_id)
                    if target is not None:
                        target.subscribers.discard(sub)

            sub.set_on_unsubscribe(_unsubscribe)
            job.subscribers.add(sub)

            # Immediately enqueue current state so newly connected clients see progress right away
            snap = self._clone_snapshot(job.snapshot)
            is_terminal = snap.status in (
                TrainingJobStatus.COMPLETED,
                TrainingJobStatus.CANCELLED,
                TrainingJobStatus.FAILED,
            )
            self._push_to_subscriber(sub, snap)
            if is_terminal:
                self._push_to_subscriber(sub, None)

            return sub

    def shutdown(self, wait: bool = True) -> None:
        with self._lock:
            self._shutdown = True
            for job in self._jobs.values():
                job.cancel_event.set()
        self._executor.shutdown(wait=wait)

    def _run_job(
        self,
        job_id: UUID,
        samples: list[TrainingSample],
        params: TrainingHyperparams,
    ) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            if job.cancel_event.is_set():
                job.snapshot.status = TrainingJobStatus.CANCELLED
                job.snapshot.completed_at = _utc_now_iso()
                self._active_models.discard(job.snapshot.model_id)
                job.done_event.set()
                self._notify_subscribers_locked(job, self._clone_snapshot(job.snapshot), close=True)
                return

            model_id = job.snapshot.model_id
            started_iso = _utc_now_iso()
            job.snapshot.status = TrainingJobStatus.RUNNING
            job.snapshot.started_at = started_iso
            self._notify_subscribers_locked(job, self._clone_snapshot(job.snapshot))

        start_monotonic = time.monotonic()
        model: UNetModel | None = None
        optimizer: optim.Optimizer | None = None
        img_tensors: list[torch.Tensor] | None = None
        mask_tensors: list[torch.Tensor] | None = None

        try:
            record = self._registry.resolve_model(model_id)
            cfg = record.config

            # Preprocess tensors off the event loop
            img_tensors = [preprocess_image(s.image, cfg.input_size) for s in samples]
            mask_tensors = [preprocess_mask(s.mask, cfg.input_size) for s in samples]

            indices = list(range(len(samples)))
            rng = random.Random(params.seed)
            rng.shuffle(indices)

            if params.val_split > 0.0 and len(indices) >= 2:
                val_count = max(1, int(round(len(indices) * params.val_split)))
                val_count = min(val_count, len(indices) - 1)
                val_indices = indices[:val_count]
                train_indices = indices[val_count:]
            else:
                val_indices = []
                train_indices = indices

            model = UNetModel(cfg)
            if not params.reset_weights:
                state_dict = self._registry.load_state_dict(model_id, map_location="cpu")
                model.load_state_dict(state_dict)
            model = model.to(self._device)

            optimizer = optim.Adam(model.parameters(), lr=params.learning_rate)

            best_metric = -1.0
            best_loss = float("inf")
            best_state: dict[str, Any] | None = None

            for epoch in range(1, params.epochs + 1):
                if job.cancel_event.is_set():
                    self._finish_cancelled(job)
                    return

                rng.shuffle(train_indices)
                model.train()

                train_loss_sum = 0.0
                train_dice_sum = 0.0
                train_batches = 0

                for batch_start in range(0, len(train_indices), params.batch_size):
                    if job.cancel_event.is_set():
                        self._finish_cancelled(job)
                        return

                    batch_ids = train_indices[batch_start : batch_start + params.batch_size]
                    batch_imgs = torch.stack([img_tensors[i] for i in batch_ids]).to(self._device)
                    batch_masks = torch.stack([mask_tensors[i] for i in batch_ids]).to(self._device)

                    optimizer.zero_grad()

                    # BatchNorm2d only fails if N * H * W <= 1 (1x1 spatial feature maps).
                    # For normal image tensors (H, W >= 16), keeping BN in train mode even for
                    # single-sample batches lets activations normalize and running stats adapt.
                    spatial_degenerate = (
                        batch_imgs.shape[0] * batch_imgs.shape[2] * batch_imgs.shape[3] <= 1
                    )
                    if spatial_degenerate:
                        _set_batchnorm_eval(model)

                    outputs = model(batch_imgs)
                    loss = bce_dice_loss(outputs, batch_masks)
                    loss.backward()
                    optimizer.step()

                    if spatial_degenerate:
                        model.train()

                    with torch.no_grad():
                        dice = dice_coefficient(outputs, batch_masks)

                    train_loss_sum += float(loss.item())
                    train_dice_sum += float(dice.item())
                    train_batches += 1

                    # Cooperative yield so live camera streaming stays responsive
                    if params.yield_interval_sec > 0:
                        time.sleep(params.yield_interval_sec)

                avg_train_loss = train_loss_sum / max(1, train_batches)
                avg_train_dice = train_dice_sum / max(1, train_batches)

                val_loss: float | None = None
                val_dice: float | None = None

                if val_indices:
                    model.eval()
                    v_loss_sum = 0.0
                    v_dice_sum = 0.0
                    v_batches = 0
                    with torch.no_grad():
                        for batch_start in range(0, len(val_indices), params.batch_size):
                            batch_ids = val_indices[batch_start : batch_start + params.batch_size]
                            batch_imgs = torch.stack([img_tensors[i] for i in batch_ids]).to(self._device)
                            batch_masks = torch.stack([mask_tensors[i] for i in batch_ids]).to(self._device)
                            outputs = model(batch_imgs)
                            v_loss_sum += float(bce_dice_loss(outputs, batch_masks).item())
                            v_dice_sum += float(dice_coefficient(outputs, batch_masks).item())
                            v_batches += 1
                    val_loss = v_loss_sum / max(1, v_batches)
                    val_dice = v_dice_sum / max(1, v_batches)

                # Track best checkpoint
                if val_dice is not None:
                    if val_dice >= best_metric:
                        best_metric = val_dice
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                else:
                    if avg_train_loss <= best_loss:
                        best_loss = avg_train_loss
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

                metrics = EpochMetrics(
                    epoch=epoch,
                    total_epochs=params.epochs,
                    train_loss=avg_train_loss,
                    train_dice=avg_train_dice,
                    val_loss=val_loss,
                    val_dice=val_dice,
                    elapsed_sec=round(time.monotonic() - start_monotonic, 3),
                )

                with self._lock:
                    job.snapshot.current_epoch = epoch
                    job.snapshot.history.append(metrics)
                    self._notify_subscribers_locked(job, self._clone_snapshot(job.snapshot))

            if job.cancel_event.is_set():
                self._finish_cancelled(job)
                return

            if best_state is not None:
                model.load_state_dict(best_state)

            # Calibrate BatchNorm2d running stats across the training set so eval-mode
            # inference matches training predictions accurately even after short live-training runs.
            _calibrate_batchnorm_stats(
                model=model,
                img_tensors=img_tensors,
                indices=train_indices,
                batch_size=params.batch_size,
                device=self._device,
            )

            final_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            completed_iso = _utc_now_iso()
            last_metrics = job.snapshot.history[-1]
            run_summary = TrainingRunSummary(
                job_id=str(job_id),
                started_at=started_iso,
                completed_at=completed_iso,
                epochs=params.epochs,
                sample_count=len(samples),
                final_train_loss=last_metrics.train_loss,
                final_train_dice=last_metrics.train_dice,
                final_val_loss=last_metrics.val_loss,
                final_val_dice=last_metrics.val_dice,
                dataset_id=params.dataset_id,
                dataset_name=params.dataset_name,
                reset_weights=params.reset_weights,
            )

            self._registry.save_weights_atomic(
                model_id=model_id,
                state_dict=final_state,
                run_summary=run_summary,
            )

            with self._lock:
                job.snapshot.status = TrainingJobStatus.COMPLETED
                job.snapshot.completed_at = completed_iso
                self._active_models.discard(model_id)
                job.done_event.set()
                self._notify_subscribers_locked(
                    job,
                    self._clone_snapshot(job.snapshot),
                    close=True,
                )

        except Exception as exc:
            logger.exception("Training job %s failed", job_id)
            with self._lock:
                job.snapshot.status = TrainingJobStatus.FAILED
                job.snapshot.completed_at = _utc_now_iso()
                job.snapshot.error = str(exc)
                self._active_models.discard(job.snapshot.model_id)
                job.done_event.set()
                self._notify_subscribers_locked(
                    job,
                    self._clone_snapshot(job.snapshot),
                    close=True,
                )
        finally:
            # Release GPU/unified RAM promptly after every training job (critical on Jetson 8 GB)
            del model, optimizer, img_tensors, mask_tensors
            release_torch_memory()

    def _finish_cancelled(self, job: _InternalJob) -> None:
        with self._lock:
            job.snapshot.status = TrainingJobStatus.CANCELLED
            job.snapshot.completed_at = _utc_now_iso()
            self._active_models.discard(job.snapshot.model_id)
            job.done_event.set()
            self._notify_subscribers_locked(
                job,
                self._clone_snapshot(job.snapshot),
                close=True,
            )

    def _notify_subscribers_locked(
        self,
        job: _InternalJob,
        snapshot: TrainingJobSnapshot,
        close: bool = False,
    ) -> None:
        for sub in list(job.subscribers):
            self._push_to_subscriber(sub, snapshot)
            if close:
                self._push_to_subscriber(sub, None)

    def _push_to_subscriber(
        self,
        sub: TrainingSubscriber,
        item: TrainingJobSnapshot | None,
    ) -> None:
        loop = sub.event_loop or self._loop
        if loop is not None and loop.is_running():
            loop.call_soon_threadsafe(self._try_put_nowait, sub.queue, item)
        else:
            self._try_put_nowait(sub.queue, item)

    @staticmethod
    def _try_put_nowait(queue: Queue, item: Any) -> None:
        try:
            queue.put_nowait(item)
        except QueueFull:
            try:
                queue.get_nowait()
                queue.put_nowait(item)
            except Exception:
                pass

    @staticmethod
    def _clone_snapshot(snapshot: TrainingJobSnapshot) -> TrainingJobSnapshot:
        return TrainingJobSnapshot(
            job_id=snapshot.job_id,
            model_id=snapshot.model_id,
            model_name=snapshot.model_name,
            status=snapshot.status,
            current_epoch=snapshot.current_epoch,
            total_epochs=snapshot.total_epochs,
            sample_count=snapshot.sample_count,
            dataset_id=snapshot.dataset_id,
            dataset_name=snapshot.dataset_name,
            created_at=snapshot.created_at,
            started_at=snapshot.started_at,
            completed_at=snapshot.completed_at,
            history=list(snapshot.history),
            error=snapshot.error,
        )


def _set_batchnorm_eval(module: nn.Module) -> None:
    for m in module.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()


def _calibrate_batchnorm_stats(
    model: nn.Module,
    img_tensors: list[torch.Tensor],
    indices: list[int],
    batch_size: int,
    device: torch.device,
) -> None:
    """Recompute exact BatchNorm2d running mean/var over training samples before saving."""
    bn_layers = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    if not bn_layers or not indices:
        return

    saved_momenta = [bn.momentum for bn in bn_layers]
    for bn in bn_layers:
        bn.reset_running_stats()
        bn.momentum = None  # cumulative moving average

    model.train()
    try:
        with torch.no_grad():
            for batch_start in range(0, len(indices), max(1, batch_size)):
                batch_ids = indices[batch_start : batch_start + max(1, batch_size)]
                batch_imgs = torch.stack([img_tensors[i] for i in batch_ids]).to(device)
                model(batch_imgs)
    finally:
        for bn, momentum in zip(bn_layers, saved_momenta):
            bn.momentum = momentum
        model.eval()
