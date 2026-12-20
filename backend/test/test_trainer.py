import asyncio
import threading
import time

import numpy as np
import pytest
import torch

from comcam.stream import Stream

from ..training.registry import ModelBusyError, ModelRegistry
from ..training.trainer import (
    TrainingHyperparams,
    TrainingJobStatus,
    TrainingManager,
    TrainingSample,
)
from ..training.unet import UNetConfig
from ..util.broadcast import BroadcastManager, BroadcastOptions


@pytest.fixture
def event_loop():
    """Dedicated background asyncio event loop (mirrors backend/test/broadcast.py)."""
    loop = asyncio.new_event_loop()
    th_loop = threading.Thread(target=loop.run_forever, daemon=True)
    th_loop.start()

    yield loop

    async def cleanup():
        current = asyncio.current_task()
        tasks = [task for task in asyncio.all_tasks() if task is not current]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    asyncio.run_coroutine_threadsafe(cleanup(), loop).result()
    loop.call_soon_threadsafe(loop.stop)
    th_loop.join()
    loop.close()


def _make_synthetic_samples(count: int, pattern: str = "center", size: int = 32) -> list[TrainingSample]:
    samples: list[TrainingSample] = []
    for i in range(count):
        img = np.zeros((size, size, 3), dtype=np.uint8)
        mask = np.zeros((size, size), dtype=np.uint8)
        if pattern == "center":
            img[8:24, 8:24, :] = 200 + (i % 30)
            mask[8:24, 8:24] = 255
        else:
            img[:16, :16, 1] = 220
            mask[:16, :16] = 255
        samples.append(TrainingSample(image=img, mask=mask))
    return samples


def test_live_training_runs_concurrently_with_broadcast_stream(tmp_path, event_loop):
    """
    Core live-training guarantee: camera frames continue to broadcast via
    BroadcastManager without blocking while a U-Net model trains in the background.
    """
    bc_mgr = BroadcastManager(event_loop=event_loop, options=BroadcastOptions())
    stream = Stream()
    bc_mgr.mount(stream)
    stream_sub = bc_mgr.subscribe(stream)
    bc_mgr.wait_subscribers_synced(stream)

    registry = ModelRegistry(root_dir=tmp_path)
    model_rec = registry.create_model(
        name="Live-Field-UNet",
        config=UNetConfig(base_channels=8, input_size=32),
    )

    trainer = TrainingManager(
        registry=registry,
        event_loop=event_loop,
        max_workers=1,
        device="cpu",
    )

    try:
        samples = _make_synthetic_samples(4, pattern="center")
        initial_weights = {
            k: v.clone()
            for k, v in registry.load_state_dict(model_rec.id).items()
        }

        job = trainer.start_training(
            model_id=model_rec.id,
            samples=samples,
            params=TrainingHyperparams(
                epochs=4,
                batch_size=2,
                learning_rate=1e-3,
                val_split=0.25,
                dataset_name="field-batch-1",
                yield_interval_sec=0.005,
            ),
        )
        progress_sub = trainer.subscribe(job.job_id)

        # While training is running, push live camera frames and confirm timely delivery
        frames_received = 0
        for idx in range(5):
            frame = np.asarray([idx, idx + 1, idx + 2], dtype=np.ubyte)
            stream.put(frame)
            received = asyncio.run_coroutine_threadsafe(
                stream_sub.wait(timeout_ms=2000),
                event_loop,
            ).result(timeout=3.0)
            assert received == frame.tobytes()
            frames_received += 1

        assert frames_received == 5

        final_job = trainer.wait_for_job(job.job_id, timeout_sec=30.0)
        assert final_job is not None
        assert final_job.status == TrainingJobStatus.COMPLETED
        assert final_job.current_epoch == 4
        assert len(final_job.history) == 4
        assert final_job.history[-1].val_dice is not None

        # Verify model weights were updated & persisted atomically
        updated_rec = registry.get_model(model_rec.id)
        assert updated_rec.version == 1
        assert len(updated_rec.training_history) == 1
        assert updated_rec.training_history[0].dataset_name == "field-batch-1"

        new_weights = registry.load_state_dict(model_rec.id)
        changed = any(
            not torch.equal(initial_weights[k], new_weights[k])
            for k in initial_weights
            if initial_weights[k].is_floating_point()
        )
        assert changed

        # Confirm progress subscriber received updates
        async def drain_progress():
            events = []
            while True:
                ev = await progress_sub.wait(timeout_ms=1000)
                if ev is None:
                    break
                events.append(ev)
                if ev.status == TrainingJobStatus.COMPLETED:
                    break
            return events

        events = asyncio.run_coroutine_threadsafe(
            drain_progress(),
            event_loop,
        ).result(timeout=5.0)
        assert len(events) >= 1
        assert events[-1].status == TrainingJobStatus.COMPLETED
    finally:
        trainer.shutdown(wait=True)
        bc_mgr.unmount(stream)


def test_multiple_models_trained_on_separate_datasets_independently(tmp_path, event_loop):
    """
    Portable multi-model design: 3 independent models trained on distinct datasets
    maintain isolated weights, configs, and training histories.
    """
    registry = ModelRegistry(root_dir=tmp_path)
    trainer = TrainingManager(
        registry=registry,
        event_loop=event_loop,
        max_workers=1,
        device="cpu",
    )

    try:
        m_a = registry.create_model(name="Model-A", config=UNetConfig(base_channels=8, input_size=32))
        m_b = registry.create_model(name="Model-B", config=UNetConfig(base_channels=8, input_size=32))
        m_c = registry.create_model(name="Model-C", config=UNetConfig(base_channels=12, input_size=32))

        ds_a = _make_synthetic_samples(2, pattern="center")
        ds_b = _make_synthetic_samples(3, pattern="corner")
        ds_c = _make_synthetic_samples(1, pattern="center")  # single-sample BatchNorm safety test!

        j_a = trainer.start_training(
            m_a.id, ds_a, TrainingHyperparams(epochs=2, batch_size=2, val_split=0.0, dataset_name="DS-Morning")
        )
        j_b = trainer.start_training(
            m_b.id, ds_b, TrainingHyperparams(epochs=2, batch_size=2, val_split=0.3, dataset_name="DS-Noon")
        )
        j_c = trainer.start_training(
            m_c.id, ds_c, TrainingHyperparams(epochs=2, batch_size=1, val_split=0.0, dataset_name="DS-Single")
        )

        for j in (j_a, j_b, j_c):
            res = trainer.wait_for_job(j.job_id, timeout_sec=30.0)
            assert res.status == TrainingJobStatus.COMPLETED

        rec_a = registry.get_model(m_a.id)
        rec_b = registry.get_model(m_b.id)
        rec_c = registry.get_model(m_c.id)

        assert rec_a.version == 1 and rec_a.training_history[0].dataset_name == "DS-Morning"
        assert rec_b.version == 1 and rec_b.training_history[0].dataset_name == "DS-Noon"
        assert rec_c.version == 1 and rec_c.training_history[0].dataset_name == "DS-Single"

        # Continual live-training round 2 on Model-A increments version without touching B or C
        j_a2 = trainer.start_training(
            m_a.id, ds_b, TrainingHyperparams(epochs=2, batch_size=2, val_split=0.0, reset_weights=False, dataset_name="DS-Evening")
        )
        res_a2 = trainer.wait_for_job(j_a2.job_id, timeout_sec=30.0)
        assert res_a2.status == TrainingJobStatus.COMPLETED

        assert registry.get_model(m_a.id).version == 2
        assert len(registry.get_model(m_a.id).training_history) == 2
        assert registry.get_model(m_b.id).version == 1
        assert registry.get_model(m_c.id).version == 1
    finally:
        trainer.shutdown(wait=True)


def test_training_cancellation_and_busy_model_protection(tmp_path, event_loop):
    registry = ModelRegistry(root_dir=tmp_path)
    model_rec = registry.create_model(
        name="Cancellable-UNet",
        config=UNetConfig(base_channels=8, input_size=32),
    )
    trainer = TrainingManager(
        registry=registry,
        event_loop=event_loop,
        max_workers=1,
        device="cpu",
    )

    try:
        samples = _make_synthetic_samples(4)
        job = trainer.start_training(
            model_rec.id,
            samples,
            TrainingHyperparams(epochs=50, batch_size=1, val_split=0.0, yield_interval_sec=0.02),
        )

        # Duplicate training on same model must be rejected with ModelBusyError
        with pytest.raises(ModelBusyError):
            trainer.start_training(model_rec.id, samples, TrainingHyperparams(epochs=1))

        time.sleep(0.05)
        trainer.cancel_job(job.job_id)
        final_job = trainer.wait_for_job(job.job_id, timeout_sec=10.0)

        assert final_job.status == TrainingJobStatus.CANCELLED
        # Cancelled training must not corrupt or bump model version
        assert registry.get_model(model_rec.id).version == 0
        assert trainer.is_model_busy(model_rec.id) is False
    finally:
        trainer.shutdown(wait=True)


def test_single_sample_small_mask_does_not_collapse_to_zero(tmp_path, event_loop):
    """
    Regression test: training on 1 snapshot with a sparse foreground mask (~2% area)
    must not collapse to 0.0% foreground prediction in eval mode.
    """
    torch.manual_seed(0)
    registry = ModelRegistry(root_dir=tmp_path)
    model_rec = registry.create_model(
        name="Small-Mask-Single-UNet",
        config=UNetConfig(base_channels=8, input_size=64),
    )
    trainer = TrainingManager(
        registry=registry,
        event_loop=event_loop,
        max_workers=1,
        device="cpu",
    )

    try:
        rng = np.random.default_rng(0)
        img = rng.integers(10, 80, size=(64, 64, 3), dtype=np.uint8)
        mask = np.zeros((64, 64), dtype=np.uint8)
        # Small foreground object (~2.4% of pixels)
        img[26:36, 26:36, :] = 240
        mask[26:36, 26:36] = 255

        job = trainer.start_training(
            model_rec.id,
            [TrainingSample(image=img, mask=mask)],
            TrainingHyperparams(
                epochs=25,
                batch_size=1,
                learning_rate=3e-3,
                val_split=0.0,
                yield_interval_sec=0.0,
            ),
        )
        final_job = trainer.wait_for_job(job.job_id, timeout_sec=30.0)
        assert final_job.status == TrainingJobStatus.COMPLETED

        runtime = registry.load_runtime_model(model_rec.id, device="cpu")
        pred_mask = runtime.predict(img, threshold=0.5)
        assert pred_mask.any(), "Predicted mask collapsed to all zeros"
        assert pred_mask[30, 30] is np.True_
    finally:
        trainer.shutdown(wait=True)
