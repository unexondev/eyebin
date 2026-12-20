import threading

import numpy as np
import pytest
import torch

from ..training.registry import (
    ModelAlreadyExistsError,
    ModelNotFoundError,
    ModelRegistry,
    TrainingRunSummary,
)
from ..training.unet import UNetConfig, UNetModel


def test_registry_crud_and_persistence(tmp_path):
    reg = ModelRegistry(root_dir=tmp_path)
    assert reg.list_models() == []

    m1 = reg.create_model(
        name="Morning-Bin-UNet",
        description="Trained on morning snapshots",
        config=UNetConfig(base_channels=8, input_size=32),
        tags=["morning", "waste"],
    )
    m2 = reg.create_model(
        name="Night-Bin-UNet",
        description="Trained on night snapshots",
        config=UNetConfig(base_channels=16, input_size=64),
    )

    assert len(reg.list_models()) == 2
    assert reg.get_model(m1.id).name == "Morning-Bin-UNet"
    assert reg.get_model_by_name("night-bin-unet").id == m2.id

    with pytest.raises(ModelAlreadyExistsError):
        reg.create_model(name="morning-bin-unet")

    # Reload registry from disk to verify portability and persistence
    reg_reloaded = ModelRegistry(root_dir=tmp_path)
    assert len(reg_reloaded.list_models()) == 2
    reloaded_m1 = reg_reloaded.resolve_model("Morning-Bin-UNet")
    assert reloaded_m1.id == m1.id
    assert reloaded_m1.config == UNetConfig(base_channels=8, input_size=32)

    reg_reloaded.delete_model(m1.id)
    assert reg_reloaded.get_model(m1.id) is None
    with pytest.raises(ModelNotFoundError):
        reg_reloaded.delete_model(m1.id)


def test_registry_atomic_checkpoint_and_scripting_runtime(tmp_path):
    reg = ModelRegistry(root_dir=tmp_path)
    rec = reg.create_model(
        name="Scriptable-UNet",
        config=UNetConfig(base_channels=8, input_size=32),
    )

    # Simulate concurrent script reads while atomic checkpoint writes happen
    errors: list[Exception] = []
    stop_event = threading.Event()
    dummy_img = np.random.randint(0, 255, size=(32, 32, 3), dtype=np.uint8)

    def reader():
        while not stop_event.is_set():
            try:
                runtime = reg.load_runtime_model("Scriptable-UNet", device="cpu")
                mask = runtime.predict(dummy_img)
                assert mask.shape == (32, 32)
            except Exception as exc:
                errors.append(exc)
                return

    th = threading.Thread(target=reader, daemon=True)
    th.start()

    try:
        for i in range(5):
            model = UNetModel(rec.config)
            summary = TrainingRunSummary(
                job_id=f"job-{i}",
                started_at="2026-01-01T00:00:00+00:00",
                completed_at="2026-01-01T00:01:00+00:00",
                epochs=2,
                sample_count=4,
                final_train_loss=0.5 / (i + 1),
                final_train_dice=0.8,
                dataset_name=f"dataset-{i}",
            )
            updated = reg.save_weights_atomic(rec.id, model.state_dict(), summary)
            assert updated.version == i + 1
    finally:
        stop_event.set()
        th.join(timeout=5.0)

    assert not errors
    final_rec = reg.get_model(rec.id)
    assert final_rec.version == 5
    assert len(final_rec.training_history) == 5
