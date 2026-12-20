import base64
from io import BytesIO
import json
import time

from fastapi import FastAPI
from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest

from ..routers import annotation, models, training
from ..training.factory import MaskService, MockMaskGenerator
from ..training.registry import ModelRegistry
from ..training.trainer import TrainingManager


def _make_png_bytes(width: int = 48, height: int = 48, color=(120, 180, 90)) -> bytes:
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[:, :] = color
    buf = BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def client(tmp_path):
    app = FastAPI()
    registry = ModelRegistry(root_dir=tmp_path)
    trainer = TrainingManager(registry=registry, max_workers=1, device="cpu")
    mask_service = MaskService(generator=MockMaskGenerator(radius_ratio=0.2))

    app.state.model_registry = registry
    app.state.training_manager = trainer
    app.state.mask_service = mask_service

    app.include_router(annotation.router, prefix="/api")
    app.include_router(models.router, prefix="/api")
    app.include_router(training.router, prefix="/api")

    with TestClient(app) as tc:
        yield tc

    trainer.shutdown(wait=True)


def test_end_to_end_annotate_create_model_train_and_predict(client: TestClient):
    img_bytes = _make_png_bytes(64, 64)

    # 1. Annotate snapshot with positive/negative points -> receive PNG mask
    points = [
        {"coords": [32, 32], "type": "positive"},
        {"coords": [5, 5], "type": "negative"},
    ]
    res_mask = client.post(
        "/api/annotation/mask",
        files={"image": ("snap1.png", img_bytes, "image/png")},
        data={"points": json.dumps(points)},
    )
    assert res_mask.status_code == 200
    mask_payload = res_mask.json()
    assert mask_payload["width"] == 64
    assert mask_payload["height"] == 64
    assert mask_payload["coverage_ratio"] > 0.0
    mask_bytes = base64.b64decode(mask_payload["mask_base64"])

    # Clear annotation session
    res_del_session = client.delete(f"/api/annotation/session/{mask_payload['session_id']}")
    assert res_del_session.status_code == 200

    # 2. Create a backend UNet model
    res_create = client.post(
        "/api/models",
        json={
            "name": "API-UNet-1",
            "description": "Test model via API",
            "architecture": "unet",
            "config": {"base_channels": 8, "input_size": 32},
            "tags": ["test"],
        },
    )
    assert res_create.status_code == 201
    model_data = res_create.json()
    model_id = model_data["id"]
    assert model_data["version"] == 0

    # Duplicate name returns 409
    res_dup = client.post("/api/models", json={"name": "API-UNet-1"})
    assert res_dup.status_code == 409

    # 3. Start live-training job with annotated (image, mask) pairs
    res_train = client.post(
        "/api/training/jobs",
        data={
            "model_id": model_id,
            "epochs": "3",
            "batch_size": "2",
            "learning_rate": "0.001",
            "val_split": "0.25",
            "dataset_id": "ds-1",
            "dataset_name": "Bin-Morning",
        },
        files=[
            ("images", ("snap1.png", img_bytes, "image/png")),
            ("images", ("snap2.png", _make_png_bytes(64, 64, (40, 200, 40)), "image/png")),
            ("masks", ("mask1.png", mask_bytes, "image/png")),
            ("masks", ("mask2.png", mask_bytes, "image/png")),
        ],
    )
    assert res_train.status_code == 202
    job_id = res_train.json()["job_id"]

    # Stream live updates over WebSocket until completion
    received_statuses = []
    with client.websocket_connect(f"/api/training/jobs/{job_id}/ws") as ws:
        while True:
            msg = ws.receive_json()
            received_statuses.append(msg["status"])
            if msg["status"] in ("completed", "cancelled", "failed"):
                assert msg["current_epoch"] == 3
                assert len(msg["history"]) == 3
                break

    assert "completed" in received_statuses

    # Verify model metadata reflects completed run
    res_model = client.get(f"/api/models/{model_id}")
    assert res_model.status_code == 200
    updated = res_model.json()
    assert updated["version"] == 1
    assert len(updated["training_history"]) == 1
    assert updated["training_history"][0]["dataset_name"] == "Bin-Morning"

    # 4. Run prediction preview using the newly trained model
    res_pred = client.post(
        f"/api/models/{model_id}/predict",
        files={"image": ("test.png", img_bytes, "image/png")},
        data={"threshold": "0.5"},
    )
    assert res_pred.status_code == 200
    pred_json = res_pred.json()
    assert pred_json["width"] == 64
    assert pred_json["height"] == 64
    assert 0.0 <= pred_json["coverage_ratio"] <= 1.0
    assert len(base64.b64decode(pred_json["mask_base64"])) > 0

    # 5. Delete model
    res_delete = client.delete(f"/api/models/{model_id}")
    assert res_delete.status_code == 200
    assert client.get(f"/api/models/{model_id}").status_code == 404


def test_api_validation_errors(client: TestClient):
    img_bytes = _make_png_bytes(32, 32)

    # Empty points rejected
    res = client.post(
        "/api/annotation/mask",
        files={"image": ("s.png", img_bytes, "image/png")},
        data={"points": "[]"},
    )
    assert res.status_code == 400

    # Mismatched image/mask counts rejected
    m = client.post("/api/models", json={"name": "Val-Test", "config": {"base_channels": 8, "input_size": 32}}).json()
    res_mismatch = client.post(
        "/api/training/jobs",
        data={"model_id": m["id"], "epochs": "1"},
        files=[
            ("images", ("a.png", img_bytes, "image/png")),
            ("images", ("b.png", img_bytes, "image/png")),
            ("masks", ("a.png", img_bytes, "image/png")),
        ],
    )
    assert res_mismatch.status_code == 400
