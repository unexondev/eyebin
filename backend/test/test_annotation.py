import numpy as np
import pytest

from ..training.factory import MaskService, MockMaskGenerator


def test_mask_service_positive_negative_and_iterative_refinement():
    service = MaskService(generator=MockMaskGenerator(radius_ratio=0.2), max_sessions=4)
    img = np.zeros((100, 100, 3), dtype=np.uint8)

    # 1. Positive point creates a foreground region around (50, 50)
    sid, pred1 = service.generate_mask(
        image=img,
        include_points=[(50, 50)],
        exclude_points=[],
    )
    assert pred1.mask.shape == (100, 100)
    assert pred1.mask[50, 50] is np.True_
    assert pred1.coverage_ratio > 0.0
    assert service.active_session_count() == 1

    # 2. Iterative refinement on same session (superset of points + negative point carves out center)
    sid2, pred2 = service.generate_mask(
        image=img,
        include_points=[(50, 50)],
        exclude_points=[(50, 50)],
        session_id=sid,
    )
    assert sid2 == sid
    assert pred2.mask[50, 50] is np.False_
    assert pred2.coverage_ratio < pred1.coverage_ratio

    # 3. Removing a previous point resets stale logits automatically
    _, pred_removed = service.generate_mask(
        image=img,
        include_points=[(15, 15)],
        exclude_points=[],
        session_id=sid,
    )
    assert pred_removed.mask[15, 15] is np.True_
    assert pred_removed.mask[50, 50] is np.False_

    # 4. Explicit reset_logits also ignores prior region
    _, pred3 = service.generate_mask(
        image=img,
        include_points=[(85, 85)],
        exclude_points=[],
        session_id=sid,
        reset_logits=True,
    )
    assert pred3.mask[85, 85] is np.True_
    assert pred3.mask[15, 15] is np.False_

    assert service.clear_session(sid) is True
    assert service.active_session_count() == 0


def test_decode_image_bytes_applies_exif_orientation():
    from io import BytesIO
    from PIL import Image
    from ..training.unet import decode_image_bytes

    # Create a 60x30 landscape image with EXIF Orientation=6 (90 deg CW -> 30x60 portrait)
    img = Image.new("RGB", (60, 30), color=(20, 40, 60))
    exif = img.getexif()
    exif[274] = 6  # Orientation: Rotate 90 CW
    buf = BytesIO()
    img.save(buf, format="JPEG", exif=exif)

    decoded = decode_image_bytes(buf.getvalue())
    assert decoded.shape == (60, 30, 3)  # height=60, width=30 after EXIF transpose
    assert decoded.flags.writeable is True


def test_mask_service_logs_warning_when_using_mock_generator(caplog):
    import logging

    img = np.zeros((64, 64, 3), dtype=np.uint8)
    with caplog.at_level(logging.WARNING, logger="backend.training.factory"):
        service = MaskService(generator=MockMaskGenerator())
        service.generate_mask(image=img, include_points=[(32, 32)], exclude_points=[])

    messages = [rec.getMessage() for rec in caplog.records if rec.levelno == logging.WARNING]
    assert any("MockMaskGenerator" in msg for msg in messages)
    assert any("Generating mask with MockMaskGenerator" in msg for msg in messages)


def test_sam2_torch_jit_script_compat_shim(monkeypatch):
    import torch
    from ..training.factory import _ensure_sam2_torch_compat

    monkeypatch.delattr(torch.jit, "script", raising=False)
    assert not hasattr(torch.jit, "script")

    _ensure_sam2_torch_compat()
    assert hasattr(torch.jit, "script")

    sentinel = object()
    assert torch.jit.script(sentinel) is sentinel


def test_mask_service_rejects_empty_points_and_clamps_bounds():
    service = MaskService(generator=MockMaskGenerator())
    img = np.zeros((64, 64, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        service.generate_mask(image=img, include_points=[], exclude_points=[])

    # Out-of-bounds points are clamped safely instead of crashing
    _, pred = service.generate_mask(
        image=img,
        include_points=[(-10, 999)],
        exclude_points=[],
    )
    assert pred.mask.shape == (64, 64)
    assert pred.mask[63, 0] is np.True_


def test_mock_mask_generator_caps_logit_memory_on_large_images():
    gen = MockMaskGenerator(max_logit_dim=128)
    large_img = np.zeros((1024, 2048, 3), dtype=np.uint8)

    pred = gen.predict(large_img, include_points=[(1024, 512)], exclude_points=[])
    assert pred.mask.shape == (1024, 2048)
    assert pred.mask[512, 1024] is np.True_
    assert pred.logits is not None
    assert max(pred.logits.shape) <= 128


def test_mask_service_unloads_sam2_when_last_session_cleared(monkeypatch):
    from ..training.factory import MaskPrediction, SAM2MaskGenerator

    gen = SAM2MaskGenerator()
    unload_calls = []
    monkeypatch.setattr(gen, "unload", lambda: unload_calls.append(True))
    monkeypatch.setattr(
        gen,
        "predict",
        lambda image, include_points, exclude_points, logit_init=None, image_digest=None: MaskPrediction(
            mask=np.ones(image.shape[:2], dtype=np.bool_),
            score=0.9,
            coverage_ratio=1.0,
            logits=None,
            generator="sam2",
        ),
    )

    service = MaskService(generator=gen)
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    sid1, _ = service.generate_mask(img, [(10, 10)], [])
    sid2, _ = service.generate_mask(img, [(12, 12)], [])

    # Clearing first session while another is active must not unload yet
    service.clear_session(sid1)
    assert unload_calls == []

    # Clearing the last active session always unloads SAM-2 to reclaim memory
    service.clear_session(sid2)
    assert unload_calls == [True]
