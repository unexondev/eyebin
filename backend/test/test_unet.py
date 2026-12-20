from pathlib import Path

import numpy as np
import pytest
import torch

from ..training.unet import (
    UNetConfig,
    UNetModel,
    UNetRuntime,
    bce_dice_loss,
    decode_image_bytes,
    decode_mask_bytes,
    dice_coefficient,
    encode_mask_overlay_png,
    encode_mask_png,
    mask_coverage_ratio,
)


def test_unet_config_validation():
    cfg = UNetConfig(in_channels=3, out_channels=1, base_channels=16, input_size=64)
    assert UNetConfig.from_dict(cfg.to_dict()) == cfg

    with pytest.raises(ValueError):
        UNetConfig(input_size=65)  # not divisible by 4

    with pytest.raises(ValueError):
        UNetConfig(base_channels=2)


def test_unet_forward_and_loss_bounds():
    cfg = UNetConfig(base_channels=8, input_size=32)
    model = UNetModel(cfg)

    x = torch.rand(2, 3, 32, 32)
    y = (torch.rand(2, 1, 32, 32) > 0.5).float()

    pred = model(x)
    assert pred.shape == (2, 1, 32, 32)
    assert float(pred.detach().min()) >= 0.0
    assert float(pred.detach().max()) <= 1.0

    loss = bce_dice_loss(pred, y)
    assert torch.isfinite(loss)
    assert float(loss.detach()) >= 0.0

    perfect_dice = dice_coefficient(y, y)
    assert float(perfect_dice) == pytest.approx(1.0, abs=1e-4)


def test_unet_runtime_predict_preserves_original_resolution():
    cfg = UNetConfig(base_channels=8, input_size=32)
    model = UNetModel(cfg)
    runtime = UNetRuntime(model=model, device="cpu")

    img = np.random.randint(0, 255, size=(48, 80, 3), dtype=np.uint8)
    proba = runtime.predict_proba(img)
    mask = runtime.predict(img, threshold=0.5)

    assert proba.shape == (48, 80)
    assert proba.dtype == np.float32
    assert mask.shape == (48, 80)
    assert mask.dtype == np.bool_
    assert 0.0 <= mask_coverage_ratio(mask) <= 1.0


def test_mask_png_roundtrip():
    mask = np.zeros((32, 40), dtype=np.bool_)
    mask[8:24, 10:30] = True

    png = encode_mask_png(mask)
    decoded = decode_mask_bytes(png)

    assert decoded.shape == (32, 40)
    assert np.array_equal(decoded > 127, mask)


def test_mask_overlay_png_preserves_aspect_ratio_and_transparency():
    from io import BytesIO
    from PIL import Image

    mask = np.zeros((32, 32), dtype=np.bool_)
    mask[8:24, 8:24] = True

    # 1280x720 (16:9) -> capped at max_dim=256 => 256x144 RGBA PNG
    png = encode_mask_overlay_png(mask, target_hw=(720, 1280), max_dim=256)
    with Image.open(BytesIO(png)) as img:
        assert img.mode == "RGBA"
        assert img.size == (256, 144)
        arr = np.asarray(img)
        assert arr[0, 0, 3] == 0        # background is fully transparent
        assert arr[72, 128, 3] > 0      # foreground is visible
        assert arr[72, 128, 1] > arr[72, 128, 0]  # green channel dominant


def test_image_bytes_decode():
    from io import BytesIO
    from PIL import Image

    arr = np.full((24, 36, 3), 120, dtype=np.uint8)
    buf = BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    decoded = decode_image_bytes(buf.getvalue())

    assert decoded.shape == (24, 36, 3)
    assert np.array_equal(decoded, arr)


def test_legacy_checkpoint_compatibility():
    """Verify UNetModel matches the existing EyeBin trained checkpoint if present."""
    ckpt = Path(__file__).resolve().parents[2] / "models" / "en_iyi_unet_modeli.pth"
    if not ckpt.is_file():
        pytest.skip("Legacy checkpoint not present")

    model = UNetModel(UNetConfig(base_channels=64, input_size=256))
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(state)

    runtime = UNetRuntime(model=model, device="cpu")
    dummy = np.zeros((64, 64, 3), dtype=np.uint8)
    mask = runtime.predict(dummy)
    assert mask.shape == (64, 64)
