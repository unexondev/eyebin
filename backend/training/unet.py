from __future__ import annotations

from dataclasses import asdict, dataclass
import gc
from io import BytesIO
from typing import Any
from uuid import UUID

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps
import torch
import torch.nn as nn


@dataclass(frozen=True)
class UNetConfig:
    """Portable configuration for EyeBin's U-Net segmentation architecture."""

    in_channels: int = 3
    out_channels: int = 1
    base_channels: int = 64
    input_size: int = 256

    def __post_init__(self) -> None:
        if self.in_channels < 1:
            raise ValueError("in_channels must be >= 1")
        if self.out_channels < 1:
            raise ValueError("out_channels must be >= 1")
        if self.base_channels < 4:
            raise ValueError("base_channels must be >= 4")
        if self.input_size < 16 or self.input_size % 4 != 0:
            raise ValueError("input_size must be >= 16 and divisible by 4")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> UNetConfig:
        return cls(
            in_channels=int(data.get("in_channels", 3)),
            out_channels=int(data.get("out_channels", 1)),
            base_channels=int(data.get("base_channels", 64)),
            input_size=int(data.get("input_size", 256)),
        )


def _conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(),
        nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(),
    )


class UNetModel(nn.Module):
    """
    Compact U-Net segmentation model compatible with EyeBin's trained checkpoints
    (enc1 / enc2 / bottleneck / up2 / dec2 / up1 / dec1 / final).
    """

    def __init__(self, config: UNetConfig | None = None):
        super().__init__()
        self.config = config or UNetConfig()
        c = self.config.base_channels

        self.enc1 = _conv_block(self.config.in_channels, c)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.enc2 = _conv_block(c, c * 2)
        self.pool2 = nn.MaxPool2d(2, 2)

        self.bottleneck = _conv_block(c * 2, c * 4)

        self.up2 = nn.ConvTranspose2d(c * 4, c * 2, kernel_size=2, stride=2)
        self.dec2 = _conv_block(c * 4, c * 2)
        self.up1 = nn.ConvTranspose2d(c * 2, c, kernel_size=2, stride=2)
        self.dec1 = _conv_block(c * 2, c)

        self.final = nn.Conv2d(c, self.config.out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        b = self.bottleneck(self.pool2(e2))

        d2 = self.up2(b)
        d2 = torch.cat((d2, e2), dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = torch.cat((d1, e1), dim=1)
        d1 = self.dec1(d1)

        return torch.sigmoid(self.final(d1))


def bce_dice_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    smooth: float = 1e-5,
    max_pos_weight: float = 25.0,
) -> torch.Tensor:
    """
    Class-balanced Binary Cross-Entropy + Dice loss for segmentation.

    Dynamically weights foreground pixels (`pos_weight = clamp(neg / pos, 1, max_pos_weight)`)
    so small objects in sparse masks (e.g. <1% of pixels) do not collapse to all-zero predictions.
    """
    pred_clamped = pred.clamp(min=1e-6, max=1.0 - 1e-6)

    pos_count = target.sum()
    if float(pos_count.detach()) > 0.0:
        neg_count = (target.numel() - pos_count).clamp(min=1.0)
        pos_weight = (neg_count / pos_count.clamp(min=1.0)).clamp(1.0, max_pos_weight)
    else:
        pos_weight = 1.0

    bce = -(
        pos_weight * target * torch.log(pred_clamped)
        + (1.0 - target) * torch.log(1.0 - pred_clamped)
    ).mean()

    intersection = (pred_clamped * target).sum()
    dice = (2.0 * intersection + smooth) / (pred_clamped.sum() + target.sum() + smooth)
    return bce + (1.0 - dice)


def dice_coefficient(
    pred: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.4,
    smooth: float = 1e-5,
) -> torch.Tensor:
    """Dice / F1 score for binary segmentation masks."""
    pred_binary = (pred > threshold).float()
    intersection = (pred_binary * target).sum()
    return (2.0 * intersection + smooth) / (pred_binary.sum() + target.sum() + smooth)


def decode_image_bytes(data: bytes) -> NDArray[np.uint8]:
    """
    Decode encoded image bytes (JPEG/PNG/etc.) into a writable RGB uint8 HxWx3 array,
    applying EXIF orientation so pixel coordinates match browser rendering 1:1.
    """
    with Image.open(BytesIO(data)) as img:
        oriented = ImageOps.exif_transpose(img)
        return np.array(oriented.convert("RGB"), dtype=np.uint8, copy=True)


def decode_mask_bytes(data: bytes) -> NDArray[np.uint8]:
    """Decode encoded mask bytes into a writable grayscale uint8 HxW array."""
    with Image.open(BytesIO(data)) as img:
        oriented = ImageOps.exif_transpose(img)
        return np.array(oriented.convert("L"), dtype=np.uint8, copy=True)


def encode_mask_png(mask: NDArray[np.bool_] | NDArray[np.uint8]) -> bytes:
    """Encode a boolean or uint8 2D mask as a grayscale PNG (0 or 255)."""
    arr = np.asarray(mask)
    if arr.ndim == 3:
        arr = arr[..., 0]
    if arr.dtype == np.bool_:
        img_arr = (arr.astype(np.uint8)) * 255
    else:
        img_arr = np.where(arr > 0, 255, 0).astype(np.uint8)
    buf = BytesIO()
    Image.fromarray(img_arr, mode="L").save(buf, format="PNG")
    return buf.getvalue()


def encode_mask_overlay_png(
    mask: NDArray[np.bool_] | NDArray[np.uint8],
    target_hw: tuple[int, int] | None = None,
    max_dim: int = 512,
    color: tuple[int, int, int] = (34, 197, 94),
    alpha: int = 135,
) -> bytes:
    """
    Encode a 2D binary mask as a compact translucent RGBA PNG whose aspect ratio
    matches `target_hw` (H, W) so browser `object-contain` overlays align 1:1 with
    live camera frames without full-HD per-frame encoding overhead.
    """
    arr = np.asarray(mask)
    if arr.ndim == 3:
        arr = arr[..., 0]
    binary = (arr > 0) if arr.dtype != np.bool_ else arr

    if target_hw is not None:
        orig_h, orig_w = target_hw
        scale = min(1.0, max_dim / max(1, max(orig_h, orig_w)))
        dst_w = max(1, int(round(orig_w * scale)))
        dst_h = max(1, int(round(orig_h * scale)))
        if binary.shape != (dst_h, dst_w):
            pil_bin = Image.fromarray(binary.astype(np.uint8) * 255, mode="L")
            pil_bin = pil_bin.resize((dst_w, dst_h), resample=Image.Resampling.NEAREST)
            binary = np.asarray(pil_bin, dtype=np.uint8) > 127

    h, w = binary.shape[:2]
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[binary] = (color[0], color[1], color[2], alpha)

    buf = BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def preprocess_image(
    image: NDArray[np.uint8] | Image.Image,
    input_size: int,
) -> torch.Tensor:
    """Convert an RGB array or PIL image into a (3, input_size, input_size) float32 tensor."""
    if isinstance(image, Image.Image):
        pil_img = image.convert("RGB")
    else:
        arr = np.asarray(image, dtype=np.uint8)
        if arr.ndim == 2:
            pil_img = Image.fromarray(arr, mode="L").convert("RGB")
        else:
            pil_img = Image.fromarray(arr[..., :3], mode="RGB")

    resized = pil_img.resize((input_size, input_size), resample=Image.Resampling.BILINEAR)
    tensor_np = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return torch.from_numpy(tensor_np)


def preprocess_mask(
    mask: NDArray[np.uint8] | NDArray[np.bool_] | Image.Image,
    input_size: int,
) -> torch.Tensor:
    """Convert a 2D mask array or PIL image into a (1, input_size, input_size) binary float32 tensor."""
    if isinstance(mask, Image.Image):
        pil_mask = mask.convert("L")
    else:
        arr = np.asarray(mask)
        if arr.ndim == 3:
            arr = arr[..., 0]
        if arr.dtype == np.bool_:
            arr = arr.astype(np.uint8) * 255
        else:
            arr = arr.astype(np.uint8)
        pil_mask = Image.fromarray(arr, mode="L")

    resized = pil_mask.resize((input_size, input_size), resample=Image.Resampling.NEAREST)
    binary = (np.asarray(resized, dtype=np.uint8) > 127).astype(np.float32)
    return torch.from_numpy(binary[None, ...])


def mask_coverage_ratio(mask: NDArray[np.bool_] | NDArray[np.uint8]) -> float:
    """Return fraction of foreground pixels in [0.0, 1.0]."""
    arr = np.asarray(mask)
    if arr.size == 0:
        return 0.0
    return float((arr > 0).sum() / arr.size)


def release_torch_memory() -> None:
    """
    Reclaim Python objects and PyTorch CUDA caching-allocator blocks.
    Essential on unified-memory devices (e.g. Jetson Orin Nano 8 GB) where
    cached CUDA memory directly reduces available system RAM.
    """
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class UNetRuntime:
    """
    Lightweight inference wrapper designed for both API preview endpoints
    and the upcoming backend Scripting environment (e.g. 3D projection pipelines).
    """

    def __init__(
        self,
        model: UNetModel,
        device: str | torch.device | None = None,
        model_id: UUID | None = None,
        model_name: str | None = None,
    ):
        if device is None:
            resolved_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            resolved_device = torch.device(device)

        self.device = resolved_device
        self.model = model.to(self.device)
        self.model.eval()
        self.config = model.config
        self.model_id = model_id
        self.model_name = model_name

    def predict_proba(self, image: NDArray[np.uint8] | Image.Image) -> NDArray[np.float32]:
        """Run inference and return a (H, W) float32 probability map matching the input image size."""
        if isinstance(image, Image.Image):
            orig_w, orig_h = image.size
        else:
            orig_h, orig_w = image.shape[:2]

        tensor = preprocess_image(image, self.config.input_size).unsqueeze(0).to(self.device)

        with torch.no_grad():
            output = self.model(tensor)[0, 0].detach().cpu().numpy()

        if output.shape != (orig_h, orig_w):
            pil_prob = Image.fromarray((output * 255.0).clip(0, 255).astype(np.uint8), mode="L")
            pil_prob = pil_prob.resize((orig_w, orig_h), resample=Image.Resampling.BILINEAR)
            return np.asarray(pil_prob, dtype=np.float32) / 255.0

        return output.astype(np.float32)

    def predict_native(
        self,
        image: NDArray[np.uint8] | Image.Image,
        threshold: float = 0.5,
    ) -> tuple[NDArray[np.bool_], tuple[int, int]]:
        """
        Fast inference for live video overlays: returns `(native_mask, (orig_h, orig_w))`
        at the model's native `input_size` without upscaling to full camera resolution.
        """
        if isinstance(image, Image.Image):
            orig_w, orig_h = image.size
        else:
            orig_h, orig_w = image.shape[:2]

        tensor = preprocess_image(image, self.config.input_size).unsqueeze(0).to(self.device)
        with torch.no_grad():
            output = self.model(tensor)[0, 0].detach().cpu().numpy()

        return (output >= threshold).astype(np.bool_), (orig_h, orig_w)

    def predict(
        self,
        image: NDArray[np.uint8] | Image.Image,
        threshold: float = 0.5,
    ) -> NDArray[np.bool_]:
        """Run inference and return a boolean segmentation mask matching the input image size."""
        proba = self.predict_proba(image)
        return (proba >= threshold).astype(np.bool_)
