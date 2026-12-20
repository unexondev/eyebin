from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import logging
import os
import pathlib
from threading import RLock
from typing import Protocol
from uuid import UUID, uuid4

import numpy as np
from numpy.typing import NDArray

from .unet import mask_coverage_ratio

logger = logging.getLogger(__name__)

path = pathlib.Path(__file__)
dir_prj = path.parents[2]
dir_ckpts = dir_prj.joinpath("checkpoints/")
dir_cfgs = dir_prj.joinpath("configs/")


@dataclass
class MaskFactoryOptions:
    refine_iteratively: bool = True
    """When True, feeds the previous highest-scoring mask logits into subsequent predictions."""


PointCoords = list[tuple[int, int]]


@dataclass(frozen=True)
class MaskPrediction:
    mask: NDArray[np.bool_]
    score: float
    coverage_ratio: float
    logits: NDArray[np.float32] | None = None


class MaskGenerator(Protocol):
    """Pluggable interface for interactive point-prompted mask generation."""

    def predict(
        self,
        image: NDArray[np.uint8],
        include_points: PointCoords,
        exclude_points: PointCoords,
        logit_init: NDArray[np.float32] | None = None,
    ) -> MaskPrediction:
        ...


class MaskFactory:
    """
    Produces segmentation masks using a pre-trained SAM-2 model given on initialization.
    """

    def __init__(
        self,
        model,
        options: MaskFactoryOptions,
        logit_init: NDArray | None = None,
    ):
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        self.model = model
        self.opts = options
        self.predictor = SAM2ImagePredictor(self.model)
        self.logit_max = logit_init
        self.mask: NDArray[np.bool_] | None = None
        self.score: float = 0.0

    @classmethod
    def create(
        cls,
        ckpt_name_or_path: str,
        cfg_path: str,
        options: MaskFactoryOptions,
        device: str | None = None,
        logit_init: NDArray | None = None,
    ) -> MaskFactory:
        """
        Create a MaskFactory instance with a SAM-2 model loaded.

        Args:
            ckpt_name_or_path: Name or full path of the checkpoint file located in `<PROJECTROOT>/checkpoints/`
            cfg_path: Path of the config file relative to the SAM-2 root directory, typically `configs/...`
        """
        import torch
        from sam2.build_sam import build_sam2

        if not device:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        is_abs_ckpt = pathlib.Path(ckpt_name_or_path).is_absolute()
        resolved_ckpt = (
            ckpt_name_or_path
            if is_abs_ckpt
            else str(dir_ckpts.joinpath(ckpt_name_or_path))
        )

        sam2_model = build_sam2(
            ckpt_path=resolved_ckpt,
            config_file=cfg_path,
            device=device,
        )

        return cls(
            model=sam2_model,
            options=options,
            logit_init=logit_init,
        )

    def get(self) -> NDArray[np.bool_] | None:
        return self.mask

    def reset(self) -> None:
        self.logit_max = None
        self.mask = None
        self.score = 0.0

    def produce(
        self,
        stream_data: NDArray[np.uint8],
        include_points: PointCoords,
        exclude_points: PointCoords,
        **predict_options,
    ) -> NDArray[np.bool_] | None:
        """
        Produces a segmentation mask using given RGB image data and positive/negative points.
        """
        prd = self.predictor
        opts = self.opts

        ndarr_pts = np.array(include_points + exclude_points, dtype=np.float32)
        if ndarr_pts.size <= 0:
            return None

        prd.set_image(stream_data)

        ndarr_labels = np.concatenate(
            [
                np.ones(len(include_points), dtype=np.int32),
                np.zeros(len(exclude_points), dtype=np.int32),
            ]
        )

        masks, scores, logits = prd.predict(
            point_coords=ndarr_pts,
            point_labels=ndarr_labels,
            mask_input=self.logit_max[None] if self.logit_max is not None else None,
            **predict_options,
        )

        idx_best = int(np.argmax(scores))
        mask_max: NDArray[np.float32] = masks[idx_best]
        self.mask = mask_max.astype(np.bool_)
        self.score = float(scores[idx_best])

        if opts.refine_iteratively:
            self.logit_max = logits[idx_best]

        return self.mask


class SAM2MaskGenerator:
    """Lazy-loading, thread-safe adapter over `MaskFactory`."""

    def __init__(
        self,
        ckpt_name_or_path: str | None = None,
        cfg_path: str | None = None,
        device: str | None = None,
    ):
        self.ckpt_name_or_path = ckpt_name_or_path or os.getenv(
            "EYEBIN_SAM2_CKPT", "sam2.1_hiera_tiny.pt"
        )
        self.cfg_path = cfg_path or os.getenv(
            "EYEBIN_SAM2_CFG", "configs/sam2.1/sam2.1_hiera_t.yaml"
        )
        self.device = device
        self._lock = RLock()
        self._factory: MaskFactory | None = None

    def _ensure_loaded(self) -> MaskFactory:
        if self._factory is None:
            self._factory = MaskFactory.create(
                ckpt_name_or_path=self.ckpt_name_or_path,
                cfg_path=self.cfg_path,
                options=MaskFactoryOptions(refine_iteratively=True),
                device=self.device,
            )
        return self._factory

    def predict(
        self,
        image: NDArray[np.uint8],
        include_points: PointCoords,
        exclude_points: PointCoords,
        logit_init: NDArray[np.float32] | None = None,
    ) -> MaskPrediction:
        with self._lock:
            factory = self._ensure_loaded()
            factory.logit_max = logit_init
            mask = factory.produce(image, include_points, exclude_points)
            if mask is None:
                raise ValueError("At least one point is required to generate a mask.")
            return MaskPrediction(
                mask=mask.copy(),
                score=factory.score,
                coverage_ratio=mask_coverage_ratio(mask),
                logits=(
                    factory.logit_max.copy()
                    if factory.logit_max is not None
                    else None
                ),
            )


class MockMaskGenerator:
    """
    Lightweight deterministic mask generator used in `MOCK_MODE` and unit tests
    when SAM-2 checkpoints or GPU are unavailable.
    """

    def __init__(self, radius_ratio: float = 0.14):
        self.radius_ratio = radius_ratio

    def predict(
        self,
        image: NDArray[np.uint8],
        include_points: PointCoords,
        exclude_points: PointCoords,
        logit_init: NDArray[np.float32] | None = None,
    ) -> MaskPrediction:
        if not include_points and not exclude_points:
            raise ValueError("At least one point is required to generate a mask.")

        h, w = image.shape[:2]
        yy, xx = np.ogrid[:h, :w]
        radius = max(8.0, min(h, w) * self.radius_ratio)
        r2 = radius * radius

        if logit_init is not None and logit_init.shape == (h, w):
            logits = logit_init.astype(np.float32).copy()
        else:
            logits = np.full((h, w), -1.0, dtype=np.float32)

        for x, y in include_points:
            dist2 = (xx - x) ** 2 + (yy - y) ** 2
            logits = np.where(dist2 <= r2, np.maximum(logits, 2.0), logits)

        excl_r2 = (radius * 0.75) ** 2
        for x, y in exclude_points:
            dist2 = (xx - x) ** 2 + (yy - y) ** 2
            logits = np.where(dist2 <= excl_r2, -2.0, logits)

        mask = (logits > 0.0).astype(np.bool_)
        score = 0.92 if include_points else 0.5
        return MaskPrediction(
            mask=mask,
            score=score,
            coverage_ratio=mask_coverage_ratio(mask),
            logits=logits,
        )


@dataclass
class _MaskSession:
    image_digest: str
    logits: NDArray[np.float32] | None = None


class MaskService:
    """
    Thread-safe session manager for interactive point-based mask generation.
    Preserves per-session logits so repeated clicks refine the same snapshot mask.
    """

    def __init__(
        self,
        generator: MaskGenerator | None = None,
        max_sessions: int = 32,
    ):
        if generator is None:
            mock_mode = os.getenv("MOCK_MODE", "false").lower() == "true"
            self._generator: MaskGenerator = (
                MockMaskGenerator() if mock_mode else SAM2MaskGenerator()
            )
        else:
            self._generator = generator
        self._max_sessions = max_sessions
        self._lock = RLock()
        self._sessions: OrderedDict[UUID, _MaskSession] = OrderedDict()

    @staticmethod
    def _hash_image(image: NDArray[np.uint8]) -> str:
        h = hashlib.blake2b(digest_size=16)
        h.update(str(image.shape).encode("ascii"))
        h.update(memoryview(np.ascontiguousarray(image)))
        return h.hexdigest()

    def generate_mask(
        self,
        image: NDArray[np.uint8],
        include_points: PointCoords,
        exclude_points: PointCoords,
        session_id: UUID | None = None,
        reset_logits: bool = False,
    ) -> tuple[UUID, MaskPrediction]:
        if not include_points and not exclude_points:
            raise ValueError("At least one positive or negative point must be provided.")

        h, w = image.shape[:2]
        clamped_inc = [(max(0, min(w - 1, int(round(x)))), max(0, min(h - 1, int(round(y))))) for x, y in include_points]
        clamped_exc = [(max(0, min(w - 1, int(round(x)))), max(0, min(h - 1, int(round(y))))) for x, y in exclude_points]

        digest = self._hash_image(image)
        logit_init: NDArray[np.float32] | None = None

        with self._lock:
            resolved_id = session_id or uuid4()
            existing = self._sessions.get(resolved_id)
            if (
                existing is not None
                and not reset_logits
                and existing.image_digest == digest
            ):
                logit_init = existing.logits
                self._sessions.move_to_end(resolved_id)

        prediction = self._generator.predict(
            image=image,
            include_points=clamped_inc,
            exclude_points=clamped_exc,
            logit_init=logit_init,
        )

        with self._lock:
            self._sessions[resolved_id] = _MaskSession(
                image_digest=digest,
                logits=prediction.logits,
            )
            self._sessions.move_to_end(resolved_id)
            while len(self._sessions) > self._max_sessions:
                self._sessions.popitem(last=False)

        return resolved_id, prediction

    def clear_session(self, session_id: UUID) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def active_session_count(self) -> int:
        with self._lock:
            return len(self._sessions)
