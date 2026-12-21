from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import logging
import os
import pathlib
import sys
from threading import RLock
from typing import Literal, Protocol
from uuid import UUID, uuid4

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from .unet import mask_coverage_ratio, release_torch_memory

logger = logging.getLogger(__name__)

path = pathlib.Path(__file__)
dir_prj = path.parents[2]
dir_ckpts = dir_prj.joinpath("checkpoints/")
dir_cfgs = dir_prj.joinpath("configs/")
dir_sam2_pkg = dir_prj.joinpath("third_party", "sam2")


def _ensure_sam2_on_path() -> None:
    """Allow importing the vendored `third_party/sam2` package without editable install."""
    if dir_sam2_pkg.is_dir():
        sam2_str = str(dir_sam2_pkg)
        if sam2_str not in sys.path:
            sys.path.insert(0, sam2_str)


def _ensure_sam2_torch_compat() -> None:
    """
    PyTorch 2.16+ removed `torch.jit.script`, which `third_party/sam2`'s
    `SAM2Transforms.__init__` still invokes on a plain `nn.Sequential(Resize, Normalize)`.
    Provide a safe eager passthrough when `torch.jit.script` is absent so SAM-2 runs
    without modifying the upstream submodule.
    """
    import torch

    if not hasattr(torch.jit, "script"):
        torch.jit.script = lambda obj, *args, **kwargs: obj  # type: ignore[attr-defined]


@dataclass
class MaskFactoryOptions:
    refine_iteratively: bool = True
    """When True, feeds the previous highest-scoring mask logits into subsequent predictions."""


PointCoords = list[tuple[int, int]]
MaskGeneratorKind = Literal["sam2", "mock"]


@dataclass(frozen=True)
class MaskPrediction:
    mask: NDArray[np.bool_]
    score: float
    coverage_ratio: float
    logits: NDArray[np.float32] | None = None
    generator: MaskGeneratorKind = "sam2"


class MaskGenerator(Protocol):
    """Pluggable interface for interactive point-prompted mask generation."""

    kind: MaskGeneratorKind

    def predict(
        self,
        image: NDArray[np.uint8],
        include_points: PointCoords,
        exclude_points: PointCoords,
        logit_init: NDArray[np.float32] | None = None,
        image_digest: str | None = None,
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
        _ensure_sam2_on_path()
        _ensure_sam2_torch_compat()
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        self.model = model
        self.opts = options
        self.predictor = SAM2ImagePredictor(self.model)
        self.logit_max = logit_init
        self.mask: NDArray[np.bool_] | None = None
        self.score: float = 0.0
        self._encoded_image_digest: str | None = None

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
        _ensure_sam2_on_path()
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

        if not pathlib.Path(resolved_ckpt).is_file():
            raise FileNotFoundError(
                f"SAM-2 checkpoint file not found at '{resolved_ckpt}'."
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
        self._encoded_image_digest = None
        if hasattr(self.predictor, "reset_predictor"):
            self.predictor.reset_predictor()

    def produce(
        self,
        stream_data: NDArray[np.uint8],
        include_points: PointCoords,
        exclude_points: PointCoords,
        image_digest: str | None = None,
        **predict_options,
    ) -> NDArray[np.bool_] | None:
        """
        Produces a segmentation mask using given RGB image data and positive/negative points.
        """
        prd = self.predictor
        opts = self.opts

        total_points = len(include_points) + len(exclude_points)
        if total_points <= 0:
            return None

        ndarr_pts = np.array(include_points + exclude_points, dtype=np.float32)

        # Skip expensive SAM-2 image encoder when refining the same image
        if image_digest is None or image_digest != self._encoded_image_digest:
            prd.set_image(np.ascontiguousarray(stream_data))
            self._encoded_image_digest = image_digest

        ndarr_labels = np.concatenate(
            [
                np.ones(len(include_points), dtype=np.int32),
                np.zeros(len(exclude_points), dtype=np.int32),
            ]
        )

        # SAM-2 recommendation: multimask_output=True only for a single ambiguous first click;
        # use multimask_output=False once multiple points or prior logits disambiguate the object.
        if "multimask_output" not in predict_options:
            predict_options["multimask_output"] = (
                total_points == 1 and self.logit_max is None
            )

        masks, scores, logits = prd.predict(
            point_coords=ndarr_pts,
            point_labels=ndarr_labels,
            mask_input=self.logit_max[None] if self.logit_max is not None else None,
            **predict_options,
        )

        idx_best = int(np.argmax(scores))
        mask_max: NDArray[np.float32] = masks[idx_best]
        self.mask = (mask_max > 0.0).astype(np.bool_)
        self.score = float(scores[idx_best])

        if opts.refine_iteratively:
            self.logit_max = logits[idx_best]

        return self.mask


class SAM2MaskGenerator:
    """Lazy-loading, thread-safe adapter over `MaskFactory`."""

    kind: MaskGeneratorKind = "sam2"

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
        self.device = device or os.getenv("EYEBIN_SAM2_DEVICE") or None
        self._lock = RLock()
        self._factory: MaskFactory | None = None

    def release_features(self) -> None:
        """Drop cached SAM-2 image embeddings from GPU/unified RAM."""
        with self._lock:
            if self._factory is not None:
                self._factory.reset()
        release_torch_memory()

    def unload(self) -> None:
        """Fully unload SAM-2 weights from memory (useful in low-memory / Jetson mode)."""
        with self._lock:
            if self._factory is not None:
                self._factory.reset()
                self._factory = None
        release_torch_memory()

    def availability_error(self) -> str | None:
        """Return a human-readable reason if SAM-2 cannot be loaded, or None when ready."""
        _ensure_sam2_on_path()
        try:
            import sam2  # noqa: F401
            from sam2.build_sam import build_sam2  # noqa: F401
            from sam2.sam2_image_predictor import SAM2ImagePredictor  # noqa: F401
        except Exception as exc:
            return f"{type(exc).__name__}: {exc}"

        is_abs_ckpt = pathlib.Path(self.ckpt_name_or_path).is_absolute()
        resolved_ckpt = (
            pathlib.Path(self.ckpt_name_or_path)
            if is_abs_ckpt
            else dir_ckpts.joinpath(self.ckpt_name_or_path)
        )
        if not resolved_ckpt.is_file():
            return f"Checkpoint not found at '{resolved_ckpt}'"
        return None

    def is_available(self) -> bool:
        """Return True if the SAM-2 package and configured checkpoint file exist."""
        return self.availability_error() is None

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
        image_digest: str | None = None,
    ) -> MaskPrediction:
        with self._lock:
            factory = self._ensure_loaded()
            factory.logit_max = logit_init
            mask = factory.produce(
                image,
                include_points,
                exclude_points,
                image_digest=image_digest,
            )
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
                generator="sam2",
            )


class MockMaskGenerator:
    """
    Lightweight deterministic mask generator used in explicit mock mask mode
    or unit tests when SAM-2 checkpoints or GPU are unavailable.

    Stores compact low-resolution logits (<= 256px max side, matching SAM-2)
    so high-resolution snapshots do not consume tens of MB per session.
    """

    kind: MaskGeneratorKind = "mock"

    def __init__(self, radius_ratio: float = 0.14, max_logit_dim: int = 256):
        self.radius_ratio = radius_ratio
        self.max_logit_dim = max_logit_dim

    def predict(
        self,
        image: NDArray[np.uint8],
        include_points: PointCoords,
        exclude_points: PointCoords,
        logit_init: NDArray[np.float32] | None = None,
        image_digest: str | None = None,
    ) -> MaskPrediction:
        if not include_points and not exclude_points:
            raise ValueError("At least one point is required to generate a mask.")

        h, w = image.shape[:2]
        scale = min(1.0, self.max_logit_dim / max(1, max(h, w)))
        lh = max(1, int(round(h * scale)))
        lw = max(1, int(round(w * scale)))

        yy, xx = np.ogrid[:lh, :lw]
        radius = max(4.0, min(lh, lw) * self.radius_ratio)
        r2 = radius * radius

        if logit_init is not None and logit_init.shape == (lh, lw):
            logits = logit_init.astype(np.float32).copy()
        else:
            logits = np.full((lh, lw), -1.0, dtype=np.float32)

        sx = lw / max(1, w)
        sy = lh / max(1, h)

        for x, y in include_points:
            px, py = x * sx, y * sy
            dist2 = (xx - px) ** 2 + (yy - py) ** 2
            logits = np.where(dist2 <= r2, np.maximum(logits, 2.0), logits)

        excl_r2 = (radius * 0.75) ** 2
        for x, y in exclude_points:
            px, py = x * sx, y * sy
            dist2 = (xx - px) ** 2 + (yy - py) ** 2
            logits = np.where(dist2 <= excl_r2, -2.0, logits)

        low_mask = (logits > 0.0).astype(np.bool_)
        if (lh, lw) != (h, w):
            pil_m = Image.fromarray(low_mask.astype(np.uint8) * 255, mode="L")
            pil_m = pil_m.resize((w, h), resample=Image.Resampling.NEAREST)
            mask = (np.asarray(pil_m, dtype=np.uint8) > 127).astype(np.bool_)
        else:
            mask = low_mask

        score = 0.92 if include_points else 0.5
        return MaskPrediction(
            mask=mask,
            score=score,
            coverage_ratio=mask_coverage_ratio(mask),
            logits=logits,
            generator="mock",
        )


@dataclass
class _MaskSession:
    image_digest: str
    logits: NDArray[np.float32] | None = None
    include_points: tuple[tuple[int, int], ...] = ()
    exclude_points: tuple[tuple[int, int], ...] = ()


class MaskService:
    """
    Thread-safe session manager for interactive point-based mask generation.
    Preserves per-session logits only when points are refined monotonically;
    resets logits automatically if any previous point was removed or changed.
    """

    def __init__(
        self,
        generator: MaskGenerator | None = None,
        max_sessions: int = 4,
    ):
        if generator is None:
            backend_pref = os.getenv("EYEBIN_MASK_BACKEND", "auto").strip().lower()
            mock_mode = os.getenv("MOCK_MODE", "false").lower() == "true"

            if backend_pref == "mock":
                self._generator: MaskGenerator = MockMaskGenerator()
                logger.warning(
                    "[MaskService] Using MockMaskGenerator (EYEBIN_MASK_BACKEND=mock). "
                    "Generated masks are geometric placeholders, NOT real SAM-2 output."
                )
            elif backend_pref == "sam2":
                self._generator = SAM2MaskGenerator()
                logger.info(
                    "[MaskService] Configured to use real SAM2MaskGenerator (EYEBIN_MASK_BACKEND=sam2)."
                )
            else:
                # "auto": always prefer real SAM-2 when available — even with MOCK_MODE=true
                # (which is primarily for mocking camera sensors). Fall back to MockMaskGenerator
                # only when MOCK_MODE=true and SAM-2/checkpoint is unavailable.
                sam2_gen = SAM2MaskGenerator()
                sam2_err = sam2_gen.availability_error()
                if sam2_err is None or not mock_mode:
                    self._generator = sam2_gen
                    logger.info("[MaskService] Using real SAM2MaskGenerator.")
                else:
                    logger.warning(
                        "[MaskService] Using MockMaskGenerator fallback (MOCK_MODE=true and SAM-2 unavailable: %s). "
                        "Generated masks are geometric placeholders, NOT real SAM-2 output.",
                        sam2_err,
                    )
                    self._generator = MockMaskGenerator()
        else:
            self._generator = generator
            if self._generator.kind == "mock":
                logger.warning(
                    "[MaskService] Initialized with MockMaskGenerator. "
                    "Generated masks are geometric placeholders, NOT real SAM-2 output."
                )

        self._max_sessions = max_sessions
        self._lock = RLock()
        self._sessions: OrderedDict[UUID, _MaskSession] = OrderedDict()

    @property
    def generator_kind(self) -> MaskGeneratorKind:
        return self._generator.kind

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
        clamped_inc = [
            (max(0, min(w - 1, int(round(x)))), max(0, min(h - 1, int(round(y)))))
            for x, y in include_points
        ]
        clamped_exc = [
            (max(0, min(w - 1, int(round(x)))), max(0, min(h - 1, int(round(y)))))
            for x, y in exclude_points
        ]

        inc_set = set(clamped_inc)
        exc_set = set(clamped_exc)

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
                # Reuse prior logits only when the new point set is a superset of the
                # previous points (true iterative refinement). If any point was removed
                # or moved, start fresh so stale logits never fight the current points.
                prev_inc = set(existing.include_points)
                prev_exc = set(existing.exclude_points)
                if prev_inc.issubset(inc_set) and prev_exc.issubset(exc_set):
                    logit_init = existing.logits
                self._sessions.move_to_end(resolved_id)

        if self._generator.kind == "mock":
            logger.warning(
                "[MaskService] Generating mask with MockMaskGenerator (NOT real SAM-2) "
                "for session=%s (positive=%d, negative=%d).",
                resolved_id,
                len(clamped_inc),
                len(clamped_exc),
            )

        prediction = self._generator.predict(
            image=image,
            include_points=clamped_inc,
            exclude_points=clamped_exc,
            logit_init=logit_init,
            image_digest=digest,
        )

        with self._lock:
            self._sessions[resolved_id] = _MaskSession(
                image_digest=digest,
                logits=prediction.logits,
                include_points=tuple(clamped_inc),
                exclude_points=tuple(clamped_exc),
            )
            self._sessions.move_to_end(resolved_id)
            while len(self._sessions) > self._max_sessions:
                self._sessions.popitem(last=False)

        return resolved_id, prediction

    def clear_session(self, session_id: UUID) -> bool:
        with self._lock:
            removed = self._sessions.pop(session_id, None) is not None
            empty = len(self._sessions) == 0

        if empty and isinstance(self._generator, SAM2MaskGenerator):
            if os.getenv("EYEBIN_LOW_MEMORY", "false").lower() == "true":
                self._generator.unload()
            else:
                self._generator.release_features()
        return removed

    def active_session_count(self) -> int:
        with self._lock:
            return len(self._sessions)
