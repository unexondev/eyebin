from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import shutil
from threading import RLock
from typing import Any
from uuid import UUID, uuid4

import torch

from .unet import UNetConfig, UNetModel, UNetRuntime

logger = logging.getLogger(__name__)


class ModelRegistryError(Exception):
    """Base exception for ModelRegistry operations."""


class ModelNotFoundError(ModelRegistryError):
    """Raised when a model cannot be found by ID or name."""


class ModelAlreadyExistsError(ModelRegistryError):
    """Raised when attempting to create a model with a duplicate name."""


class ModelBusyError(ModelRegistryError):
    """Raised when modifying or deleting a model that is currently training."""


@dataclass
class TrainingRunSummary:
    """Portable record of a completed training run attached to a model."""

    job_id: str
    started_at: str
    completed_at: str
    epochs: int
    sample_count: int
    final_train_loss: float
    final_train_dice: float
    final_val_loss: float | None = None
    final_val_dice: float | None = None
    dataset_id: str | None = None
    dataset_name: str | None = None
    reset_weights: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrainingRunSummary:
        return cls(
            job_id=str(data["job_id"]),
            started_at=str(data["started_at"]),
            completed_at=str(data["completed_at"]),
            epochs=int(data["epochs"]),
            sample_count=int(data["sample_count"]),
            final_train_loss=float(data["final_train_loss"]),
            final_train_dice=float(data["final_train_dice"]),
            final_val_loss=(
                float(data["final_val_loss"])
                if data.get("final_val_loss") is not None
                else None
            ),
            final_val_dice=(
                float(data["final_val_dice"])
                if data.get("final_val_dice") is not None
                else None
            ),
            dataset_id=data.get("dataset_id"),
            dataset_name=data.get("dataset_name"),
            reset_weights=bool(data.get("reset_weights", False)),
        )


@dataclass
class ModelRecord:
    """Persistent metadata for a backend-managed segmentation model."""

    id: UUID
    name: str
    description: str = ""
    architecture: str = "unet"
    config: UNetConfig = field(default_factory=UNetConfig)
    version: int = 0
    created_at: str = field(default_factory=lambda: _utc_now_iso())
    updated_at: str = field(default_factory=lambda: _utc_now_iso())
    tags: list[str] = field(default_factory=list)
    training_history: list[TrainingRunSummary] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": str(self.id),
            "name": self.name,
            "description": self.description,
            "architecture": self.architecture,
            "config": self.config.to_dict(),
            "version": self.version,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "tags": list(self.tags),
            "training_history": [run.to_dict() for run in self.training_history],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelRecord:
        return cls(
            id=UUID(str(data["id"])),
            name=str(data["name"]),
            description=str(data.get("description", "")),
            architecture=str(data.get("architecture", "unet")),
            config=UNetConfig.from_dict(data.get("config", {})),
            version=int(data.get("version", 0)),
            created_at=str(data.get("created_at", _utc_now_iso())),
            updated_at=str(data.get("updated_at", _utc_now_iso())),
            tags=[str(t) for t in data.get("tags", [])],
            training_history=[
                TrainingRunSummary.from_dict(item)
                for item in data.get("training_history", [])
            ],
        )


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def default_models_dir() -> Path:
    env_dir = os.getenv("EYEBIN_MODELS_DIR")
    if env_dir:
        return Path(env_dir)
    project_root = Path(__file__).resolve().parents[2]
    return project_root / "models" / "registry"


class ModelRegistry:
    """
    Thread-safe, disk-backed registry for backend ML models.

    Each model lives in `<root_dir>/<model_id>/` with:
      - `metadata.json`: portable JSON metadata & training history
      - `weights.pt`: PyTorch state_dict updated atomically

    Designed so both the live-training pipeline and the future backend
    Scripting environment can discover and load models safely by ID or name.
    """

    METADATA_FILE = "metadata.json"
    WEIGHTS_FILE = "weights.pt"

    def __init__(self, root_dir: Path | str | None = None):
        self.root_dir = Path(root_dir) if root_dir is not None else default_models_dir()
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()
        self._model_locks: dict[UUID, RLock] = {}
        self._records: dict[UUID, ModelRecord] = {}
        self._load_existing()

    def _model_dir(self, model_id: UUID) -> Path:
        return self.root_dir / str(model_id)

    def _metadata_path(self, model_id: UUID) -> Path:
        return self._model_dir(model_id) / self.METADATA_FILE

    def _weights_path(self, model_id: UUID) -> Path:
        return self._model_dir(model_id) / self.WEIGHTS_FILE

    def _get_model_lock(self, model_id: UUID) -> RLock:
        with self._lock:
            lock = self._model_locks.get(model_id)
            if lock is None:
                lock = RLock()
                self._model_locks[model_id] = lock
            return lock

    def _load_existing(self) -> None:
        with self._lock:
            self._records.clear()
            for entry in sorted(self.root_dir.iterdir()):
                if not entry.is_dir():
                    continue
                meta_path = entry / self.METADATA_FILE
                if not meta_path.is_file():
                    continue
                try:
                    raw = json.loads(meta_path.read_text(encoding="utf-8"))
                    record = ModelRecord.from_dict(raw)
                    self._records[record.id] = record
                    self._model_locks.setdefault(record.id, RLock())
                except Exception:
                    logger.exception("Skipping invalid model directory: %s", entry)

    def _write_metadata_atomic(self, record: ModelRecord) -> None:
        model_dir = self._model_dir(record.id)
        model_dir.mkdir(parents=True, exist_ok=True)
        target = self._metadata_path(record.id)
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(record.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(tmp, target)

    def _write_weights_atomic(self, model_id: UUID, state_dict: dict[str, Any]) -> None:
        model_dir = self._model_dir(model_id)
        model_dir.mkdir(parents=True, exist_ok=True)
        target = self._weights_path(model_id)
        tmp = target.with_suffix(".pt.tmp")
        cpu_state = {
            k: v.detach().cpu() if isinstance(v, torch.Tensor) else v
            for k, v in state_dict.items()
        }
        torch.save(cpu_state, tmp)
        os.replace(tmp, target)

    def create_model(
        self,
        name: str,
        description: str = "",
        architecture: str = "unet",
        config: UNetConfig | None = None,
        tags: list[str] | None = None,
    ) -> ModelRecord:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Model name cannot be empty.")
        if architecture != "unet":
            raise ValueError(f"Unsupported architecture: {architecture}")

        cfg = config or UNetConfig()

        with self._lock:
            for existing in self._records.values():
                if existing.name.lower() == clean_name.lower():
                    raise ModelAlreadyExistsError(
                        f"A model named '{clean_name}' already exists."
                    )

            model_id = uuid4()
            now = _utc_now_iso()
            record = ModelRecord(
                id=model_id,
                name=clean_name,
                description=description.strip(),
                architecture=architecture,
                config=cfg,
                version=0,
                created_at=now,
                updated_at=now,
                tags=list(tags or []),
                training_history=[],
            )

            model = UNetModel(cfg)
            self._write_weights_atomic(model_id, model.state_dict())
            self._write_metadata_atomic(record)

            self._records[model_id] = record
            self._model_locks[model_id] = RLock()
            return self._clone_record(record)

    def list_models(self) -> list[ModelRecord]:
        with self._lock:
            records = sorted(
                self._records.values(),
                key=lambda r: r.created_at,
                reverse=True,
            )
            return [self._clone_record(r) for r in records]

    def get_model(self, model_id: UUID) -> ModelRecord | None:
        with self._lock:
            record = self._records.get(model_id)
            return self._clone_record(record) if record is not None else None

    def get_model_by_name(self, name: str) -> ModelRecord | None:
        needle = name.strip().lower()
        with self._lock:
            for record in self._records.values():
                if record.name.lower() == needle:
                    return self._clone_record(record)
            return None

    def resolve_model(self, model_id_or_name: UUID | str) -> ModelRecord:
        if isinstance(model_id_or_name, UUID):
            record = self.get_model(model_id_or_name)
        else:
            record = None
            try:
                record = self.get_model(UUID(model_id_or_name))
            except ValueError:
                pass
            if record is None:
                record = self.get_model_by_name(model_id_or_name)

        if record is None:
            raise ModelNotFoundError(f"Model not found: {model_id_or_name}")
        return record

    def delete_model(self, model_id: UUID) -> None:
        with self._lock:
            if model_id not in self._records:
                raise ModelNotFoundError(f"Model not found: {model_id}")
            model_lock = self._get_model_lock(model_id)

        with model_lock:
            with self._lock:
                if model_id not in self._records:
                    raise ModelNotFoundError(f"Model not found: {model_id}")
                del self._records[model_id]
                self._model_locks.pop(model_id, None)
            model_dir = self._model_dir(model_id)
            if model_dir.exists():
                shutil.rmtree(model_dir)

    def load_state_dict(
        self,
        model_id: UUID,
        map_location: str | torch.device = "cpu",
    ) -> dict[str, Any]:
        model_lock = self._get_model_lock(model_id)
        with model_lock:
            with self._lock:
                if model_id not in self._records:
                    raise ModelNotFoundError(f"Model not found: {model_id}")
            weights_path = self._weights_path(model_id)
            if not weights_path.is_file():
                raise ModelNotFoundError(f"Weights file missing for model: {model_id}")
            return torch.load(weights_path, map_location=map_location, weights_only=True)

    def save_weights_atomic(
        self,
        model_id: UUID,
        state_dict: dict[str, Any],
        run_summary: TrainingRunSummary | None = None,
    ) -> ModelRecord:
        model_lock = self._get_model_lock(model_id)
        with model_lock:
            with self._lock:
                record = self._records.get(model_id)
                if record is None:
                    raise ModelNotFoundError(f"Model not found: {model_id}")

            self._write_weights_atomic(model_id, state_dict)

            with self._lock:
                record = self._records.get(model_id)
                if record is None:
                    raise ModelNotFoundError(f"Model not found: {model_id}")
                record.version += 1
                record.updated_at = _utc_now_iso()
                if run_summary is not None:
                    record.training_history.append(run_summary)
                self._write_metadata_atomic(record)
                return self._clone_record(record)

    def import_weights(self, model_id: UUID, weights_path: Path | str) -> ModelRecord:
        """Import a compatible `.pth`/`.pt` state_dict into an existing registered model."""
        record = self.resolve_model(model_id)
        state = torch.load(Path(weights_path), map_location="cpu", weights_only=True)
        # Validate compatibility before persisting
        probe = UNetModel(record.config)
        probe.load_state_dict(state)
        return self.save_weights_atomic(record.id, state)

    def load_runtime_model(
        self,
        model_id_or_name: UUID | str,
        device: str | torch.device | None = None,
    ) -> UNetRuntime:
        """
        Load a ready-to-use `UNetRuntime` by UUID or model name.
        Intended for both live prediction endpoints and future user scripts.
        """
        record = self.resolve_model(model_id_or_name)
        model = UNetModel(record.config)
        state_dict = self.load_state_dict(record.id, map_location="cpu")
        model.load_state_dict(state_dict)
        return UNetRuntime(
            model=model,
            device=device,
            model_id=record.id,
            model_name=record.name,
        )

    @staticmethod
    def _clone_record(record: ModelRecord) -> ModelRecord:
        return ModelRecord.from_dict(record.to_dict())
