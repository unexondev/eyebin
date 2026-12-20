from __future__ import annotations

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

from ..training.registry import ModelRecord, TrainingRunSummary
from ..training.trainer import EpochMetrics, TrainingJobSnapshot, TrainingJobStatus
from ..training.unet import UNetConfig


class UNetConfigModel(BaseModel):
    in_channels: int = Field(default=3, ge=1, le=16)
    out_channels: int = Field(default=1, ge=1, le=16)
    base_channels: int = Field(default=64, ge=4, le=128)
    input_size: int = Field(default=256, ge=16, le=1024)

    def to_config(self) -> UNetConfig:
        return UNetConfig(
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            base_channels=self.base_channels,
            input_size=self.input_size,
        )

    @classmethod
    def from_config(cls, config: UNetConfig) -> UNetConfigModel:
        return cls(
            in_channels=config.in_channels,
            out_channels=config.out_channels,
            base_channels=config.base_channels,
            input_size=config.input_size,
        )


class CreateModelRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    description: str = Field(default="", max_length=500)
    architecture: Literal["unet"] = "unet"
    config: UNetConfigModel = Field(default_factory=UNetConfigModel)
    tags: list[str] = Field(default_factory=list)


class TrainingRunSummaryModel(BaseModel):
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

    @classmethod
    def from_summary(cls, summary: TrainingRunSummary) -> TrainingRunSummaryModel:
        return cls(**summary.to_dict())


class SegmentationModelResponse(BaseModel):
    id: UUID
    name: str
    description: str
    architecture: str
    config: UNetConfigModel
    version: int
    created_at: str
    updated_at: str
    tags: list[str]
    is_training: bool = False
    training_history: list[TrainingRunSummaryModel] = Field(default_factory=list)

    @classmethod
    def from_record(
        cls,
        record: ModelRecord,
        is_training: bool = False,
    ) -> SegmentationModelResponse:
        return cls(
            id=record.id,
            name=record.name,
            description=record.description,
            architecture=record.architecture,
            config=UNetConfigModel.from_config(record.config),
            version=record.version,
            created_at=record.created_at,
            updated_at=record.updated_at,
            tags=list(record.tags),
            is_training=is_training,
            training_history=[
                TrainingRunSummaryModel.from_summary(run)
                for run in record.training_history
            ],
        )


class ModelPredictionResponse(BaseModel):
    model_id: UUID
    model_name: str
    mask_base64: str
    width: int
    height: int
    coverage_ratio: float = Field(ge=0.0, le=1.0)
    threshold: float


class LiveStreamPredictionFrame(BaseModel):
    model_id: UUID
    model_name: str
    model_version: int
    mask_base64: str
    coverage_ratio: float = Field(ge=0.0, le=1.0)
    inference_ms: float
    threshold: float


class EpochMetricsModel(BaseModel):
    epoch: int
    total_epochs: int
    train_loss: float
    train_dice: float
    val_loss: float | None = None
    val_dice: float | None = None
    elapsed_sec: float

    @classmethod
    def from_metrics(cls, metrics: EpochMetrics) -> EpochMetricsModel:
        return cls(**metrics.to_dict())


class TrainingJobResponse(BaseModel):
    job_id: UUID
    model_id: UUID
    model_name: str
    status: TrainingJobStatus
    current_epoch: int
    total_epochs: int
    sample_count: int
    dataset_id: str | None = None
    dataset_name: str | None = None
    created_at: str
    started_at: str | None = None
    completed_at: str | None = None
    history: list[EpochMetricsModel] = Field(default_factory=list)
    error: str | None = None

    @classmethod
    def from_snapshot(cls, snapshot: TrainingJobSnapshot) -> TrainingJobResponse:
        return cls(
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
            history=[EpochMetricsModel.from_metrics(m) for m in snapshot.history],
            error=snapshot.error,
        )
