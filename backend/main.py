from contextlib import asynccontextmanager
import asyncio
import os

# for debugging
import logging
from rich.logging import RichHandler

_log_level_name = os.getenv("EYEBIN_LOG_LEVEL", "INFO").upper()
_log_level = getattr(logging, _log_level_name, logging.INFO)

logging.basicConfig(
    level=_log_level,
    format="%(message)s\n",
    handlers=[RichHandler()]
)


# FastAPI
from fastapi import FastAPI
from .routers import (
    annotation,
    metrics,
    models,
    sensor,
    stream,
    training,
)


# utils & training services
from .training.factory import MaskService
from .training.registry import ModelRegistry
from .training.trainer import TrainingManager
from .util.broadcast import BroadcastManager, BroadcastOptions
from .util.encoder import JPEGEncoder


# lifespan definition
@asynccontextmanager
async def lifespan(app: FastAPI):
    loop = asyncio.get_running_loop()

    jpeg_quality = max(10, min(100, int(os.getenv("EYEBIN_JPEG_QUALITY", "80"))))

    # initialization
    app.state.broadcast_manager = BroadcastManager(
        options=BroadcastOptions(),
        event_loop=loop,
        encoder=JPEGEncoder(quality=jpeg_quality),
    )
    app.state.model_registry = ModelRegistry()
    app.state.training_manager = TrainingManager(
        registry=app.state.model_registry,
        event_loop=loop,
    )
    app.state.mask_service = MaskService()

    yield

    # cleanup
    app.state.training_manager.shutdown(wait=False)
    app.state.broadcast_manager.unmount_all()


# define app
app = FastAPI(
    lifespan=lifespan
)


# Router definitions
app.include_router(sensor.router, prefix="/api")
app.include_router(stream.router, prefix="/api")
app.include_router(metrics.router, prefix="/api")
app.include_router(annotation.router, prefix="/api")
app.include_router(models.router, prefix="/api")
app.include_router(training.router, prefix="/api")
