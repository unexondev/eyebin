from fastapi import Request, WebSocket

from ..training.factory import MaskService
from ..training.registry import ModelRegistry
from ..training.trainer import TrainingManager
from .broadcast import BroadcastManager


def broadcast_manager_from_request(request: Request) -> BroadcastManager:
    return request.app.state.broadcast_manager


def broadcast_manager_from_websocket(socket: WebSocket) -> BroadcastManager:
    return socket.app.state.broadcast_manager


def model_registry_from_request(request: Request) -> ModelRegistry:
    return request.app.state.model_registry


def model_registry_from_websocket(socket: WebSocket) -> ModelRegistry:
    return socket.app.state.model_registry


def training_manager_from_request(request: Request) -> TrainingManager:
    return request.app.state.training_manager


def training_manager_from_websocket(socket: WebSocket) -> TrainingManager:
    return socket.app.state.training_manager


def mask_service_from_request(request: Request) -> MaskService:
    return request.app.state.mask_service
