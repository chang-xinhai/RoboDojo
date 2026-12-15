"""RoboExact: Crossing the Vision-Contact Boundary — Precision Manipulation Benchmark."""

from __future__ import annotations

__version__ = "0.2.0"

from .core.contracts import (
    ActionPacket,
    CameraFrameBundle,
    EpisodeResult,
    ModalitySpec,
    ObservationPacket,
    TactileBundle,
    VisibleStateProxy,
)
from .core.gpu_guard import select_healthy_cuda_device

__all__ = [
    "__version__",
    "ActionPacket",
    "CameraFrameBundle",
    "EpisodeResult",
    "ModalitySpec",
    "ObservationPacket",
    "TactileBundle",
    "VisibleStateProxy",
    "select_healthy_cuda_device",
]
