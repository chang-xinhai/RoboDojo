"""Core RoboExact utilities: GPU guard, deterministic seeding, latency clock, typed contracts."""

from .contracts import (
    ActionPacket,
    CameraFrameBundle,
    EpisodeResult,
    ModalitySpec,
    ObservationPacket,
    TactileBundle,
    VisibleStateProxy,
)
from .gpu_guard import probe_cuda_device, select_healthy_cuda_device
from .latency_clock import LATENCY_PRESETS_MS, DeterministicDelayQueue, LatencyClockConfig
from .seeding import SplitSpec, derive_seed, make_rng, seed_everything

__all__ = [
    "ActionPacket",
    "CameraFrameBundle",
    "DeterministicDelayQueue",
    "EpisodeResult",
    "LATENCY_PRESETS_MS",
    "LatencyClockConfig",
    "ModalitySpec",
    "ObservationPacket",
    "SplitSpec",
    "TactileBundle",
    "VisibleStateProxy",
    "derive_seed",
    "make_rng",
    "probe_cuda_device",
    "seed_everything",
    "select_healthy_cuda_device",
]
