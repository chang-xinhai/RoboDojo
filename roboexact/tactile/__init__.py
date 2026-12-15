"""FlashTac 4.25 mm GelSight Mini bridge and 4-condition causal tactile protocol."""

from .causal_tracks import (
    CalibratedTactileMechanicsEstimator,
    CausalTactileRecorder,
    GelSightMiniFOVSpec,
    render_gelsight_mini_optical_rgb,
)

_LAZY_EXPORTS = {
    "CROSS_SENSOR_STENCILS": ".flashtac_bridge",
    "RigidMeshRegistry": ".flashtac_bridge",
    "RoboExactFlashTacBridge": ".flashtac_bridge",
    "pack_rigid_meshes_for_flashtac": ".flashtac_bridge",
}


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        import importlib

        mod = importlib.import_module(_LAZY_EXPORTS[name], __name__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CROSS_SENSOR_STENCILS",
    "CalibratedTactileMechanicsEstimator",
    "CausalTactileRecorder",
    "GelSightMiniFOVSpec",
    "RigidMeshRegistry",
    "RoboExactFlashTacBridge",
    "pack_rigid_meshes_for_flashtac",
    "render_gelsight_mini_optical_rgb",
]
