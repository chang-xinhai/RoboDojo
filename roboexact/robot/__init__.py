"""Robot kinematics, FR3 Duo + GelSight Mini builder, and Day-0 hardware freeze audit."""

from .kinematics import (
    FR3ArmKinematics,
    FR3DuoMountSpec,
    make_fr3_duo_kinematics,
    matrix_to_quat_xyzw,
    quat_xyzw_to_matrix,
    rpy_to_matrix,
)

_LAZY_EXPORTS = {
    "DEFAULT_HOME_Q_LEFT": ".fr3_duo_builder",
    "DEFAULT_HOME_Q_RIGHT": ".fr3_duo_builder",
    "FR3DuoBuildInfo": ".fr3_duo_builder",
    "HardwareDimensions": ".fr3_duo_builder",
    "add_fr3_duo_to_builder": ".fr3_duo_builder",
    "HardwareFreezeReceipt": ".hardware_audit",
    "run_day0_hardware_audit": ".hardware_audit",
}


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        import importlib

        mod = importlib.import_module(_LAZY_EXPORTS[name], __name__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DEFAULT_HOME_Q_LEFT",
    "DEFAULT_HOME_Q_RIGHT",
    "FR3ArmKinematics",
    "FR3DuoBuildInfo",
    "FR3DuoMountSpec",
    "HardwareDimensions",
    "HardwareFreezeReceipt",
    "add_fr3_duo_to_builder",
    "make_fr3_duo_kinematics",
    "matrix_to_quat_xyzw",
    "quat_xyzw_to_matrix",
    "rpy_to_matrix",
    "run_day0_hardware_audit",
]
