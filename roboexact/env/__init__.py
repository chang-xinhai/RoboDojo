"""RoboExact Environment, Task Registry, and Physics Verification Gates."""

from .base_env import RoboExactEnv, RoboExactEnvConfig
from .physics_verifier import (
    ReplayDeterminismReport,
    RigidConservationReport,
    audit_visible_state_proxy_isolation,
    verify_6dof_replay_determinism,
    verify_rigid_flashtac_conservation,
)

__all__ = [
    "ReplayDeterminismReport",
    "RigidConservationReport",
    "RoboExactEnv",
    "RoboExactEnvConfig",
    "audit_visible_state_proxy_isolation",
    "verify_6dof_replay_determinism",
    "verify_rigid_flashtac_conservation",
]
