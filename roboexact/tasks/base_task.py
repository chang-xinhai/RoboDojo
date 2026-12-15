"""Base Task contract for all RoboExact Pilot-8 / Core-16 / Full-32 benchmark tasks."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import newton

from ..core.contracts import ObservationPacket, VisibleStateProxy
from ..robot.fr3_duo_builder import FR3DuoBuildInfo


@dataclass
class TaskSceneArtifacts:
    """Returned by `task.build_scene(...)` to wire rigid meshes, visuals, and candidate lists."""

    # body_id -> (local_vertices (V,3) float32, local_faces (F,3) int32) for FlashTac ingest_rigid_mesh
    tactile_body_meshes: Dict[int, Tuple[np.ndarray, np.ndarray]]
    # Which rigid body IDs each of the 4 GelSight Mini pads can touch
    pad_candidate_bodies: List[List[int]]
    # Visual shape dicts synced to the 7-viewport commercial camera renderer
    visual_shapes: List[Dict[str, object]]
    # Dynamic/tracked workpiece body IDs for deterministic 6-DoF replay checks
    tracked_body_ids: List[int]
    # Arbitrary task-specific metadata (never leaked to VisibleStateProxy!)
    task_handles: Dict[str, object] = field(default_factory=dict)


@dataclass
class TaskEvalStatus:
    success: bool
    done: bool
    metrics: Dict[str, float]
    failure_reason: Optional[str] = None


class RoboExactTask(ABC):
    """Abstract base class every RoboExact task must implement."""

    task_id: str
    quadrant: str  # Q1_Geometry | Q2_Fitting | Q3_Force | Q4_Probing

    def __init__(self, difficulty: str = "L1") -> None:
        if difficulty not in ("L1", "L2", "L3"):
            raise ValueError(f"difficulty must be L1, L2, or L3; got {difficulty!r}")
        self.difficulty = difficulty

    @abstractmethod
    def build_scene(
        self,
        builder: newton.ModelBuilder,
        robot_info: FR3DuoBuildInfo,
        rng: np.random.Generator,
    ) -> TaskSceneArtifacts:
        """Populate task-specific rigid/articulated bodies into `builder` for one episode seed."""

    @abstractmethod
    def get_visible_state_proxy(self, body_q_np: np.ndarray) -> VisibleStateProxy:
        """Return strictly non-privileged, visually observable geometry proxy for rule-based experts."""

    @abstractmethod
    def evaluate(
        self,
        body_q_np: np.ndarray,
        body_qd_np: np.ndarray,
        obs: ObservationPacket,
        step_index: int,
    ) -> TaskEvalStatus:
        """Deterministic physical success / failure evaluation."""

    def get_usd_assets(
        self,
        body_q_np: np.ndarray,
        task_handles: Dict[str, object],
    ) -> List[Dict[str, object]]:
        """Optional multi-material PBR USD asset specs for `IsaacSimRTXRenderer`."""
        return []

    def after_reset_hook(self, model: newton.Model, state_0: newton.State, solver_mjc: object) -> None:
        """Optional hook called once after `builder.finalize()` & `SolverMuJoCo` creation."""
        return None

    def apply_substep_forces_wp(
        self,
        model: newton.Model,
        state: newton.State,
        control: newton.Control,
        dt: float,
    ) -> None:
        """Optional 1 kHz CUDA-Graph-safe Warp force hook called each substep before `solver_mjc.step`."""
        return None

    def make_expert(self, planners: Optional[Dict[str, object]] = None, use_curobo: bool = True) -> object:
        """Optional factory returning this task's strictly isolated `step(obs, visible_state_proxy)` expert."""
        raise NotImplementedError(f"Task {self.task_id!r} does not implement make_expert()")
