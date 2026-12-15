"""RoboExact Benchmark Task Registry (Pilot-8 / Core-16 / Full-32)."""

from __future__ import annotations

from typing import Callable, Dict, Type

from ..tasks.base_task import RoboExactTask

_REGISTRY: Dict[str, Type[RoboExactTask]] = {}


def register_task(task_id: str) -> Callable[[Type[RoboExactTask]], Type[RoboExactTask]]:
    def _decorator(cls: Type[RoboExactTask]) -> Type[RoboExactTask]:
        _REGISTRY[task_id] = cls
        return cls

    return _decorator


def list_tasks() -> list[str]:
    _ensure_builtin_tasks_loaded()
    return sorted(_REGISTRY.keys())


def make_task(task_id: str, difficulty: str = "L1", **kwargs) -> RoboExactTask:
    _ensure_builtin_tasks_loaded()
    if task_id not in _REGISTRY:
        raise KeyError(f"Unknown RoboExact task {task_id!r}. Registered: {sorted(_REGISTRY.keys())}")
    return _REGISTRY[task_id](difficulty=difficulty, **kwargs)


def _ensure_builtin_tasks_loaded() -> None:
    try:
        from ..tasks import g7_maxwell_mount  # noqa: F401
    except Exception:
        pass
