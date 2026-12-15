"""Deterministic Dual-Clock Latency Protocol (T0=0, T1=50, T2=250, T3=1000 ms).

Strict Benchmark Rule:
  - Latency applies uniformly across policies on the observation-to-action boundary.
  - NEVER embed an `async_tactile_guard` inside the environment action space!
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Generic, Optional, TypeVar

T = TypeVar("T")

LATENCY_PRESETS_MS = {
    "T0": 0.0,
    "T1": 50.0,
    "T2": 250.0,
    "T3": 1000.0,
}


@dataclass(frozen=True)
class LatencyClockConfig:
    preset: str = "T0"
    control_dt_s: float = 0.04  # 25 Hz aligned with commercial GelSight Mini
    custom_latency_ms: Optional[float] = None

    @property
    def latency_ms(self) -> float:
        if self.custom_latency_ms is not None:
            if self.custom_latency_ms < 0.0:
                raise ValueError("custom_latency_ms must be >= 0")
            return float(self.custom_latency_ms)
        if self.preset not in LATENCY_PRESETS_MS:
            raise ValueError(f"Unknown latency preset {self.preset!r}; choose from {list(LATENCY_PRESETS_MS)}")
        return LATENCY_PRESETS_MS[self.preset]

    @property
    def delay_steps(self) -> int:
        if self.latency_ms <= 0.0:
            return 0
        return max(1, int(round((self.latency_ms / 1000.0) / self.control_dt_s)))


class DeterministicDelayQueue(Generic[T]):
    """Exact fixed-step FIFO delay line for observation or action latency simulation."""

    def __init__(self, delay_steps: int) -> None:
        if delay_steps < 0:
            raise ValueError("delay_steps must be >= 0")
        self.delay_steps = int(delay_steps)
        self._buf: Deque[T] = deque()

    def reset(self, initial_item: Optional[T] = None) -> None:
        self._buf.clear()
        if initial_item is not None:
            for _ in range(self.delay_steps):
                self._buf.append(initial_item)

    def push_and_pop(self, item: T) -> T:
        if self.delay_steps == 0:
            return item
        self._buf.append(item)
        while len(self._buf) <= self.delay_steps:
            self._buf.appendleft(self._buf[0])
        return self._buf.popleft()
