"""Deterministic episode seeding and L1/L2/L3 split protocol."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Dict, List

import numpy as np


@dataclass(frozen=True)
class SplitSpec:
    """Canonical RoboExact 20-episode per-cell evaluation split (5 L1 + 5 L2 + 10 Held-Out L3 OOD)."""

    l1_count: int = 5
    l2_count: int = 5
    l3_count: int = 10

    def episode_schedule(self, base_seed: int = 0) -> List[Dict[str, int | str]]:
        schedule: List[Dict[str, int | str]] = []
        idx = 0
        for level, count in (("L1", self.l1_count), ("L2", self.l2_count), ("L3", self.l3_count)):
            for local_i in range(count):
                schedule.append(
                    {
                        "episode_index": idx,
                        "difficulty": level,
                        "local_index": local_i,
                        "seed": derive_seed(f"{level}:{base_seed}:{local_i}"),
                    }
                )
                idx += 1
        return schedule


def derive_seed(key: str) -> int:
    """Deterministic 31-bit integer seed derived from an arbitrary string key."""
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little") & 0x7FFFFFFF


def make_rng(seed: int) -> np.random.Generator:
    """Create a deterministic NumPy Generator seeded from `seed`."""
    return np.random.default_rng(int(seed))


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch (if imported) deterministically."""
    s = int(seed) & 0x7FFFFFFF
    random.seed(s)
    np.random.seed(s)
    try:
        import torch

        torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)
    except Exception:
        pass
