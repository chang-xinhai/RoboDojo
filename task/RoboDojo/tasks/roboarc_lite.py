"""Construct one Table 23 puzzle from its released scene and native action layout."""

from pathlib import Path


class roboarc_lite:
    def __new__(cls, instance_dir, roboarc_root, app):
        if Path(instance_dir).name == "buzz-wire-3d-02-i01":
            from .buzz_wire_3d import buzz_wire_3d

            return buzz_wire_3d(instance_dir, roboarc_root, app)
        from ..roboarc_lite.core import FrozenPhysXTask

        if Path(instance_dir).name in {"hedgehog-in-cage-06-i01", "hedgehog-in-cage-07-i01", "lock-picking-04-i01"}:
            from ..roboarc_lite.narrow import NarrowPassageAdapter

            return FrozenPhysXTask(instance_dir, roboarc_root, app, adapter=NarrowPassageAdapter(instance_dir))
        return FrozenPhysXTask(instance_dir, roboarc_root, app)
