"""Construct one Table 23 puzzle from its released scene and native action layout."""

from pathlib import Path


class roboarc_lite:
    @staticmethod
    def prepare_runtime(instance_dir, roboarc_root):
        from scripts.roboarc_lite.cloth_runtime import prepare_cloth_runtime
        from scripts.roboarc_lite.dependencies import use_geometry_dependencies, use_model_compiler
        use_geometry_dependencies(instance_dir)
        use_model_compiler(instance_dir)
        return prepare_cloth_runtime(instance_dir, roboarc_root)

    def __new__(cls, instance_dir, roboarc_root, app):
        cls.prepare_runtime(instance_dir, roboarc_root)
        if Path(instance_dir).name == "buzz-wire-3d-02-i01":
            from .buzz_wire_3d import buzz_wire_3d

            return buzz_wire_3d(instance_dir, roboarc_root, app)
        from ..roboarc_lite.core import FrozenPhysXTask

        if Path(instance_dir).name in {"hedgehog-in-cage-06-i01", "hedgehog-in-cage-07-i01", "lock-picking-04-i01"}:
            from ..roboarc_lite.narrow import NarrowPassageAdapter

            return FrozenPhysXTask(instance_dir, roboarc_root, app, adapter=NarrowPassageAdapter(instance_dir))
        return FrozenPhysXTask(instance_dir, roboarc_root, app)
