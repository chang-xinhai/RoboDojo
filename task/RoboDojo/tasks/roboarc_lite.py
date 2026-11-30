"""Construct a Table 23 puzzle or IKEA assembly from its prepared scene directory."""

from pathlib import Path

from ..roboarc_lite.ikea.source import TASKS as IKEA_TASKS


class roboarc_lite:
    @staticmethod
    def prepare_runtime(instance_dir, roboarc_root):
        folder = Path(instance_dir).resolve()
        if folder.name in IKEA_TASKS:
            from scripts.roboarc_lite.dependencies import use_ikea_compiler

            use_ikea_compiler(folder.parent)
            return

        from scripts.roboarc_lite.cloth_runtime import prepare_cloth_runtime
        from scripts.roboarc_lite.dependencies import use_geometry_dependencies, use_model_compiler
        use_geometry_dependencies(instance_dir)
        use_model_compiler(instance_dir)
        return prepare_cloth_runtime(instance_dir, roboarc_root)

    def __new__(cls, instance_dir, roboarc_root, app):
        folder = Path(instance_dir).resolve()
        if folder.name in IKEA_TASKS:
            from ..roboarc_lite.ikea.task import IkeaTask

            return IkeaTask(folder.name, folder.parent, roboarc_root, app)

        cls.prepare_runtime(instance_dir, roboarc_root)
        if Path(instance_dir).name == "buzz-wire-3d-02-i01":
            from .buzz_wire_3d import buzz_wire_3d

            return buzz_wire_3d(instance_dir, roboarc_root, app)
        from ..roboarc_lite.core import FrozenPhysXTask

        if Path(instance_dir).name in {"hedgehog-in-cage-06-i01", "hedgehog-in-cage-07-i01", "lock-picking-04-i01"}:
            from ..roboarc_lite.narrow import NarrowPassageAdapter

            return FrozenPhysXTask(instance_dir, roboarc_root, app, adapter=NarrowPassageAdapter(instance_dir))
        return FrozenPhysXTask(instance_dir, roboarc_root, app)
