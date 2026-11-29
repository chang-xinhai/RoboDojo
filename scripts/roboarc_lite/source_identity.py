"""Record the upstream task code and numerical libraries used by an Isaac replay."""

import importlib.metadata
import json
from pathlib import Path
import sys

from scripts.roboarc_lite.catalog import file_sha256


def source_identity(roboarc, task, scene=None):
    checkout = Path(roboarc).resolve()
    index = "i00" if scene is not None else "i01"
    package = checkout / "tasks" / f"roboarc-{task}-{index}-privileged" / "tests"
    lock = package / "runtime_binding.json"
    bound = json.loads(lock.read_text())
    protocol = scene.verifier if scene is not None else sys.modules.get("rcb_topogym")
    modules = [
        module for name, module in tuple(sys.modules.items()) if name == "topogym" or name.startswith("topogym.")
    ]
    if scene is not None:
        modules.extend(scene.modules)
    if protocol is not None:
        modules.append(protocol)
    files = {}
    for module in modules:
        location = getattr(module, "__file__", None)
        if not location:
            continue
        path = Path(location).resolve()
        if path.is_relative_to(checkout):
            key = path.relative_to(checkout).as_posix()
        elif scene is not None and path.is_relative_to(scene.directory):
            key = "prepared_scene/" + path.relative_to(scene.directory).as_posix()
        else:
            key = str(path)
        if key not in files:
            files[key] = file_sha256(path)
    if protocol is not None and "tooling_sha256" in bound:
        if file_sha256(Path(protocol.__file__)) != bound["tooling_sha256"]:
            raise ValueError(f"The loaded RoboARC protocol differs from the published binding for {task}")
    libraries = {}
    for module, distribution in (
        ("mujoco", "mujoco"), ("newton", "newton"), ("warp", "warp-lang"), ("numpy", "numpy"),
        ("scipy", "scipy"), ("torch", "torch"),
    ):
        loaded = sys.modules.get(module)
        if loaded is None:
            continue
        try:
            installed = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            installed = None
        version = getattr(loaded, "__version__", None)
        libraries[module] = {"imported_version": str(version) if version is not None else None,
                             "distribution_version": installed}
    return {
        "binding_sha256": file_sha256(lock),
        "published_runtime": bound["runtime"],
        "published_tooling_sha256": bound.get("tooling_sha256"),
        "loaded_protocol_sha256": file_sha256(Path(protocol.__file__)) if protocol is not None else None,
        "imported_files_sha256": dict(sorted(files.items())),
        "imported_libraries": libraries,
    }
