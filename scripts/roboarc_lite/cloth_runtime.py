"""Load and identify the published Newton cloth runtime before Kit selects its own Warp."""

from contextlib import nullcontext
import fcntl
import hashlib
import importlib
from pathlib import Path
import shlex
import sys

from scripts.roboarc_lite.dependencies import BLANKET_TASKS, WHEELS, verify_warp_layout


def _digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def prepare_cloth_runtime(instance_dir, roboarc_root):
    """Call before constructing SimulationApp when creating a blanket through the task registry."""
    instance = Path(instance_dir).resolve()
    alias = instance.name.removesuffix("-i01")
    if alias not in BLANKET_TASKS:
        return None
    package = instance.parent.parent / "source-geometry" / "warp"
    fix = shlex.join(
        [
            "bash",
            "scripts/robodojo.sh",
            "roboarc-lite",
            "prepare",
            "--roboarc",
            str(Path(roboarc_root).resolve()),
            "--out",
            str(instance.parent),
            "--task",
            alias,
            "--physics-only",
        ]
    )
    if not package.parent.is_dir():
        raise RuntimeError(f"Prepare the Warp 1.18.0 dependency for {alias} with {fix}")
    lock = package.parent / ".warp.lock"
    # Prepared releases may be read-only at replay time.
    with lock.open("rb") if lock.is_file() else nullcontext(None) as handle:
        if handle is not None:
            fcntl.flock(handle, fcntl.LOCK_SH)
        try:
            content = verify_warp_layout(package)
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"Repair the Warp 1.18.0 dependency for {alias} with {fix}") from exc
    expected_module = (package / "warp" / "__init__.py").resolve()
    if str(package) not in sys.path[:1]:
        sys.path.insert(0, str(package))
    warp = importlib.import_module("warp")
    if warp.__version__ != "1.18.0" or Path(warp.__file__).resolve() != expected_module:
        raise RuntimeError(
            f"{alias} needs the prepared Warp 1.18.0 before Kit starts. "
            f"Loaded {warp.__version__} from {warp.__file__}. Restart the process and call "
            "roboarc_lite.prepare_runtime(instance_dir, roboarc_root) before creating SimulationApp."
        )
    return {
        "version": warp.__version__,
        "module": str(expected_module),
        "package_sha256": content,
        "wheel_sha256": WHEELS["warp"][1],
        "wheel_tag": "py3-none-manylinux_2_28_x86_64",
    }


def loaded_cloth_runtime(instance_dir, roboarc_root, task):
    """Record the libraries actually loaded by the live solver."""
    receipt = prepare_cloth_runtime(instance_dir, roboarc_root)
    if receipt is None:
        return None
    import newton
    from warp._src import context

    package = Path(receipt["module"]).parent
    libraries = {}
    for field, name in (("core", "warp.so"), ("llvm", "warp-clang.so")):
        path = Path(getattr(context.runtime, field)._name).resolve()
        if path != (package / "bin" / name).resolve():
            raise RuntimeError(f"The loaded Warp library {path} differs from the verified package")
        libraries[name] = {"path": str(path), "sha256": _digest(path)}
    solver = type(task.adapter.cloths[0].cloth.solver)
    implementation = Path(sys.modules[solver.__module__].__file__).resolve()
    receipt["native_libraries"] = libraries
    receipt["newton"] = {"version": newton.__version__, "module": str(Path(newton.__file__).resolve())}
    receipt["solver"] = {
        "class": f"{solver.__module__}.{solver.__qualname__}",
        "module": str(implementation),
        "sha256": _digest(implementation),
    }
    return receipt
