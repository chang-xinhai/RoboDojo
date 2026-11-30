"""Isolated source-geometry dependencies for Linux x86-64 Isaac Sim's Python 3.12."""

import base64
from contextlib import nullcontext
import csv
import fcntl
import hashlib
import importlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

BLANKET_TASKS = {"blanket-fold-01", "blanket-fold-04", "blanket-flatten-04"}
MJCF_LIBRARY = "libmujoco.so.3.14.0"
MJCF_SHA256 = "52e2a24e927ccac047b13576ff9fcbe455bc9a12b0d2e0bf1868bb7ca5be2e4d"

WHEELS = {
    "mujoco": ("mujoco==3.14.0", "7042bfc7cf3e67e885463ff053fc1c28947b75c5ca0cce8d3f780dff4f83f055"),
    "warp": ("warp-lang==1.18.0", "090962bfae7dd22ade0d8e0258f41635e0e58980f15bcc9e7a7d312819dfe440"),
    "fcl": ("python-fcl==0.7.0.11", "3ac7b02f47d7fb881e5786be8328da3c586af9b8c2f0eb07c4a3ed9342f810e2"),
    "tetgen": ("tetgen==0.8.2", "1b4d8fd5a17eda89a2d04e82c360bb8e333e13802de2863faca4f0facdadf8a9"),
}


def dependencies_for(task):
    if task in BLANKET_TASKS:
        return ("warp",)
    if task.startswith(("cast-keyhole-", "hedgehog-in-cage-", "lock-picking-")):
        return ("fcl",)
    if task.startswith(("knot-untying-", "rope-threading-")):
        return ("tetgen",)
    if task == "orbits-01":
        return ("trimesh", "fcl")
    return ()


def use_geometry_dependencies(instance_dir):
    """Select the prepared scene-generator packages for the public registry and replay."""
    instance = Path(instance_dir).resolve()
    base = instance.parent.parent / "source-geometry"
    packages = {
        name: base / name for name in dependencies_for(instance.name.removesuffix("-i01"))
        if name != "warp" and (base / name).is_dir()
    }
    # trimesh can import fcl while its own package is being initialized.
    for package in packages.values():
        if str(package) not in sys.path[:1]:
            if str(package) in sys.path:
                sys.path.remove(str(package))
            sys.path.insert(0, str(package))
    for name, package in packages.items():
        selected = package / name / "__init__.py"
        if not selected.is_file():
            raise RuntimeError(f"Repair the prepared geometry package at {package}")
        module = importlib.import_module(name)
        loaded = Path(module.__file__).resolve()
        if loaded != selected.resolve():
            # Separate preparations of the same release can coexist in one process.
            # Compare source, package data and native libraries across the two layouts.
            for file in package.rglob("*"):
                relative = file.relative_to(package)
                if (not file.is_file() or "__pycache__" in relative.parts
                        or relative.parts[0].endswith(".dist-info")):
                    continue
                other = loaded.parent.parent / relative
                if not other.is_file() or other.read_bytes() != file.read_bytes():
                    raise RuntimeError(
                        f"Loaded {name} at {loaded} differs from the prepared package at {package}. "
                        "Call roboarc_lite.prepare_runtime before importing geometry libraries or starting Kit."
                    )


def verify_warp_layout(folder):
    """Verify the complete Python-independent Linux wheel installed by prepare."""
    manifest = folder / "warp_lang-1.18.0.dist-info" / "RECORD"
    if (
        hashlib.sha256(manifest.read_bytes()).hexdigest()
        != "e86587b6a1d0b74f3ef1771c7b492fa738d03767fdf058a8ab275b6cf0663162"
    ):
        raise ValueError(f"Unexpected Warp wheel manifest at {manifest}")
    names = sorted(row[0] for row in csv.reader(io.StringIO(manifest.read_text())) if row[0].startswith("warp/"))
    content = hashlib.sha256()
    for name in names:
        with (folder / name).open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        content.update(f"{name} {digest}\n".encode())
    expected = "3456facd796dfb443411afa988532be8c3ccd82824206e0b9cf43e82c7726ad7"
    if content.hexdigest() != expected:
        raise ValueError(f"The installed Warp package differs from the released wheel at {folder}")
    return expected


def prepare(tasks, root, container):
    root.mkdir(parents=True, exist_ok=True)
    packages = {item for task in tasks for item in dependencies_for(task)}
    if tasks:
        packages.add("mujoco")
    for name in sorted(packages):
        with (root / f".{name}.lock").open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            _prepare_dependency(name, root, container)


def verify_mujoco_layout(folder, *, ikea=False):
    manifest = folder / "mujoco-3.14.0.dist-info" / "RECORD"
    record_sha = "7be0e0650109a9e7d986209004e74610ad7db0f368a888ca6760b84c85927b38"
    if ikea:
        record_sha = "b5666587360ff117aad3c81f8e16de9d7b8236f765bc2de4af9d86f9cc7569a7"
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != record_sha:
        raise ValueError(f"Unexpected MuJoCo wheel manifest at {manifest}")
    for name, check, _size in csv.reader(io.StringIO(manifest.read_text())):
        if name.startswith("mujoco/"):
            with (folder / name).open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").digest()
            # The public container ships its own native library with the 3.14.0 Python wheel.
            expected = base64.urlsafe_b64decode(check.removeprefix("sha256=") + "==")
            if name == "mujoco/" + MJCF_LIBRARY:
                expected = bytes.fromhex(MJCF_SHA256)
            if digest != expected:
                raise ValueError(f"Incorrect released MJCF compiler file {folder / name}")


def mapped_model_compilers():
    """Hash the actual Linux library mappings, retaining unverifiable entries as null."""
    maps = Path("/proc/self/maps")
    if not maps.exists():
        return None
    libraries = {}
    for line in maps.read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) != 6:
            continue
        path = Path(fields[5])
        if not path.name.startswith("libmujoco.so") or str(path) in libraries:
            continue
        device = tuple(int(part, 16) for part in fields[3].split(":"))
        libraries[str(path)] = None
        try:
            with path.open("rb") as stream:
                stat = os.fstat(stream.fileno())
                if stat.st_ino == int(fields[4]) and (os.major(stat.st_dev), os.minor(stat.st_dev)) == device:
                    libraries[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
        except (FileNotFoundError, PermissionError):
            pass
    return libraries


def use_model_compiler(instance_dir):
    """Select the released native MJCF compiler before Kit or a task imports MuJoCo."""
    base = Path(instance_dir).resolve().parent.parent
    for package in (base / "source-geometry" / "mujoco", base / "ikea" / "source-python"):
        if package.is_dir() or (package.parent / ".mujoco.lock").is_file():
            _use_prepared_compiler(package)
            return
    # An independently installed release can also compile standalone scene directories.
    try:
        _check_loaded_compiler(importlib.import_module("mujoco"))
    except (ImportError, RuntimeError) as error:
        raise RuntimeError(
            f"Verify the standalone MuJoCo installation or run roboarc-lite prepare with --out {base / 'instances'} "
            "--physics-only to install the released MJCF compiler"
        ) from error


def use_ikea_compiler(scenes):
    """Bind a prepared IKEA compiler, or verify the installed release for standalone scene roots."""
    package = Path(scenes).resolve().parent / "source-python"
    if package.is_dir() or (package.parent / ".mujoco.lock").is_file():
        _use_prepared_compiler(package)
    else:
        _check_loaded_compiler(importlib.import_module("mujoco"))


def _use_prepared_compiler(package):
    lock = package.parent / ".mujoco.lock"
    with lock.open("rb") if lock.is_file() else nullcontext() as handle:
        if handle is not None:
            fcntl.flock(handle, fcntl.LOCK_SH)
        library = package / "mujoco" / MJCF_LIBRARY
        with library.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != MJCF_SHA256:
                raise ValueError(f"Repair the released MJCF compiler with roboarc-lite prepare: {library}")
        if str(package) not in sys.path[:1]:
            sys.path.insert(0, str(package))
        _check_loaded_compiler(importlib.import_module("mujoco"))


def _check_loaded_compiler(loaded):
    library = Path(loaded.__file__).parent / MJCF_LIBRARY
    if loaded.mj_versionString() != "3.14.0" or not library.is_file():
        raise RuntimeError("Call prepare_runtime before importing MuJoCo or starting Kit, or install the release compiler")
    with library.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != MJCF_SHA256:
            raise RuntimeError("Call prepare_runtime before importing MuJoCo or starting Kit, or install the release compiler")
    libraries = mapped_model_compilers()
    if libraries is not None and set(libraries.values()) != {MJCF_SHA256}:
        raise RuntimeError(f"The loaded native MJCF compiler differs from the released library: {libraries}")


def _prepare_dependency(name, root, container):
    target = root / name
    metadata = "trimesh-5.1.0.dist-info"
    if name in {"warp", "mujoco"} and target.exists():
        try:
            (verify_warp_layout if name == "warp" else verify_mujoco_layout)(target)
            return
        except (OSError, ValueError):
            pass
    elif (target / name / "__init__.py").is_file():
        if name == "trimesh" and not (target / metadata).is_dir():
            subprocess.run(
                [
                    "docker",
                    "cp",
                    f"{container}:/usr/local/lib/python3.11/site-packages/{metadata}",
                    str(target / metadata),
                ],
                check=True,
            )
        return
    with tempfile.TemporaryDirectory(dir=root) as scratch:
        stage = Path(scratch) / "layout"
        stage.mkdir()
        if name == "trimesh":
            for part in (name, metadata):
                subprocess.run(
                    [
                        "docker",
                        "cp",
                        f"{container}:/usr/local/lib/python3.11/site-packages/{part}",
                        str(stage / part),
                    ],
                    check=True,
                )
        else:
            requirement, digest = WHEELS[name]
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "download",
                    "--no-deps",
                    "--only-binary=:all:",
                    "--platform",
                    "manylinux_2_28_x86_64",
                    "--python-version",
                    "3.12",
                    "--implementation",
                    "cp",
                    "--abi",
                    "cp312",
                    "--dest",
                    scratch,
                    requirement,
                ],
                check=True,
            )
            (wheel,) = Path(scratch).glob("*.whl")
            with wheel.open("rb") as source:
                if hashlib.file_digest(source, "sha256").hexdigest() != digest:
                    raise ValueError(f"Unexpected wheel bytes for {requirement}")
            with zipfile.ZipFile(wheel) as archive:
                archive.extractall(stage)
        if name == "warp":
            verify_warp_layout(stage)
        elif name == "mujoco":
            # The source image uses Python 3.11. Keep the cp312 bindings and replace its C library.
            subprocess.run(["docker", "cp",
                            f"{container}:/usr/local/lib/python3.11/site-packages/mujoco/{MJCF_LIBRARY}",
                            str(stage / "mujoco" / MJCF_LIBRARY)], check=True)
            verify_mujoco_layout(stage)
        if not target.exists():
            stage.rename(target)
            return
        displaced = Path(scratch) / "replaced"
        target.rename(displaced)
        try:
            stage.rename(target)
        except BaseException:
            displaced.rename(target)
            raise
