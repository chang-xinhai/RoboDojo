"""Isolated source-geometry dependencies for Linux x86-64 Isaac Sim's Python 3.12."""

import csv
import fcntl
import hashlib
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

BLANKET_TASKS = {"blanket-fold-01", "blanket-fold-04", "blanket-flatten-04"}

WHEELS = {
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
    for name in sorted({item for task in tasks for item in dependencies_for(task)}):
        with (root / f".{name}.lock").open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            _prepare_dependency(name, root, container)


def _prepare_dependency(name, root, container):
    target = root / name
    metadata = "trimesh-5.1.0.dist-info"
    if name == "warp" and target.exists():
        try:
            verify_warp_layout(target)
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
