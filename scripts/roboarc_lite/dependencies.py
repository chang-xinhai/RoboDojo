"""Isolated source-geometry dependencies for Linux x86-64 Isaac Sim's Python 3.12."""

import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

WHEELS = {
    "fcl": ("python-fcl==0.7.0.11", "3ac7b02f47d7fb881e5786be8328da3c586af9b8c2f0eb07c4a3ed9342f810e2"),
    "tetgen": ("tetgen==0.8.2", "1b4d8fd5a17eda89a2d04e82c360bb8e333e13802de2863faca4f0facdadf8a9"),
}


def dependencies_for(task):
    if task.startswith(("cast-keyhole-", "hedgehog-in-cage-", "lock-picking-")):
        return ("fcl",)
    if task.startswith(("knot-untying-", "rope-threading-")):
        return ("tetgen",)
    if task == "orbits-01":
        return ("trimesh", "fcl")
    return ()


def prepare(tasks, root, container):
    root.mkdir(parents=True, exist_ok=True)
    for name in sorted({item for task in tasks for item in dependencies_for(task)}):
        target = root / name
        metadata = "trimesh-5.1.0.dist-info"
        if (target / name / "__init__.py").is_file():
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
            continue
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
            stage.rename(target)
