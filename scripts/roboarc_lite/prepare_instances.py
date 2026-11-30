"""Extract the selected frozen puzzle instances from the published image and verify their release hashes."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import dependencies
from catalog import puzzle_files, verify_puzzle

CATALOG = Path(__file__).with_name("lite.json")
IMAGE = "ghcr.io/mll-lab-nu/roboarc@sha256:96a0a895c0e4934adca39f7a370e67bf82bfb4db7ef049131a3ac0dc9d0f9057"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


IKEA_IMAGE = "ghcr.io/mll-lab-nu/roboarc-ikea@sha256:2c56d9226aaf97a325b610d464a1cd81e87db1a6285e923539397f493e21136b"


def prepare_ikea(tasks, roboarc, out):
    folder = out.parent / "ikea"
    scenes = folder / "scenes"
    scenes.mkdir(parents=True, exist_ok=True)
    compiler = folder / "source-python"
    container = subprocess.check_output(["docker", "create", IKEA_IMAGE, "/bin/true"], text=True).strip()
    try:
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            staging = Path(temp)
            with (folder / ".mujoco.lock").open("a+b") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                try:
                    dependencies.verify_mujoco_layout(compiler, ikea=True)
                except (OSError, ValueError):
                    source = f"{container}:/usr/local/lib/python3.12/site-packages"
                    prepared = staging / "compiler"
                    prepared.mkdir()
                    for name in ("mujoco", "mujoco-3.14.0.dist-info"):
                        subprocess.run(["docker", "cp", f"{source}/{name}", str(prepared / name)], check=True)
                    dependencies.verify_mujoco_layout(prepared, ikea=True)
                    compiler.mkdir(exist_ok=True)
                    displaced = staging / "previous-compiler"
                    displaced.mkdir()
                    installed = []
                    try:
                        for item in prepared.iterdir():
                            target = compiler / item.name
                            if target.exists() or target.is_symlink():
                                target.rename(displaced / item.name)
                            item.rename(target)
                            installed.append(target)
                    except BaseException:
                        for item in installed:
                            item.rename(prepared / item.name)
                        for item in displaced.iterdir():
                            item.rename(compiler / item.name)
                        raise
            for task in tasks:
                short = task.removeprefix("ikea-")
                goal = scenes / short
                use = goal if goal.is_dir() else staging / short
                if use != goal:
                    subprocess.run(["docker", "cp", f"{container}:/opt/ikea/scenes/{short}", str(use)], check=True)
                release = roboarc / "tasks" / f"roboarc-{task}-i00-privileged/tests/runtime_binding.json"
                pins = json.loads(release.read_text())["scene_files"]
                for filename, expected in pins.items():
                    if digest(use / filename) != expected:
                        raise ValueError(f"Incorrect IKEA scene asset: {short}/{filename}")
                if use != goal:
                    use.rename(goal)
                print(f"{short}: {len(pins)} bound files verified", flush=True)
    finally:
        subprocess.run(["docker", "rm", container], check=True, stdout=subprocess.DEVNULL)


def prepare_visuals(tasks, roboarc, out):
    tool = Path(__file__).with_name("prepare_visuals.py").resolve()
    subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "-e",
            "HOME=/tmp",
            "-e",
            "XDG_CACHE_HOME=/tmp/cache",
            "-e",
            "OPENBLAS_NUM_THREADS=1",
            "-e",
            "OMP_NUM_THREADS=1",
            "-e",
            "OPENBLAS_CORETYPE=Haswell",
            "-e",
            "NPY_DISABLE_CPU_FEATURES=AVX512F,AVX512CD,AVX512_SKX,AVX512_CLX,AVX512_CNL,AVX512_ICL,AVX512_SPR",
            "-v",
            f"{tool}:/driver.py:ro",
            "-v",
            f"{roboarc.resolve()}:/src:ro",
            "-v",
            f"{out.resolve()}:/instances",
            "--entrypoint",
            "python",
            IMAGE,
            "/driver.py",
            "--roboarc",
            "/src",
            *[f"/instances/{name}-i01" for name in tasks],
        ],
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roboarc", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--task", action="append", help="A Lite task alias, repeatable. Default: all 30 tasks.")
    parser.add_argument("--physics-only", action="store_true", help="Skip the puzzle presentation assets")
    args = parser.parse_args()
    catalog = json.loads(CATALOG.read_text())
    tasks = [name for names in catalog["groups"].values() for name in names]
    if args.task:
        unknown = set(args.task).difference(tasks)
        if unknown:
            parser.error(f"Unknown Lite tasks {sorted(unknown)}")
        tasks = list(dict.fromkeys(args.task))
    workspace = args.out.resolve().parent
    workspace.mkdir(parents=True, exist_ok=True)
    directory_fd = os.open(workspace, os.O_RDONLY | os.O_DIRECTORY)
    try:
        # Concurrent preparations share the released scene, wheel, and studio caches.
        fcntl.flock(directory_fd, fcntl.LOCK_EX)
        prepare(tasks, args)
    finally:
        os.close(directory_fd)


def prepare(tasks, args):
    ikea = [name for name in tasks if name.startswith("ikea-")]
    if ikea:
        prepare_ikea(ikea, args.roboarc, args.out.resolve())
    tasks = [name for name in tasks if name not in ikea]
    if not tasks:
        return
    pins = json.loads((args.roboarc / "scripts/roboarc/assets.json").read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    container = subprocess.check_output(["docker", "create", IMAGE, "/bin/true"], text=True).strip()
    try:
        dependencies.prepare(tasks, args.out.resolve().parent / "source-geometry", container)
        if not args.physics_only:
            studio = args.out.resolve().parent / "studio"
            if not studio.is_dir():
                with tempfile.TemporaryDirectory(dir=studio.parent) as temp:
                    staged = Path(temp) / "studio"
                    subprocess.run(["docker", "cp", f"{container}:/opt/topogym-visuals", str(staged)], check=True)
                    staged.rename(studio)
        for task in tasks:
            base = task + "-i01"
            expected = puzzle_files(pins, base)
            dest = args.out / base
            with tempfile.TemporaryDirectory(dir=args.out) as staging:
                stage = Path(staging)
                if not dest.exists():
                    upstream = f"{container}:/opt/robotangle/instances/{base}"
                    for name in sorted({rel.split("/")[0] for rel in expected}):
                        subprocess.run(["docker", "cp", upstream + "/" + name, str(stage / name)], check=True)
                    source = stage
                else:
                    source = dest
                verify_puzzle(source, base, expected, pins["instances"][base]["instance_sha256"])
                if not dest.exists():
                    source.rename(dest)
            print(f"{base}: {len(expected)} files verified", flush=True)
    finally:
        subprocess.run(["docker", "rm", container], check=True, stdout=subprocess.DEVNULL)

    if not args.physics_only:
        prepare_visuals(tasks, args.roboarc, args.out)


if __name__ == "__main__":
    main()
