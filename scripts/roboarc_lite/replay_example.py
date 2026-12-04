"""Run a published corrected seed-zero example with its recorded Isaac physics configuration."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "scripts/roboarc_lite/examples"
CASES = EXAMPLES / "corrected"
KEYHOLE_RUNNERS = {"cast-keyhole-03": "cast-keyhole-03/reproduce.py", "cast-keyhole-05": "reproduce.py"}
VARIANTS = {"ikea-ikea365": "140405", "fiber-bundling-09": "frozen"}
TASKS = ("bed-bolt-03", "bed-bolt-05", "blanket-fold-04", *KEYHOLE_RUNNERS, "fiber-bundling-09", "hedgehog-in-cage-07", "ikea-ikea365", "knot-untying-05")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def verify_result(case, out):
    result = read(out / "result.json")
    identity = read(out / "code_identity.json")
    expected = case["isaac"]
    measured_actions = result.get("input_sha256", result.get("candidate_sha256"))
    if case["task"].startswith("ikea-") and (out / "launch.json").is_file():
        launch_actions = read(out / "launch.json")["input_sha256"]
        if measured_actions is not None and measured_actions != launch_actions:
            raise ValueError("The IKEA launch and result identify different controls")
        measured_actions = launch_actions
    if measured_actions != case["actions_sha256"]:
        raise ValueError("The simulator recorded a different input trajectory")
    if identity["sha256"] != expected["source_sha256"]:
        raise ValueError("The measured source identity differs from the published run")
    compiler = identity["model_compiler"]
    if (compiler["runtime_version"] != expected["compiler_version"]
            or compiler["packaged_library_sha256"] != expected["compiled_library_sha256"]):
        raise ValueError("The loaded scene compiler differs from the published run")
    if case["task"].startswith("ikea-"):
        passed = result["end"]["success"] and result["settled"]["success"]
        rows = result["action_rows_executed"]
    else:
        passed = result.get("status") == "success"
        rows = result["executed_rows"]
    if result.get("grade") != 1 or not passed:
        raise SystemExit(f"{case['task']} finished with grade {result.get('grade')}. See {out / 'result.json'}")
    print(f"{case['task']} passed after {rows:,} controls. Results in {out}")


def execute(args, scratch):
    primary = read(CASES / f"{args.task}.json")
    case = read(CASES / f"{args.task}-{args.variant}.json") if args.variant else primary
    if case["isaac"]["source_sha256"] != primary["isaac"]["source_sha256"]:
        raise ValueError("The selected example requires a different physics configuration")
    actions = CASES / case["actions_file"]
    if digest(actions) != case["actions_sha256"]:
        raise ValueError("The published controls differ from the graded submission")
    archive = case.get("replay_package")
    if archive:
        path = CASES / archive["file"]
        if digest(path) != archive["sha256"]:
            raise ValueError(f"The recorded runner package differs: {path}")
        if path.suffix == ".zip":
            with zipfile.ZipFile(path) as package:
                package.extractall(scratch / "runner")
        else:
            with tarfile.open(path) as package:
                package.extractall(scratch / "runner", filter="data")

    prepared = args.instances.parent
    ikea = args.task.startswith("ikea-")
    instance = (prepared / "ikea/scenes" / args.task.removeprefix("ikea-") / "scene.xml" if ikea
                else args.instances / (args.task + "-i01") / "instance.json")
    if not instance.is_file():
        raise FileNotFoundError(f"Prepare {args.task} with roboarc-lite prepare --out {args.instances}")
    source_paths = [prepared / "source-geometry" / x for x in ("mujoco", "tetgen", "fcl")]
    source_paths.append(prepared / "ikea/source-python")
    paths = [str(p) for p in source_paths if p.is_dir()]
    paths.extend(p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p)
    paths.extend(map(str, (args.roboarc / "source", args.roboarc / "scripts/roboarc/shared")))
    env = os.environ.copy()
    env.update(ROBOARC_ISAAC_GPU=str(args.gpu), ROBOARC_PHYSICS_GPU="0", CUDA_VISIBLE_DEVICES=str(args.gpu),
               PYTHONDONTWRITEBYTECODE="1", ROBOARC_DEFER_RIGID_USD="1", OMNI_KIT_ACCEPT_EULA="YES", ACCEPT_EULA="Y")
    env.setdefault("TOPOGYM_VISUAL_ASSET_ROOT", str(prepared / "studio"))
    env.setdefault("TOPOGYM_ASSET_ROOT", str(args.roboarc / "source/assets"))
    env["PYTHONPATH"] = os.pathsep.join(paths)
    video = [] if args.no_video else ["--video"]
    if args.task in KEYHOLE_RUNNERS:
        if args.libstdcxx:
            library = args.libstdcxx.resolve(strict=True)
            env["LD_PRELOAD"] = os.pathsep.join(filter(None, (str(library), env.get("LD_PRELOAD"))))
        runner = scratch / "runner" / KEYHOLE_RUNNERS[args.task]
        cmd = [sys.executable, runner, "--roboarc", args.roboarc, "--instances", args.instances,
               "--actions", actions, "--out", args.out, "--isaac-python", sys.executable, "--gpu", str(args.gpu), *video]
        subprocess.run(cmd, check=True, env=env, cwd=scratch)
    else:
        restored = scratch / "record"
        subprocess.run([sys.executable, EXAMPLES / "recorded-runtimes.pyz", args.task, "corrected", restored], check=True)
        if digest(restored / "actions.npz") != primary["actions_sha256"]:
            raise ValueError("Archived runtime and example identify different controls")
        runtime = scratch / case["isaac"]["source_sha256"]
        (restored / "runtime").rename(runtime)
        # The archive has its own file-level identity. Its read-only revision lookup
        # points at the calling checkout, including shallow checkouts and worktrees.
        git_dir = subprocess.check_output(["git", "-C", ROOT, "rev-parse", "--absolute-git-dir"], text=True).strip()
        (runtime / ".git").write_text(f"gitdir: {git_dir}\n")
        env["PYTHONPATH"] = os.pathsep.join([str(runtime), *paths])
        if ikea:
            # This recorded IKEA module accepts a corrected trajectory directly.
            env.update(ROBOARC_KIT_THREADS="3", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
            cmd = [sys.executable, "-m", "task.RoboDojo.roboarc_lite.ikea.replay", "--task", args.task,
                   "--roboarc", args.roboarc, "--instances", args.instances, "--trajectory", actions,
                   "--out", args.out, "--ikea-sampled-usd"]
            if args.no_video:
                cmd.append("--no-record")
        elif args.task == "fiber-bundling-09":
            env.update(ROBOARC_KIT_THREADS="3", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
            cmd = [sys.executable, EXAMPLES / "replay_fiber.py", "--roboarc", args.roboarc,
                   "--instances", args.instances, "--trajectory", actions, "--out", args.out]
            if args.no_video:
                cmd.append("--no-video")
        elif args.task in {"bed-bolt-03", "bed-bolt-05", "blanket-fold-04"}:
            if args.task == "blanket-fold-04":
                env.update(ROBOARC_REGISTERED_SDK_MATERIAL=str(scratch / "runner"),
                           ROBOARC_CHECKOUT=str(ROOT), FOLD_MATERIAL_AUDIT=str(args.out / "material-at-reset.json"),
                           ROBOARC_KIT_THREADS="4", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
                entry = [EXAMPLES / "replay_blanket.py"]
            else:
                if args.task == "bed-bolt-05":
                    env.update(ROBOARC_KIT_THREADS="5", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
                entry = ["-m", "scripts.roboarc_lite.replay"]
            cmd = [sys.executable, *entry, "--task", args.task,
                   "--roboarc", args.roboarc, "--instances", args.instances, "--trajectory", actions, "--out", args.out]
            if args.no_video:
                cmd.append("--no-video")
        elif args.task == "hedgehog-in-cage-07":
            env.update(ROBOARC_ISAAC_PYTHON=sys.executable, ROBOARC_FROZEN_RUNTIME=str(runtime),
                       ROBOARC_CHECKOUT=str(runtime), ROBOARC_SOURCE=str(args.roboarc),
                       ROBOARC_INSTANCES=str(args.instances), ROBOARC_EXTRA_PYTHONPATH=os.pathsep.join(paths))
            cmd = ["bash", scratch / "runner/reproduce.sh", args.out, *video]
        else:
            # The archived Knot 05 runner accepts the two prepared inputs in this layout.
            project = scratch / "project"
            (project / "roboarc-lite-experiment").mkdir(parents=True)
            (project / "RoboARC").symlink_to(args.roboarc, target_is_directory=True)
            (project / "roboarc-lite-experiment/instances").symlink_to(args.instances, target_is_directory=True)
            runner = scratch / "runner/knot05-release/run.py"
            cmd = [sys.executable, runner, project, actions, args.out, *video]
        subprocess.run(cmd, check=True, cwd=runtime, env=env)

    verify_result(case, args.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--roboarc", type=Path, required=True)
    parser.add_argument("--instances", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=int(os.environ.get("ROBOARC_ISAAC_GPU", 0)))
    parser.add_argument("--variant", choices=sorted(VARIANTS.values()), help="Select another verified input for this task")
    parser.add_argument("--no-video", action="store_true", help="Run the physical task without recording RGB")
    parser.add_argument("--libstdcxx", type=Path,
                        help="Compatible libstdc++.so.6 for the Cast Keyhole contact SDKs on older Linux installations")
    args = parser.parse_args()
    if args.variant and args.variant != VARIANTS.get(args.task):
        parser.error(f"--variant {args.variant} does not apply to {args.task}")
    if args.libstdcxx and args.task not in KEYHOLE_RUNNERS:
        parser.error("--libstdcxx applies to the Cast Keyhole contact SDKs")
    args.roboarc, args.instances, args.out = [p.resolve() for p in (args.roboarc, args.instances, args.out)]
    if args.out.exists():
        parser.error(f"Output directory already exists: {args.out}")
    with tempfile.TemporaryDirectory(prefix="roboarc-example-") as folder:
        execute(args, Path(folder))


if __name__ == "__main__":
    main()
