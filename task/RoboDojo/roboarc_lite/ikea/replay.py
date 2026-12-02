"""Replay an official bimanual IKEA trajectory in Isaac Sim and score measured PhysX state."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
import time


def dump(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False,
                              default=lambda x: x.tolist() if hasattr(x,"tolist") else str(x)) + "\n")
    tmp.replace(path)


def finish_traces(trace, valid_rows):
    import numpy as np

    for array in trace.values():
        array.flush()
        if valid_rows < len(array):
            path = Path(array.filename)
            trimmed = path.with_suffix(".trimmed.npy")
            try:
                np.save(trimmed, array[:valid_rows], allow_pickle=False)
                trimmed.replace(path)
            finally:
                trimmed.unlink(missing_ok=True)


def read_replay_actions(source, specified):
    """Score the same bytes that are identified in the launch and result records."""
    from scripts.roboarc_lite.catalog import load_catalog

    trajectory = Path(specified or source.reference)
    expected = load_catalog()["reference"][f"ikea-{source.name}"]["sha256"]
    digest = hashlib.sha256()
    with trajectory.open("rb") as original, NamedTemporaryFile(suffix=".npz") as snapshot:
        for chunk in iter(lambda: original.read(1024 * 1024), b""):
            digest.update(chunk)
            snapshot.write(chunk)
        snapshot.flush()
        actual = digest.hexdigest()
        if specified is None and actual != expected:
            raise ValueError(f"Official reference hash differs for ikea-{source.name}: {actual}")
        actions = source.read_actions(Path(snapshot.name))
    label = "official_reference" if actual == expected else "specified_trajectory"
    return actions, trajectory, actual, label


def run(args, app, release=None):
    import carb
    import numpy as np

    from scripts.roboarc_lite.media.capture import PhysXRecorder
    from scripts.roboarc_lite.replay import code_identity, loaded_files, model_compiler_identity
    from scripts.roboarc_lite.source_identity import source_identity

    from ..core.contact_wrenches import ContactWrenchStream
    from .camera import frame_grid
    from .source import ReleaseScene
    from .task import IkeaTask
    out = args.out.resolve()
    out.mkdir(exist_ok=False,parents=True)
    repo = Path(__file__).resolve().parents[4]
    identity = code_identity(repo, out)
    if release is None:
        scene_root = args.scenes or (args.instances.parent / "ikea/scenes")
        release = ReleaseScene(args.task, scene_root, args.roboarc)
    env = IkeaTask.from_release(release, app, textured_floor=args.record)
    identity["model_compiler"] = model_compiler_identity()
    source = env.release
    actions, trajectory, input_sha, input_source = read_replay_actions(source, args.trajectory)
    rows = len(actions)
    limit = min(args.max_rows or rows, rows)
    settle = int(round(env.source_api.SETTLE_S / env.control_dt))
    grid = frame_grid(rows,settle)
    sampled = set(grid)
    begin = time.monotonic()
    details = dict(task=f"roboarc-ikea-{source.name}-i00", backend="Isaac Sim PhysX", seed=0,
                   target_gpu=os.environ.get("ROBOARC_ISAAC_GPU"), input_rows=rows, row_limit=limit, input_trajectory=str(trajectory),
                   input_sha256=input_sha, source=input_source, actuators=list(source.acts), physics_dt=env.control_dt/4,
                   control_dt=env.control_dt, scene_binding_sha256=source.binding["scene_digest"],
                   compiled_home_sha256=source.source_state_sha, declared_home_sha256=source.binding["initial_state_sha256"],
                   camera_time_grid="release render_video.py: reset, ceil((rows+400)/750), end of final 1s hold",
                   cameras=env.cameras, selected_condition=("official source action replay" if input_source == "official_reference"
                                                            else "specified action replay"), capture=bool(args.record),
                   usd_publication="camera_samples" if args.ikea_sampled_usd else "every_physics_step")
    kit = carb.settings.get_settings()
    details["kit_settings"] = {name: kit.get(name) for name in (
        "/renderer/activeGpu", "/physics/cudaDevice", "/physics/numThreads", "/plugins/carb.tasking.plugin/threadCount",
    )}
    dump(out/"launch.json",details)
    trace = {}
    capacity = 1 + limit + (settle if limit == rows else 0)
    for name,width in (("qpos",env.model.nq),("qvel",env.model.nv),("applied",env.model.nu)):
        trace[name]=np.lib.format.open_memmap(out/(name+".npy"),mode="w+",dtype=np.float64,shape=(capacity,width))
    def record(row):
        trace["qpos"][row]=env.data.qpos
        trace["qvel"][row]=env.data.qvel
        trace["applied"][row]=env.last_target
    record(0)
    physically_completed=0
    end=settled=None
    stop="action_horizon"
    contacts = ContactWrenchStream(env, out / "contact_wrenches.jsonl.gz") if args.contact_wrenches else nullcontext()
    with contacts, env.sampled_usd(args.ikea_sampled_usd), (PhysXRecorder(env,out,fps=25,scale=1.) if args.record else nullcontext()) as camera:
        def observe_frame():
            if camera:
                if env.rows:
                    env.sync_render()
                camera.capture(env.observe())
                if env.rows == 0:
                    from PIL import Image
                    for name, (rgb, _, _) in camera.rgb.streams.items():
                        Image.fromarray(np.asarray(rgb.get_data())[..., :3]).save(out / (name + "-reset.png"))
        observe_frame()
        for index,target in enumerate(actions[:limit],1):
            env.step(target)
            physically_completed=index;record(index)
            if index in sampled:observe_frame()
            if index%args.progress_interval==0 or index==limit:
                dump(out/"progress.json",dict(control_rows=index,physics_steps=env.physics_steps,sim_time_s=float(env.data.time),
                     first_breakdown=env.validity.breakdown,weld_events=env.weld_events,wall_s=time.monotonic()-begin,
                     max_part_depth_mm=1000*env.validity.max_part_depth_m))
            if env.validity.breakdown and args.stop_on_breakdown:
                stop="absorbing_grader_breakdown";break
        end=env.status()
        if physically_completed==rows:
            last=actions[-1]
            for k in range(1,settle+1):
                env.step(last, settle_hold=True);record(physically_completed+k)
                if physically_completed+k in sampled:observe_frame()
            settled=env.status()
            # The official recorder always emits a separate final image.
            if (rows+settle) % max(1, int(np.ceil((rows+settle)/750)))==0:
                observe_frame()
        elif stop=="action_horizon":
            stop="requested_prefix"
        if physically_completed<rows and physically_completed not in sampled:
            observe_frame()
    valid_rows = 1 + physically_completed + (settle if settled is not None else 0)
    finish_traces(trace, valid_rows)
    verdict=None if settled is None else bool(end["success"] and settled["success"])
    if env.validity.breakdown:verdict=False
    report=dict(complete_action_horizon=physically_completed==rows,action_rows_executed=physically_completed,
                expected_action_rows=rows,trace_rows_valid=valid_rows,
                stop=stop,grade=verdict,sim_time_s=float(env.data.time),end=end,settled=settled,
                weld_events=env.weld_events,wall_s=time.monotonic()-begin,
                slew_clamped_control_ticks=env.referenced_grader.slewed_ticks)
    report.update(source=input_source, input_sha256=input_sha,
                  success=verdict, steps=physically_completed, sim_time=report["sim_time_s"])
    identity["upstream_source"] = source_identity(args.roboarc, f"ikea-{source.name}", source)
    identity["loaded_runtime_files"] = loaded_files(repo, identity)
    if env.support_runs:
        if any(probe["sha256"] != identity["sha256"] for probe in env.support_runs):
            raise RuntimeError("The IKEA support check used a different runtime from the recorded episode")
        identity["support_probes"] = env.support_runs
    dump(out/"code_identity.json", identity)
    dump(out/"result.json",report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task",required=True);p.add_argument("--roboarc",type=Path,required=True)
    p.add_argument("--instances",type=Path,default=Path("roboarc-lite-experiment/instances"))
    p.add_argument("--scenes",type=Path);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--trajectory",type=Path);p.add_argument("--max-rows",type=int)
    p.add_argument("--record",action=argparse.BooleanOptionalAction,default=True)
    p.add_argument("--contact-wrenches", action="store_true", help="Save unfiltered contact and friction impulses for every solver substep")
    p.add_argument("--ikea-sampled-usd", action="store_true",
                   help="Publish physical transforms to USD only on camera samples. Default publishes on each physics step.")
    p.add_argument("--stop-on-breakdown",action=argparse.BooleanOptionalAction,default=False)
    p.add_argument("--progress-interval",type=int,default=250)
    a=p.parse_args()
    if a.max_rows is not None and a.max_rows<1:p.error("--max-rows must be positive")
    if a.progress_interval<1:p.error("--progress-interval must be positive")
    def environment_integer(name, default, minimum):
        value = os.environ.get(name)
        if value is None:
            return default
        try:
            value = int(value)
        except ValueError:
            p.error(f"{name} must be an integer >= {minimum}")
        if value < minimum:
            p.error(f"{name} must be an integer >= {minimum}")
        return value

    # Kit stage loading and contact callbacks share this pool. Physics still uses one solver thread.
    workers = environment_integer("ROBOARC_KIT_THREADS", 16, 1)
    device = environment_integer("ROBOARC_ISAAC_GPU", None, 0)
    physics_device = environment_integer("ROBOARC_PHYSICS_GPU", device, 0)
    from .source import ReleaseScene

    # Compile and verify the bound XML before Kit starts its plugin threads.
    release = ReleaseScene(a.task, a.scenes or (a.instances.parent / "ikea/scenes"), a.roboarc)
    from isaacsim import SimulationApp
    config=dict(headless=True,width=512,height=288,multi_gpu=False,create_new_stage=False,
                disable_viewport_updates=True,limit_cpu_threads=workers,
                extra_args=["--/physics/numThreads=1","--/renderer/multiGpu/enabled=false"])
    if directory := os.environ.get("ROBOARC_SHADER_CACHE"):
        shader_cache = Path(directory).resolve()
        shader_cache.mkdir(parents=True, exist_ok=True)
        config["extra_args"].append(f"--/rtx/shaderDb/driverShaderCachePath={shader_cache}")
    if physics_device is not None:
        config["physics_gpu"] = physics_device
    if device is not None:
        config["active_gpu"] = device
        config["extra_args"].append(f"--/renderer/activeGpu={device}")
    app=SimulationApp(config)
    failed=True
    try:
        run(a,app,release);failed=False
    except Exception:
        import traceback
        details=traceback.format_exc()
        print(details,file=sys.stderr,flush=True)
        if a.out.is_dir():
            (a.out/"error.txt").write_text(details)
        raise
    finally:
        app.close(exit_code=int(failed))

if __name__=="__main__":
    main()
