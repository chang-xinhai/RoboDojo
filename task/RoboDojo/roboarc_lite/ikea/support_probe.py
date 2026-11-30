"""Run the published IKEA365 support load on an independent PhysX scene."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


def _save(start, directory):
    arrays = {"last_target": start.pop("last_target")}
    for group in ("raw", "sampled_body_fields"):
        arrays.update({group + "/" + k: v for k, v in start.pop(group).items()})
    arrays.update({"contacts/" + k: v for k, v in vars(start.pop("contacts")).items()})
    np.savez(directory / "arrays.npz", **arrays)
    (directory / "state.json").write_text(json.dumps(start, default=lambda value: value.tolist(), allow_nan=False))


def _restore(directory):
    from task.RoboDojo.roboarc_lite.ikea.measurements import Contacts

    state = json.loads((directory / "state.json").read_text())
    contacts = Contacts([], [], [], [], [])
    state.update(raw={}, sampled_body_fields={}, contacts=contacts)
    with np.load(directory / "arrays.npz", allow_pickle=False) as arrays:
        state["last_target"] = arrays["last_target"]
        for key in arrays.files:
            if "/" in key:
                group, name = key.split("/", 1)
                if group == "contacts":
                    setattr(contacts, name, arrays[key])
                else:
                    state[group][name] = arrays[key]
    return state


def evaluate(task, seconds):
    import carb
    import mujoco

    from scripts.roboarc_lite.replay import code_identity

    # A second SimulationContext in this process would replace the active USD
    # stage. An independent process also preserves its contact warm start.
    with tempfile.TemporaryDirectory(prefix="roboarc-ikea365-support-") as scratch:
        directory = Path(scratch)
        _save(task.get_state(), directory)
        root = Path(__file__).resolve().parents[4]
        identity = code_identity(root, directory)
        (directory / "identity.json").write_text(json.dumps(identity))
        settings = carb.settings.get_settings()
        keys = ("/renderer/activeGpu", "/physics/cudaDevice", "/physics/numThreads",
                "/plugins/carb.tasking.plugin/threadCount", "/rtx/shaderDb/driverShaderCachePath")
        (directory / "kit.json").write_text(json.dumps({key: settings.get(key) for key in keys}))
        command = [
            sys.executable, "-m", __name__, str(directory), str(task.release.directory.parent),
            str(task.release.package.parents[1]), str(Path(mujoco.__file__).resolve().parents[1]), str(seconds),
        ]
        with (directory / "worker.log").open("w+") as log:
            try:
                subprocess.run(command, cwd=root, stdout=log,
                               stderr=subprocess.STDOUT, check=True)
            except subprocess.CalledProcessError:
                log.seek(0)
                sys.stderr.writelines(log)
                raise
        output = json.loads((directory / "report.json").read_text())
        receipt = output["runtime"]
        receipt.update(physics_step=task.physics_steps, control_row=task.rows)
        return output["report"], receipt


def _worker():
    directory, scenes, roboarc, compiler = map(Path, sys.argv[1:5])
    seconds = float(sys.argv[5])
    del sys.argv[1:]
    sys.path.insert(0, str(compiler))
    from scripts.roboarc_lite.dependencies import use_ikea_compiler

    use_ikea_compiler(scenes)
    from isaacsim import SimulationApp

    inherited = json.loads((directory / "kit.json").read_text())
    kit_args = [f"--{key}={value}" for key, value in inherited.items() if value is not None and value != ""]
    config = dict(headless=True, create_new_stage=False, disable_viewport_updates=True,
                  multi_gpu=False, extra_args=kit_args)
    threads = inherited["/plugins/carb.tasking.plugin/threadCount"]
    if threads and threads > 0:
        config["limit_cpu_threads"] = threads
    for key, setting in (("active_gpu", "/renderer/activeGpu"), ("physics_gpu", "/physics/cudaDevice")):
        device = inherited[setting]
        if device is not None and device >= 0:
            config[key] = device
    app = SimulationApp(config)
    try:
        import carb

        from scripts.roboarc_lite.replay import loaded_files, model_compiler_identity
        from task.RoboDojo.roboarc_lite.ikea.task import IkeaTask

        task = IkeaTask("ikea365", scenes, roboarc, app, textured_floor=False)
        # This grading scene reads the live tensors and has no camera. Publish
        # transforms when a restored joint needs them, just as in batch replay.
        with task.sampled_usd(True):
            task.set_state(_restore(directory))
            report = type(task.monitor).support_probe(task.monitor, seconds)
        identity = json.loads((directory / "identity.json").read_text())
        runtime = dict(sha256=identity["sha256"], model_compiler=model_compiler_identity(),
                       files=loaded_files(Path(__file__).resolve().parents[4], identity),
                       kit_settings={key: carb.settings.get_settings().get(key) for key in inherited})
        (directory / "report.json").write_text(json.dumps(dict(report=report, runtime=runtime), allow_nan=False))
        task.engine.close()
    except BaseException:
        import traceback

        traceback.print_exc()
        app.close(exit_code=1)
        raise
    app.close()


if __name__ == "__main__":
    _worker()
