"""Run the stationary and deliberate-metal-contact controls for a single frozen Buzz Wire scene."""

import argparse
import json
from pathlib import Path
import sys
import traceback
import xml.etree.ElementTree as ET


def check(task, instance):
    import numpy as np
    from omni.physx import get_physx_interface
    from scipy.spatial.transform import Rotation

    task.reset()
    home = task.describe()["home_action"]
    durations = []
    sub = get_physx_interface().subscribe_physics_on_step_events(lambda dt: durations.append(float(dt)), False, 0)
    supported = False
    initial = np.array(task.observe()["wand_pose_wxyz"][:3])
    for _ in range(4):
        idle = task.step(home)
        supported |= any("finish_support" in (v["role_a"], v["role_b"]) and v["touching"] for v in task.last_contacts)
        if idle["status"] != "running":
            break
    idle_result = dict(
        status=idle["status"],
        grade=idle["grade"],
        steps=idle["step"],
        physics_ticks=idle["physics_step"],
        substeps=idle["solver_substep"],
        observed_callback_count=len(durations),
        simulated_dt_sum_s=sum(durations),
        support_detected=supported,
        wand_displacement_mm=1000 * float(np.linalg.norm(idle["wand_pose_wxyz"][:3] - initial)),
        coverage=idle["metrics"].get("episode_contact_coverage_complete"),
        unknown=sorted(task.unknown),
    )
    del sub
    if not (
        idle["status"] == "running"
        and not idle["grade"]
        and idle_result["coverage"]
        and supported
        and len(durations) == idle["solver_substep"]
        and abs(sum(durations) - idle["sim_time"]) < 1e-6
    ):
        raise ValueError(f"Unexpected stationary scene or incomplete substep coverage: {idle_result}")

    # Fixture intervention only, deliberately overlaps the floating tool ring with bare metal.
    task.reset()
    xml = ET.parse(instance / "instance_assets/mujoco/scene.xml")
    wire = xml.find(".//worldbody/body[@name='wire::wire']")
    geoms = [n for n in wire.findall("geom") if "__wire_metal__" in n.get("name", "") and n.get("type") == "capsule"]
    geom = max(geoms, key=lambda n: np.fromstring(n.get("pos"), sep=" ")[2])

    def rotation(element):
        quat = np.fromstring(element.get("quat", "1 0 0 0"), sep=" ")
        return Rotation.from_quat(np.roll(quat, -1))

    base = rotation(wire)
    orient = base * rotation(geom)
    center = np.fromstring(wire.get("pos"), sep=" ") + base.apply(np.fromstring(geom.get("pos"), sep=" "))
    pos = center - orient.apply([task.describe()["loop_centerline_radius_m"], 0.0, 0.0])
    task.wand.set_transforms(np.r_[pos, orient.as_quat()][None, :].astype("f"), task.indices)
    task.wand.set_velocities(np.zeros((1, 6), "f"), task.indices)
    hit = task.step(home)
    touch = [
        e for e in task.last_contacts if e["touching"] and {e["role_a"], e["role_b"]} == {"wire_metal", "wand_metal"}
    ]
    contact_result = dict(
        source_geom=geom.get("name"),
        status=hit["status"],
        reason=hit["failure"],
        grade=hit["grade"],
        physics_ticks=hit["physics_step"],
        actual_touch_points=len(touch),
        observed_substeps=sorted({int(e["substep"]) for e in touch}),
    )
    if not (
        hit["status"] == "failure"
        and hit["failure"] == "wire_touched"
        and not hit["grade"]
        and hit["physics_step"] == 1
        and touch
    ):
        raise ValueError(f"Deliberate contact did not produce expected first-tick failure: {contact_result}")
    return idle_result, contact_result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--instance", type=Path, required=True)
    p.add_argument("--roboarc", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="New JSON result file")
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "width": 320, "height": 240, "multi_gpu": False, "limit_cpu_threads": 4})
    base = args.instance.parent.parent.name if args.instance.parent.name == "seeds" else args.instance.name
    result = dict(base=base, kind="controlled fixture diagnostic; excluded from policy outcomes")
    task = None
    try:
        from task.RoboDojo.task_registry import load_task_class

        task = load_task_class("buzz_wire_3d")[1](args.instance.resolve(), args.roboarc.resolve(), app)
        result["appearance_seed"] = task.describe()["appearance_seed"]
        result["idle"], result["contact"] = check(task, args.instance)
        result["passed"] = True
    except Exception:
        result.update(passed=False, error=traceback.format_exc())
    finally:
        with args.out.open("x") as output:
            json.dump(result, output, indent=2)
            output.write("\n")
        print(json.dumps(result), flush=True)
        if task is not None:
            task.close()
        app.close(exit_code=int(not result.get("passed")))
    return int(not result["passed"])


if __name__ == "__main__":
    sys.exit(main())
