"""Check Fiber's native-size box/capsule role observations at birth and the first PhysX step."""

import os
from types import SimpleNamespace

import mujoco
import numpy as np


def free_body(name, x, y, shape, size):
    return (f'<body pos="{x:.12f} {y:.12f} 1.17"><freejoint/>'
            f'<geom name="{name}" type="{shape}" size="{size}" mass=".01"/></body>')


def check(app):
    from topogym.world.mujoco.contacts import SubstepContactCollector

    from task.RoboDojo.roboarc_lite.core import FrozenPhysXTask, MJCFPhysX
    from task.RoboDojo.roboarc_lite.core.contact_window import SourceContactWindow
    from task.RoboDojo.roboarc_lite.core.contacts import sample_birth
    from task.RoboDojo.roboarc_lite.deformable.fiber_touch import FiberPadTouch

    # Match the full Fiber observation signature. All unpaired capsules are outside the pads' reach.
    gaps = (-2e-6, -10e-9, 20e-9, 20e-6)
    bodies = []
    for i, gap in enumerate(gaps):
        bodies.append(free_body(f"pad{i}", .20, .05*i, "box", ".011 .0033 .009375"))
        bodies.append(free_body(f"strand{i}", .20 + .011 + .0012 + gap, .05*i, "capsule", ".0012 .004"))
    for i in range(4, 160):
        bodies.append(free_body(f"strand{i}", 1 + .02*(i % 20), .02*(i // 20), "capsule", ".0012 .004"))
    bodies.append(free_body("arm", 1.081, 0, "sphere", ".001"))
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><option gravity="0 0 0" timestep=".000625"/><worldbody>' + "".join(bodies) + "</worldbody></mujoco>"
    )

    class Adapter:
        def before_substep(self, env):
            self.role_contact_sensor.capture()

    adapter = Adapter()
    env = MJCFPhysX(None, app, model=model, adapter=adapter)
    try:
        env.reset(model.qpos0.copy(), np.zeros(model.nv), np.zeros(model.nu))
        boxes = [model.geom(f"pad{i}").id for i in range(4)]
        strands = [model.geom(f"strand{i}").id for i in range(160)]
        arm = model.geom("arm").id
        collector = SubstepContactCollector(
            env, {g: "fiber_strand" for g in strands}, geometry_complete=True,
            robot_parts={**{g: "gripper" for g in boxes}, arm: "arm"}, robot_geometry_complete=True,
        )
        env.source_world = SimpleNamespace(_contact_collector=collector)
        env.contact_window = SourceContactWindow(model)
        sensor = adapter.role_contact_sensor = FiberPadTouch(env)
        assert len(sensor.pairs) == 640
        sample_birth(env, collector)
        birth = collector.summary
        assert birth["source"] == sensor.birth_source and birth["substeps_complete"]
        assert all(e["force_n"] is None for e in birth["events"])
        collector.begin(1)
        env._advance()
        FrozenPhysXTask._sample_collector(env, collector, 0)
        collector.end()

        def by_pair(events):
            return {tuple(sorted((e["geom_a"], e["geom_b"]))): e for e in events}

        at_birth, at_step = by_pair(birth["events"]), by_pair(collector.summary["events"])
        for i, nominal_gap in enumerate(gaps):
            pair = tuple(sorted((boxes[i], strands[i])))
            assert (pair in at_birth) == (pair in at_step) == (nominal_gap < 0), (pair, nominal_gap)
            if nominal_gap < 0:
                assert 0 < at_birth[pair]["penetration_m"] == at_step[pair]["penetration_m"]
        assert tuple(sorted((arm, strands[4]))) in at_birth.keys() & at_step.keys()
    finally:
        env.close()


if __name__ == "__main__":
    from isaacsim import SimulationApp

    gpu = int(os.environ.get("ROBOARC_ISAAC_GPU", "0"))
    app = SimulationApp(dict(headless=True, active_gpu=gpu, multi_gpu=False, physics_gpu=0,
                             limit_cpu_threads=3, extra_args=["--/physics/numThreads=1"]))
    try:
        check(app)
        print("Fiber pad/strand birth and first-step contacts passed.")
    finally:
        app.close()
