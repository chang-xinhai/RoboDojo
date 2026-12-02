"""Compare two episodes, including a natural grasp, on a single Isaac Sim stage."""

import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
from stage_pose import check_stage_pose

from scripts.roboarc_lite.catalog import reference_for

PREFIXES = {
    "blanket-fold-01": 220,
    "bed-bolt-03": 1650,
    "bed-bolt-05": 540,
    "cast-coil-05": 410,
    "fiber-bundling-09": 650,
    "rope-threading-06": 200,
    "slotted-post-ring-02": 255,
    "wire-splicing-01": 205,
}


def check_recovered_grasp(task):
    from scipy.spatial.transform import Rotation

    active = [eid for eid in task.author.sensors if task.data.eq_active[eid]]
    assert active, "The fiber reference prefix must finish while holding the trunk"
    for eid in active:
        joint = task.author.constraints[eid][0]

        def frames():
            result = []
            for i in (0, 1):
                position = getattr(joint, f"GetLocalPos{i}Attr")().Get()
                q = getattr(joint, f"GetLocalRot{i}Attr")().Get()
                rotation = Rotation.from_quat([*q.GetImaginary(), q.GetReal()])
                result.append((np.array(position), rotation))
            return result

        acquired = frames()
        task.set_weld(eid, False)
        task.set_weld(eid, True, preserve_pose=False)
        assert joint.GetJointEnabledAttr().Get()
        for (p, r), (q, s) in zip(acquired, frames(), strict=True):
            np.testing.assert_allclose(q, p, atol=2e-6, rtol=0)
            assert (r.inv() * s).magnitude() < 2e-6, "Recovered drive axes differ from natural acquisition"


def check_rope_surfaces(task, loaded):
    from pxr import PhysxSchema, UsdShade

    m = task.model
    by_body = {}
    for g in np.flatnonzero(m.geom_margin > 0):
        path = task.author.shapes[g]
        surface = PhysxSchema.PhysxCollisionAPI(task.stage.GetPrimAtPath(path))
        np.testing.assert_allclose(surface.GetRestOffsetAttr().Get(), m.geom_margin[g], rtol=1e-6)
        by_body[task.author.paths[int(m.geom_bodyid[g])]] = g

    assert len(by_body) == len(task.adapter.rope_records["rope"]["links"])
    view = task.simview.create_rigid_body_view(list(by_body))
    assert set(view.prim_paths) == set(by_body)
    rest = view.get_rest_offsets()
    contact = view.get_contact_offsets()
    # The stop spheres have zero margin, so the positive column identifies the original capsule.
    np.testing.assert_array_equal((rest > 0).sum(axis=1), np.ones(view.count))
    gids = [by_body[path] for path in view.prim_paths]
    np.testing.assert_allclose(rest.max(axis=1), m.geom_margin[gids], rtol=1e-6)
    assert np.all(contact[rest > 0] > rest[rest > 0])
    sdk = view.get_compliant_material_properties()[0][rest > 0]
    authored = []
    for g in gids:
        prim = task.stage.GetPrimAtPath(task.author.shapes[g])
        material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")[0].GetPrim()
        authored.append([material.GetAttribute("physxMaterial:" + key).Get()
                         for key in ("compliantContactStiffness", "compliantContactDamping")])
    np.testing.assert_allclose(sdk, authored, rtol=1e-6)
    low, high = m.geom_solimp[gids, :2].T
    time_constant, damping_ratio = m.geom_solref[gids].T
    # The published threading scene uses MuJoCo's reference-safety clamp.
    time_constant = np.maximum(2 * m.opt.timestep, time_constant)
    resistance = (1 - low) / low
    nominal = np.column_stack((low / (resistance * (high * time_constant * damping_ratio) ** 2),
                               2 / (resistance * high * time_constant)))
    if loaded:
        assert np.max(sdk[:, 0] / nominal[:, 0]) > 1.01, "No capsule stiffened under the registered load"
    else:
        np.testing.assert_allclose(sdk, nominal, rtol=1e-6)


def check_blanket_friction(task, refresh):
    """Compare SDK rail efforts and dry-hinge targets with the released rows at the same live pose."""
    import mujoco

    m = task.model
    source = mujoco.MjData(m)
    source.qpos[:] = task.data.qpos
    source.qvel[:] = task.data.qvel
    source.ctrl[:] = task._motor_controls
    for cloth in task.adapter.cloths:
        for body, wrench in cloth.cloth._xfrc.items():
            source.xfrc_applied[body] += wrench
    mujoco.mj_forward(m, source)
    mass = np.empty((m.nv, m.nv))
    mujoco.mj_fullM(m, source, mass)
    # The source engine assembles its signed passive and actuator derivatives
    # within implicitfast. Stepping this scratch MjData leaves the SDK scene at rest.
    mujoco.mj_step(m, source)
    derivative = np.empty_like(mass)
    mujoco.mju_sparse2dense(derivative, source.qDeriv, m.D_rownnz, m.D_rowadr, m.D_colind)
    mobility = np.linalg.inv(mass)
    inverse = mobility.diagonal()
    implicit_mobility = np.linalg.inv(mass - task.sub_dt * derivative)
    implicit_inverse = implicit_mobility.diagonal()
    # Rigid contact impulses are solved inside PhysX. Reconstruct the joint-only
    # contribution to the drive target from the original constraint forces.
    joint_rows = np.isin(source.efc_type, [mujoco.mjtConstraint.mjCNSTR_EQUALITY,
                                           mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF])
    projected = np.zeros(m.nv)
    mujoco.mj_mulJacTVec(m, source, projected, np.where(joint_rows, source.efc_force, 0.))
    measured_load = source.qfrc_smooth + projected
    unconstrained_acceleration = mobility @ measured_load
    implicit_acceleration = implicit_mobility @ measured_load
    checked = []
    for drive in task.adapter.dry_friction:
        if refresh:
            # Stage the next substep at this measured pose without advancing the clock.
            drive.update()
        rail_efforts = drive.rails.read_efforts()
        for eid in drive.rails.eids:
            original_rows = np.flatnonzero(
                (source.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY) & (source.efc_id == eid)
            )
            assert len(original_rows) == 1
            first = m.joint(int(m.eq_obj1id[eid])).name
            second = m.joint(int(m.eq_obj2id[eid])).name
            assert rail_efforts[first] == -rail_efforts[second]
            np.testing.assert_allclose(rail_efforts[first], source.efc_force[original_rows[0]], atol=4e-6, rtol=2e-6)
            if refresh:
                assert abs(rail_efforts[first]) > 0.1, "The grasp must apply a measurable bilateral rail force"
        for name, row in drive.readback().items():
            j = m.joint(name).id
            dof = m.jnt_dofadr[j]
            h, w, pv = task.sub_dt, inverse[dof], m.dof_damping[dof]
            d0, dmax = m.dof_solimp[dof, :2]
            p = w / implicit_inverse[dof]
            factor = 1 - h * 2 / (dmax * max(m.dof_solref[dof, 0], 2*h) * p)
            assert row["source_diagexact"]
            np.testing.assert_allclose(row["inverse_joint_inertia"], w, rtol=3e-6)
            np.testing.assert_allclose(row["sdk_drive_damping_nms_per_rad"], p*d0/(h*w*(1-d0)), rtol=3e-6)
            expected = factor * task.data.qvel[dof] + h * (
                implicit_acceleration[dof] - unconstrained_acceleration[dof] / p
            )
            np.testing.assert_allclose(row["uncoupled_velocity_multiplier"], factor, rtol=3e-6)
            np.testing.assert_allclose(row["sdk_target_velocity_rad_s"], expected, atol=1e-7, rtol=3e-6)
            correction = expected - factor * task.data.qvel[dof]
            np.testing.assert_allclose(row["coupled_target_velocity_correction_rad_s"], correction, atol=1e-7, rtol=3e-6)
            if refresh:
                assert abs(correction) > 1e-6, "The measured arm must exercise the coupled velocity target"
            np.testing.assert_allclose(row["sdk_force_limit_nm"], m.dof_frictionloss[dof], rtol=1e-6)
            np.testing.assert_allclose(row["sdk_friction_static_dynamic_viscous"], [0, 0, pv], rtol=1e-6)
            checked.append(name)
    assert set(checked) == {f"{hand}/{joint}" for hand in ("left", "right") for joint in ("shoulder", "elbow")}


def dirty_blanket_friction(task):
    for drive in task.adapter.dry_friction:
        view, slots = drive.view, drive.slots
        forces = view.get_dof_actuation_forces().copy()
        fingers = np.r_[drive.rails.first, drive.rails.second]
        forces[0, fingers] = 5.0
        view.set_dof_actuation_forces(forces, task._idx)
        np.testing.assert_array_equal(view.get_dof_actuation_forces()[0, fingers], forces[0, fingers])
        for get, set_value in [
            (view.get_dof_dampings, view.set_dof_dampings),
            (view.get_dof_max_forces, view.set_dof_max_forces),
            (view.get_dof_velocity_targets, view.set_dof_velocity_targets),
            (view.get_dof_friction_properties, view.set_dof_friction_properties),
        ]:
            values = get().copy()
            values[0, slots] = 0.25
            set_value(values, task._idx)
            np.testing.assert_array_equal(get()[0, slots], values[0, slots])


def fingerprints(task, cloth, solved=False):
    """Hash actual fields separately to identify the first divergent control and quantity."""
    d = task.data
    fields = dict(
        qpos=d.qpos, qvel=d.qvel, control=d.ctrl, position=d.xpos, orientation=d.xquat, time=d.time, welds=d.eq_active
    )
    if getattr(task.source_world, "_plastic", None):
        fields["plastic_rest"] = task.model.qpos_spring
    if cloth is not None:
        for drive in task.adapter.dry_friction:
            fields.update({f"rail_force_{name}": value for name, value in drive.rails.read_efforts().items()})
        fields.update(task._current_state["particles"][cloth.name])
        fields["vbd_positions"] = cloth.cloth.s0.particle_q.numpy()
        fields["vbd_velocities"] = cloth.cloth.s0.particle_qd.numpy()
        if solved:
            # The previous-position work array is initialized by the first solver step.
            fields["vbd_previous_positions"] = cloth.cloth.solver.particle_q_prev.numpy()
        for hand, pin in cloth.cloth.pins.items():
            fields[f"{hand}_vertices"] = pin["idx"]
            fields[f"{hand}_offsets"] = pin["offsets"]
        for hand, force in cloth.cloth.pin_force.items():
            fields[f"{hand}_force"] = force
    result = {}
    for name, value in fields.items():
        array = np.ascontiguousarray(value)
        result[name] = (array.shape, array.dtype.str, hashlib.sha256(array.view(np.uint8)).digest())
    return result


def episode(task, actions):
    obs = task.reset()
    check_stage_pose(task)
    plastic_dof_counts = {"fiber_bundling": 567, "wire_splicing": 480}
    task_id = task.instance["simulator"]["task_id"]
    if task_id in plastic_dof_counts:
        assert task.sim.get_physics_context().get_solver_type() == "PGS"
        count = 0
        for _, view, _, _, ball in task.arts:
            if ball:
                source_dofs, slots = ball[4:6]
                expected = task.model.dof_armature[source_dofs] + task.sub_dt * task.model.dof_damping[source_dofs]
                np.testing.assert_array_equal(view.get_dof_armatures()[0, slots], expected.astype(np.float32))
                count += slots.size
        assert count == plastic_dof_counts[task_id]
    if task.instance["simulator"]["task_id"] == "bed_bolt":
        from cooked_mesh import check_cooked_mesh

        if task.instance["simulator"]["variation_id"] == "bed_bolt_square":
            reaction = task.mechanism.helical_reaction
            np.testing.assert_array_equal(reaction.previous_velocity, task.data.qvel[reaction.dofs])
            assert reaction.torque(task.data) == 0
            assert task.adapter.friction.view is task._joint_view[reaction.joints[1]][0]
            routes = task.adapter.housing_routes["surfaces"]["bolt::bolt_shank"]
            for group in ("originals", "routed"):
                check_cooked_mesh(task, "bolt::bolt_shank", task.data.qpos, paths=routes[group])
        else:
            check_cooked_mesh(task, "bolt::bolt_shank", task.data.qpos)
    rope = task.instance["simulator"]["task_id"] == "rope_threading"
    if rope:
        check_rope_surfaces(task, loaded=False)
    cloth = next(iter(getattr(task.adapter, "cloths", ())), None)

    if cloth:
        check_blanket_friction(task, refresh=False)

    def sample(row, observation):
        active = set(cloth.cloth.pins) if cloth else set(observation["active_grasp_welds"])
        return row, fingerprints(task, cloth, solved=row > 0), active, observation["status"]

    yield sample(0, obs)
    for row, command in enumerate(actions, 1):
        observation = task.step(command)
        if rope and row == len(actions):
            check_rope_surfaces(task, loaded=True)
        if cloth and row == len(actions):
            check_blanket_friction(task, refresh=True)
        yield sample(row, observation)


def check(app, source, instances, name):
    from task.RoboDojo.tasks.roboarc_lite import roboarc_lite

    studio = instances.parent / "studio"
    if studio.is_dir():
        os.environ.setdefault("TOPOGYM_VISUAL_ASSET_ROOT", str(studio))
    with np.load(reference_for(name, source)[0]) as reference:
        actions = reference["actions"][: PREFIXES[name]]
    task = roboarc_lite(instances / (name + "-i01"), source, app)
    try:
        first = list(episode(task, actions))
        if name == "blanket-fold-01":
            dirty_blanket_friction(task)
            sheet = task.adapter.cloths[0].cloth
            previous = sheet.solver.particle_q_prev.numpy().astype(np.float64) + sheet.origin
            moved = float(np.linalg.norm(previous - sheet.birth, axis=1).max())
            speed = float(np.linalg.norm(sheet.s0.particle_qd.numpy(), axis=1).max())
            assert moved > 0 and speed > 0, (moved, speed)
            print(f"Before the second reset, {sheet.n} VBD positions had a peak displacement "
                  f"of {moved:.6g} m from birth and a peak speed of {speed:.6g} m/s.", flush=True)
        if name == "bed-bolt-03":
            reaction = task.mechanism.helical_reaction
            previous_views = [task._joint_view[j][0] for j in reaction.joints]
            reaction.previous_velocity[:] = [12.0, 34.0]
        grasp = next(
            (i for i, _, active, _ in first if active and (name != "blanket-fold-01" or active == {"left", "right"})),
            None,
        )
        if grasp is None:
            raise AssertionError("The released prefix did not exercise the expected physical grasp")
        for (i, before, held, status), (j, after, held_again, status_again) in zip(
            first, episode(task, actions), strict=True
        ):
            differences = [k for k in before.keys() | after.keys() if before.get(k) != after.get(k)]
            if i != j or held != held_again or status != status_again or differences:
                raise AssertionError(f"Repeat reset diverged at control {j}, fields {sorted(differences)}")
        if name == "bed-bolt-03":
            assert all(old is not task._joint_view[j][0] for old, j in zip(previous_views, reaction.joints))
        if name == "bed-bolt-05":
            # The published rule advances the ratchet's lower bound as the tool turns.
            joint = task.model.jnt("key::key_ratchet").id
            coords = int(task.model.jnt_qposadr[joint])
            root_view, slot = task._joint_view[joint]
            limits = root_view.get_dof_limits()[0, slot].copy()
            expected = task.model.jnt_range[joint] - task.model.qpos0[coords]
            np.testing.assert_allclose(limits, expected, rtol=1e-7, atol=1e-8)
            assert limits[0] > task.mechanism.initial_ranges[joint, 0] + 1e-5
            q, v, u = (value.copy() for value in (task.data.qpos, task.data.qvel, task.data.ctrl))
            task.cold_reset(q, v, u, task.data.time)
            rebuilt, slot = task._joint_view[joint]
            assert rebuilt is not root_view
            np.testing.assert_array_equal(rebuilt.get_dof_limits()[0, slot], limits)
            assert not task.mechanism.force_views
            from task.RoboDojo.roboarc_lite.core.physics import MJCFPhysX

            MJCFPhysX.step(task, u, substeps=1)
            task.reset()
            home, slot = task._joint_view[joint]
            np.testing.assert_allclose(home.get_dof_limits()[0, slot], task.mechanism.initial_ranges[joint],
                                       rtol=1e-7, atol=1e-8)
            first_after_home = task.step(actions[0])
            assert first_after_home["status"] == first[1][3]
            assert fingerprints(task, None, solved=True) == first[1][1]
        if name == "fiber-bundling-09":
            check_recovered_grasp(task)
        if name == "cast-coil-05":
            q, v, u = (field.copy() for field in (task.data.qpos, task.data.qvel, task.data.ctrl))
            time = task.data.time
            task.reset()
            task.cold_reset(q, v, u, time)
            np.testing.assert_allclose(task.data.qpos, q, atol=2e-6, rtol=0)
            np.testing.assert_allclose(task.data.qvel, v, atol=2e-6, rtol=0)
            np.testing.assert_array_equal(task.data.ctrl, u)
            assert task.data.time == time
            check_stage_pose(task)
        print(f"{name} matched {len(first)} states across both episodes. First expected grasp on row {grasp}.")
    finally:
        task.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roboarc", type=Path, required=True)
    parser.add_argument("--instances", type=Path, required=True)
    parser.add_argument("--task", choices=PREFIXES, default="blanket-fold-01")
    args = parser.parse_args()

    from task.RoboDojo.tasks.roboarc_lite import roboarc_lite

    roboarc_lite.prepare_runtime(args.instances / (args.task + "-i01"), args.roboarc)
    from isaacsim import SimulationApp

    app = SimulationApp(
        dict(
            headless=True,
            create_new_stage=False,
            disable_viewport_updates=True,
            multi_gpu=False,
            limit_cpu_threads=6,
            extra_args=["--/physics/numThreads=1"],
        )
    )
    try:
        check(app, args.roboarc.resolve(), args.instances.resolve(), args.task)
    except BaseException:
        import traceback

        traceback.print_exc()
        app.close(exit_code=1)
        raise
    app.close()
