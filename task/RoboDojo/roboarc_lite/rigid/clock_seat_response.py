"""Use the target's actual mass tensors, armatures and six spatial Jacobian rows at the two authored seat anchors."""

import numpy as np
from scipy.spatial.transform import Rotation


def rot(q):
    return Rotation.from_quat(q, scalar_first=True)


def drive_constants(m, eid, impedance=None):
    bodies = m.eq_obj1id[eid], m.eq_obj2id[eid]
    minimum, maximum = m.eq_solimp[eid, :2]
    if impedance is None:
        impedance = minimum
    tau, ratio = m.eq_solref[eid]
    tau = max(tau, 2 * m.opt.timestep)
    # Equality position rows are measured in metres. With coincident frames, the angular
    # residual is sin(rotation/2) times torquescale. Apply the same Jacobian on both sides.
    inv = m.body_invweight0[list(bodies)].sum(axis=0)
    resistance = inv * (1 - impedance) / impedance
    jac2 = np.array([1.0, (0.5 * m.eq_data[eid, 10]) ** 2])
    stiffness = jac2 * impedance / (resistance * (maximum * tau * ratio) ** 2)
    damping = jac2 * 2 / (resistance * maximum * tau)
    return stiffness, damping


def source_impedance(model, eid, residual):
    lo, hi, width, mid, power = model.eq_solimp[eid]
    x = min(1.0, max(0.0, residual / width))
    y = x**power / mid ** (power - 1) if x < mid else 1 - (1 - x) ** power / (1 - mid) ** (power - 1)
    return lo + (hi - lo) * y


def current_impedance(env, eid):
    m = env.model
    d = env.data
    row = m.eq_data[eid]
    a, b = m.eq_obj1id[eid], m.eq_obj2id[eid]
    ra, rb = rot(d.xquat[a]), rot(d.xquat[b])
    dx = d.xpos[a] + ra.apply(row[3:6]) - d.xpos[b] - rb.apply(row[:3])
    rq = (ra * rot(row[6:10])).inv() * rb
    residual = np.linalg.norm(np.r_[dx, row[10] * rq.as_quat()[:3]])
    return source_impedance(m, eid, residual)


def bind_force_weld(env, ids):
    from pxr import UsdPhysics

    if not hasattr(env, "source_retention_drives"):
        env.source_retention_drives = {}
    for eid in ids:
        drives = []
        j, *rest = env.author.constraints[eid]
        new = UsdPhysics.Joint.Define(env.stage, j.GetPath())
        stiffness, damping = drive_constants(env.model, eid)
        for i, axis in enumerate(("transX", "transY", "transZ", "rotX", "rotY", "rotZ")):
            drive = UsdPhysics.DriveAPI.Apply(new.GetPrim(), axis)
            angular = int(i >= 3)
            units = np.pi / 180 if angular else 1.0
            drive.CreateTypeAttr("force")
            drive.CreateStiffnessAttr(float(stiffness[angular] * units))
            drive.CreateDampingAttr(float(damping[angular] * units))
            drive.CreateTargetPositionAttr(0.0)
            drive.CreateTargetVelocityAttr(0.0)
            drive.CreateMaxForceAttr(float("inf"))
            drives.append(drive)
        env.author.constraints[eid] = (new, *rest)
        env.source_retention_drives[eid] = (float(env.model.eq_solimp[eid, 0]), drives)


def skew(r):
    a, b, c = r
    return np.array([[0, -c, b], [c, 0, -a], [-b, a, 0]])


class MeasuredSeat:
    def before_substep(self, env):
        active = [eid for eid in self.ids if env.data.eq_active[eid]]
        if not active:
            return
        af = env.angular_friction
        if getattr(self, "view", None) is not af.view:
            self.view = af.view
            self.lookup = {p: i for i, p in enumerate(self.view.prim_paths)}
            self.last = {}
        if not hasattr(self, "diagnostics"):
            self.diagnostics = []
        poses = af.view.get_transforms().astype(float)
        orientation = Rotation.from_quat(poses[:, 3:]).as_matrix()
        centers = poses[:, :3] + np.einsum("nij,nj->ni", orientation, af.mobility.local_com)
        world_I = orientation @ af.inverse_body @ orientation.transpose(0, 2, 1)
        matrices = {}
        m, d = env.model, env.data
        for eid in active:
            row = m.eq_data[eid]
            owner_a, owner_b = int(m.eq_obj1id[eid]), int(m.eq_obj2id[eid])
            anchors = (
                d.xpos[owner_a] + d.xmat[owner_a].reshape(3, 3) @ row[3:6],
                d.xpos[owner_b] + d.xmat[owner_b].reshape(3, 3) @ row[:3],
            )
            axes = d.xmat[owner_b].reshape(3, 3).T
            spatial = np.zeros((6, 6))
            spatial[:3, :3] = axes
            spatial[3:, 3:] = axes
            joint_jac = {}
            inverse = np.zeros((6, 6))
            for b, anchor, sign in zip((owner_a, owner_b), anchors, (1, -1)):
                i = self.lookup[env.author.paths[env.author.owner[b]]]
                point = np.eye(6)
                point[:3, 3:] = -skew(anchor - centers[i])
                jac = sign * spatial @ point
                if i not in af.mobility.articulated:
                    minv = np.zeros((6, 6))
                    minv[:3, :3] = af.mobility.inverse_mass[i] * np.eye(3)
                    minv[3:, 3:] = world_I[i]
                    inverse += jac @ minv @ jac.T
                    continue
                arm, link = af.mobility.articulated[i]
                if arm not in matrices:
                    v = af.mobility.articulations[arm]
                    jj = v.get_jacobians()[0].astype(float)
                    mass = v.get_generalized_mass_matrices()[0].astype(float)
                    armature = v.get_dof_armatures()[0]
                    indices = np.arange(len(mass) - len(armature), len(mass))
                    mass[indices, indices] += armature
                    matrices[arm] = (jj, mass, v.max_links - len(jj))
                jj, mass, offset = matrices[arm]
                if link >= offset:
                    joint_jac[arm] = joint_jac.get(arm, 0) + jac @ jj[link - offset]
            for i, jj in joint_jac.items():
                inverse += jj @ np.linalg.solve(matrices[i][1], jj.T)
            diagonal = np.diag(inverse)
            imp = current_impedance(env, eid)
            mx = m.eq_solimp[eid, 1]
            tau = max(m.eq_solref[eid, 0], 2 * m.opt.timestep)
            ratio = m.eq_solref[eid, 1]
            resistance = diagonal * (1 - imp) / imp
            k = imp / (resistance * (mx * tau * ratio) ** 2)
            c = 2 / (resistance * mx * tau)
            _, drives = env.source_retention_drives[eid]
            # A source angular quaternion row has J/2 and acts on sin(angle/2);
            # both half-angle factors cancel with R when the row's own mobility is used.
            for n, drive in enumerate(drives):
                factor = 1 if n < 3 else np.pi / 180
                drive.GetStiffnessAttr().Set(float(k[n] * factor))
                drive.GetDampingAttr().Set(float(c[n] * factor))
            if self.last.get(eid) is None or env.substep == 0:
                self.diagnostics.append(
                    dict(
                        eq=eid,
                        source_time=float(d.time),
                        step=env.substep,
                        physical_raw_diagonal=diagonal.tolist(),
                        R_at_impedance=(resistance * np.r_[np.ones(3), np.full(3, (row[10] / 2) ** 2)]).tolist(),
                        K=k.tolist(),
                        C=c.tolist(),
                        impedance=imp,
                        frame_world=d.xmat[owner_b].tolist(),
                    )
                )
            self.last[eid] = True
