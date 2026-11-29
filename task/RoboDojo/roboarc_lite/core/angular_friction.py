"""Dissipative rolling and torsional contact couples for the released elliptic MJCF models."""

from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .contact_mobility import NormalMobility
from .contact_window import inclusion_margin


@dataclass(frozen=True)
class ContactLaw:
    sliding: float
    spin: float
    roll: float
    damping: float
    impedance: tuple
    inverse_weight: float
    margin: float

    def regularizer(self, separation, inverse_weight=None):
        low, high, width, midpoint, power = self.impedance
        x = min(abs(separation - self.margin) / width, 1.0) if width > 0 else 1.0
        if x < midpoint:
            y = x**power / midpoint ** (power - 1)
        else:
            y = 1 - (1 - x) ** power / (1 - midpoint) ** (power - 1)
        impedance = low + (high - low) * y
        weight = self.inverse_weight if inverse_weight is None else inverse_weight
        return weight * (1 - impedance) / impedance * self.sliding**2


class AngularFriction:
    """Apply equal and opposite contact couples once per solver substep.

    PhysX solves the normal and sliding contact. The last measured impulse supplies
    its normal load and the unused tangential budget of the source friction ellipse.
    Native angular velocities and link inertia bound the dissipative angular impulse.
    """

    def __init__(self, env):
        self.model, self.dt = env.model, env.sub_dt
        self.native_spin_pairs = getattr(env, "native_spin_pairs", frozenset())
        model, author = env.model, env.author
        if int(model.opt.cone) != int(mujoco.mjtCone.mjCONE_ELLIPTIC):
            raise ValueError("Angular contact coupling requires an elliptic source cone")
        paths = [author.paths[b] for b in author.rigid]
        self.view = env.simview.create_rigid_body_view(paths)
        lookup = {path: i for i, path in enumerate(self.view.prim_paths)}
        self.static = self.view.count
        self.indices = np.arange(self.static, dtype=np.int32)
        owners = author.owner[model.geom_bodyid]
        self.owner = np.array([lookup.get(author.paths[int(b)], self.static) for b in owners])
        self.owner[model.body_weldid[model.geom_bodyid] == 0] = self.static
        # The tensor API expresses inertia at the COM in the rigid-body prim frame.
        self.mobility = (
            NormalMobility(env, self.view)
            if int(model.opt.enableflags) & int(mujoco.mjtEnableBit.mjENBL_DIAGEXACT)
            else None
        )
        self.refresh_inertias()
        self.explicit = {
            tuple(sorted((int(a), int(b)))): i for i, (a, b) in enumerate(zip(model.pair_geom1, model.pair_geom2))
        }
        self.cache = {}
        self.filters_changed = False

    def refresh_inertias(self):
        """Refresh the native inertial response after a runtime mass or inertia edit."""
        self.inverse_body = self.view.get_inv_inertias().copy().reshape(-1, 3, 3)
        if self.mobility is not None:
            self.mobility.refresh()

    def _law(self, a, b):
        key = (a, b) if a <= b else (b, a)
        if key in self.cache:
            return self.cache[key]
        m = self.model
        pair = self.explicit.get(key)
        if pair is not None:
            dim = m.pair_dim[pair]
            sliding, spin, roll = m.pair_friction[pair, [0, 2, 3]]
            solimp = m.pair_solimp[pair]
            friction_ref = m.pair_solreffriction[pair]
            solref = friction_ref if np.any(friction_ref) else m.pair_solref[pair]
            friction = m.pair_friction[pair]
            if dim >= 4 and (friction[0] != friction[1] or (dim == 6 and friction[3] != friction[4])):
                raise ValueError("An anisotropic explicit angular pair requires its material tangent frames")
        else:
            if m.geom_priority[a] != m.geom_priority[b]:
                g = a if m.geom_priority[a] > m.geom_priority[b] else b
                dim = m.geom_condim[g]
                sliding, spin, roll = m.geom_friction[g]
                solref, solimp = m.geom_solref[g], m.geom_solimp[g]
            else:
                dim = max(m.geom_condim[a], m.geom_condim[b])
                sliding, spin, roll = np.maximum(m.geom_friction[a], m.geom_friction[b])
                mix_a, mix_b = m.geom_solmix[[a, b]]
                weight = mix_a / (mix_a + mix_b) if mix_a + mix_b > 1e-15 else 0.5
                solimp = weight * m.geom_solimp[a] + (1 - weight) * m.geom_solimp[b]
                refs = m.geom_solref[[a, b]]
                solref = weight * refs[0] + (1 - weight) * refs[1] if np.all(refs[:, 0] > 0) else np.minimum(*refs)
        law = None
        if dim >= 4:
            # mj_makeImpedance scales angular-row R by (mu_slide / mu_angular)^2.
            # Positive solref is a time constant. Direct-format solref supplies
            # the damping coefficient as a negative number.
            solimp = solimp.copy()
            solimp[[0, 1, 3]] = np.clip(solimp[[0, 1, 3]], 0.0001, 0.9999)
            solimp[4] = max(1.0, solimp[4])
            tau = solref[0]
            if tau > 0 and not (int(m.opt.disableflags) & int(mujoco.mjtDisableBit.mjDSBL_REFSAFE)):
                tau = max(tau, 2 * self.dt)
            damping = (2 / tau if tau > 0 else -solref[1]) / solimp[1]
            weight = m.body_invweight0[m.geom_bodyid[a], 0] + m.body_invweight0[m.geom_bodyid[b], 0]
            law = ContactLaw(
                sliding,
                spin,
                roll if dim == 6 else 0.0,
                damping,
                tuple(solimp),
                weight / m.opt.impratio,
                inclusion_margin(m, a, b, pair),
            )
        self.cache[key] = law
        return law

    def apply(self, contacts):
        rows = []
        check_masks = self.filters_changed
        self.filters_changed = False
        for contact in contacts:
            a, b = contact["geom_a"], contact["geom_b"]
            if check_masks:
                m = self.model
                if not (m.geom_contype[a] & m.geom_conaffinity[b] or m.geom_contype[b] & m.geom_conaffinity[a]):
                    if tuple(sorted((a, b))) not in self.explicit:
                        continue
            law = self._law(a, b)
            if law is None or not (law.spin or law.roll):
                continue
            spin = law.spin
            if self.native_spin_pairs:
                pair = tuple(sorted((contact["collider_a"], contact["collider_b"])))
                if pair in self.native_spin_pairs:
                    spin = 0.0
                    if not law.roll:
                        continue
            rows.append(
                (
                    self.owner[a],
                    self.owner[b],
                    contact["normal"],
                    contact["force_n"],
                    law.sliding,
                    spin,
                    law.roll,
                    law.damping,
                    law.regularizer(contact["separation_m"], 1.0)
                    if self.mobility is not None
                    else law.regularizer(contact["separation_m"]),
                    contact["position_m"],
                )
            )
        if not rows:
            return
        a, b, normals, forces, sliding, spin, roll, damping, resistance, points = map(np.asarray, zip(*rows))
        normal_load = np.einsum("ij,ij->i", normals, forces)
        loaded = normal_load > 0
        if not loaded.any():
            return
        tangent = forces - normal_load[:, None] * normals
        max_slide = normal_load * sliding
        used = np.divide(
            np.linalg.norm(tangent, axis=1), max_slide, out=np.zeros_like(normal_load), where=max_slide > 0
        )
        capacity = normal_load * np.sqrt(np.maximum(0.0, 1.0 - used**2))
        velocities = np.zeros((self.static + 1, 3))
        velocities[:-1] = self.view.get_velocities()[:, 3:]
        poses = self.view.get_transforms()
        frames = Rotation.from_quat(poses[:, 3:]).as_matrix()
        inverse = np.zeros((self.static + 1, 3, 3))
        inverse[:-1] = frames @ self.inverse_body @ frames.transpose(0, 2, 1)
        active = loaded & (capacity > 0)
        if self.mobility is not None and active.any():
            # Elliptic tangential R derives from the normal Jacobian row at this
            # contact point, including the shared coordinates of articulated links.
            weight = self.mobility.evaluate(a[active], b[active], points[active], normals[active], poses, inverse)
            resistance[active] *= weight / self.model.opt.impratio
        torque = np.zeros_like(velocities)
        for j in np.flatnonzero(active):
            i1, i2, normal = a[j], b[j], normals[j]
            slip = velocities[i1] - velocities[i2]
            axial = slip @ normal
            # The kinetic torque opposes slip on the axis-scaled friction ellipse.
            direction = roll[j] ** 2 * slip + (spin[j] ** 2 - roll[j] ** 2) * axial * normal
            norm_squared = slip @ direction
            if norm_squared <= 1e-30:
                continue
            moment = direction * (capacity[j] / np.sqrt(norm_squared))
            acc1, acc2 = inverse[i1] @ moment, inverse[i2] @ moment
            mobility = moment @ (acc1 + acc2)
            if mobility <= 0:
                continue
            power = slip @ moment
            # Bound the impulse before it can reverse slip. The source regularizer
            # supplies a viscous low-speed branch inside the angular Coulomb cone.
            scale = min(
                1.0, power / (self.dt * mobility), damping[j] * power / (mobility + resistance[j] * capacity[j] ** 2)
            )
            torque[i1] -= scale * moment
            torque[i2] += scale * moment
            velocities[i1] -= self.dt * scale * acc1
            velocities[i2] += self.dt * scale * acc2
        live = torque[:-1].astype(np.float32)
        indices = self.indices[np.any(live != 0, axis=1)]
        if indices.size:
            self.view.apply_forces_and_torques_at_position(None, live, None, indices, True)
