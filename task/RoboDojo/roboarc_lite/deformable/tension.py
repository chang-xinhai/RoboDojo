"""Released inertia guard for net loads observable on the identifiable cuts of an open strand."""
import numpy as np


class TensionGuard:
    def __init__(self, env, rod):
        import mujoco

        self.rod = rod
        self.ids = np.asarray(rod.bodies, int)
        self.idx = np.full(env.model.nbody, -1, int)
        self.idx[self.ids] = np.arange(len(self.ids))
        self.mass = env.model.body_mass[self.ids, None]
        self.unit = rod._tg["unit"]
        self.guard = rod._tg
        self.on_n = self.guard["on"] * self.unit
        types = np.isin(env.model.eq_type, [mujoco.mjtEq.mjEQ_CONNECT, mujoco.mjtEq.mjEQ_WELD])
        ends = np.isin(env.model.eq_obj1id, self.ids) | np.isin(env.model.eq_obj2id, self.ids)
        self.other_constraints = np.flatnonzero(types & ends & (self.guard["eq2joint"] < 0))
        self.scale = np.ones(len(self.ids))
        self.previous_vel = None
        self.external = None
        self.constraint_links = np.stack((env.model.eq_obj1id[self.other_constraints],
                                          env.model.eq_obj2id[self.other_constraints]), axis=1)
        self.constraint_links = np.where(self.constraint_links >= 0, self.idx[self.constraint_links], -1)
        self.cuts = np.arange(len(self.ids) - 1)
        self.previous_anchor_range = self.last_support_range = None
        self.free_steps = self.partial_steps = self.measured_cuts = self.unmeasured_cuts = 0
        self.last_measured_cuts = 0
        self.accepted = self.welded = self.inconsistent = self.activations = 0
        self.peak_n = self.max_closure = 0.
        self.max_scale = 1.
        self.native = env._free_view
        lookup = {b:i for i,b in enumerate(env._free_bodies)}
        self.slots = np.array([lookup[i] for i in self.ids], dtype=np.int32)
        self.initial_inertias = self.native.get_inertias()[self.slots].copy()

    def restore_initial_inertias(self):
        if np.any(self.scale != 1.):
            current = self.native.get_inertias().copy()
            current[self.slots] = self.initial_inertias
            self.native.set_inertias(current, self.slots)

    def measure(self, env, com_velocity):
        if self.previous_vel is None:
            return
        self.last_support_range = self.previous_anchor_range
        known = self.external.copy()
        for e in env.contacts:
            i,j = self.idx[e["link_a"]], self.idx[e["link_b"]]
            if i >= 0:
                known[i] += e["force_n"]
            if j >= 0:
                known[j] -= e["force_n"]
        balance = self.mass * (com_velocity - self.previous_vel) / env.sub_dt - known
        left = np.cumsum(balance, axis=0)[:-1]
        right = -np.cumsum(balance[::-1], axis=0)[::-1][1:]
        if self.previous_anchor_range is None:
            # Both free ends independently determine each cut. Their difference
            # tests whether an unmeasured external load entered this substep.
            closure = float(np.linalg.norm(left[0] - right[0]))
            self.max_closure = max(self.max_closure, closure)
            self.free_steps += 1
            if closure > min(.05, .002*float(self.on_n.min())):
                self.inconsistent += 1
                self.unmeasured_cuts += len(self.cuts)
                self.last_measured_cuts = 0
                return
            measured = np.ones(len(self.cuts), dtype=bool)
            loads = np.linalg.norm(.5 * (left + right), axis=1)
        else:
            self.welded += 1
            first, last = self.previous_anchor_range
            from_left, from_right = self.cuts < first, self.cuts >= last
            measured = from_left | from_right
            # An unknown reaction only contaminates a momentum sum that crosses
            # its anchor. Cuts between two supports have neither free-side sum.
            loads = np.zeros(len(self.cuts))
            loads[from_left] = np.linalg.norm(left[from_left], axis=1)
            loads[from_right] = np.linalg.norm(right[from_right], axis=1)
            self.partial_steps += 1
        self.last_measured_cuts = int(measured.sum())
        self.measured_cuts += self.last_measured_cuts
        self.unmeasured_cuts += len(measured) - self.last_measured_cuts
        if not self.last_measured_cuts:
            return
        self.accepted += 1
        self.peak_n = max(self.peak_n, float(loads.max()))
        ratio = loads / self.unit
        link = np.maximum(np.r_[ratio,0.], np.r_[0.,ratio])
        g = self.guard
        complete = np.r_[measured, True] & np.r_[True, measured]
        # An observable neighbour can require more inertia even if another
        # neighbour is unobservable. Decay only when both incident cuts permit it.
        retained = np.where(complete, self.scale*g["decay"], self.scale)
        updated = np.maximum(np.where(link > g["on"], link/g["ref"], 1.), np.maximum(1., retained))
        updated[updated < 1.+1e-9] = 1.
        updated_mask = updated != self.scale
        if not updated_mask.any():
            return
        up = updated > self.scale
        inertia = self.native.get_inertias().copy()
        inertia[self.slots[updated_mask]] = self.initial_inertias[updated_mask]*updated[updated_mask,None]
        self.native.set_inertias(inertia, self.slots[updated_mask])
        if up.any():
            vel = self.native.get_velocities().copy()
            # Native tensor velocities are at the body COM. Isotropic scaling of
            # all 3 principal moments conserves its angular momentum by this ratio.
            vel[self.slots[up],3:] *= (self.scale[up]/updated[up])[:,None]
            self.native.set_velocities(vel, self.slots[up])
        self.max_scale = max(self.max_scale,float(updated.max()))
        self.activations += np.count_nonzero(up)
        self.scale = updated
        env.sync_shadow()

    def start(self, env, velocity, force):
        active = self.constraint_links[env.data.eq_active[self.other_constraints].astype(bool)]
        anchors = active[active >= 0]
        self.previous_anchor_range = (int(anchors.min()), int(anchors.max())) if anchors.size else None
        self.previous_vel = velocity.copy()
        self.external = force + self.mass * env.model.opt.gravity

    def report(self):
        return dict(accepted_steps=self.accepted, external_weld_steps=self.welded,
                    inconsistent_balance_steps=self.inconsistent, inertia_increases=int(self.activations),
                    peak_measured_node_load_n=self.peak_n if self.accepted else None,
                    supported_steps=self.partial_steps, measured_cut_samples=self.measured_cuts,
                    unmeasured_cut_samples=self.unmeasured_cuts, last_measured_cuts=self.last_measured_cuts,
                    support_range=self.last_support_range, total_cuts=len(self.cuts), max_balance_residual_n=self.max_closure if self.free_steps else None,
                    max_inertia_scale=self.max_scale)
