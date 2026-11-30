"""Represent the two published barrel welds with their released six-axis force response."""

from .clock_arm_response import ClockArm
from .clock_seat_response import MeasuredSeat, bind_force_weld


class WindingArm(ClockArm):
    def author(self, env):
        super().author(env)
        names = ("clock::seat_barrel", "clock::arbor_fix")
        self.barrel = MeasuredSeat()
        self.barrel.ids = [int(env.model.eq(name).id) for name in names]
        bind_force_weld(env, self.barrel.ids)

    def finalize_contact_shapes(self, env):
        from .clock_screw_head_response import apply_screw_pairs

        env.clock_screw_head_routes = apply_screw_pairs(env)

    def initialize(self, env):
        super().initialize(env)
        self.barrel.view = None
        self.barrel.diagnostics = []

    def before_substep(self, env):
        self.barrel.before_substep(env)
        super().before_substep(env)

    def describe(self, env, description):
        description = super().describe(env, description)
        description["clock_barrel_constraints"] = {
            env.model.eq(eid).name: {
                "path": str(env.author.constraints[eid][0].GetPath()),
                "active": bool(env.data.eq_active[eid]),
                "solref": env.model.eq_solref[eid].tolist(),
                "solimp": env.model.eq_solimp[eid].tolist(),
            }
            for eid in self.barrel.ids
        }
        return description
