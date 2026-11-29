"""RoboARC's fixed-contact stop and forcing diagnostics, fed by PhysX contacts."""

import numpy as np

STATIC = frozenset(("finish_support", "wood_stop", "wire_metal", "rest_sleeve", "ground", "table"))


class Safety:
    def __init__(self):
        self.static_stops = 0
        self.last_static_stop = None
        self.forcing_ticks = 0
        self.forcing_events = 0
        self.max_press_n = 0.0
        self.max_drive_fraction_while_pressing = 0.0

    def static_stop(self, rows, control_step):
        severe = [
            e
            for e in rows
            if e["separation_m"] < -0.005
            and (
                (e["role_a"] == "robot" and e["role_b"] in STATIC) or (e["role_b"] == "robot" and e["role_a"] in STATIC)
            )
        ]
        if not severe:
            return False
        hit = min(severe, key=lambda e: e["separation_m"])
        self.last_static_stop = dict(
            step=control_step, depth_m=-hit["separation_m"], shapes=[hit["shape_a"], hit["shape_b"]]
        )
        self.static_stops += 1
        return True

    def tick(self, rows, assisted, jaws, effort_fraction, dt):
        touching = [e for e in rows if e["touching"]]
        pinching = set()
        for e in touching:
            if e["role_a"].startswith("wand_") or e["role_b"].startswith("wand_"):
                for side, path in jaws.items():
                    if e["shape_a"].startswith(path + "/") or e["shape_b"].startswith(path + "/"):
                        pinching.add(side)
        held = assisted or (len(pinching) == 2)

        def is_own(role):
            return role == "robot" or (held and role.startswith("wand_"))

        force = sum(float(np.linalg.norm(e["force_n"])) for e in touching if is_own(e["role_a"]) != is_own(e["role_b"]))
        self.max_press_n = max(self.max_press_n, force)
        if force >= 20.0:
            self.max_drive_fraction_while_pressing = max(self.max_drive_fraction_while_pressing, effort_fraction)
        self.forcing_ticks = self.forcing_ticks + 1 if force >= 20.0 and effort_fraction >= 0.95 else 0
        if self.forcing_ticks == int(np.ceil(0.5 / dt - 1e-12)):
            self.forcing_events += 1

    def describe(self):
        return dict(
            drive_fraction_method="estimated_capped_PD_from_measured_q_qd",
            static_stops=self.static_stops,
            last_static_stop=self.last_static_stop,
            forcing_events=self.forcing_events,
            current_forcing_ticks=self.forcing_ticks,
            max_press_force_n=self.max_press_n,
            max_drive_fraction_while_pressing=self.max_drive_fraction_while_pressing,
        )
