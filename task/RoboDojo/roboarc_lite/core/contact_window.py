"""Map PhysX contact reports to the released MuJoCo contact detection and constraint windows."""

import mujoco
import numpy as np

_OVERRIDE = int(mujoco.mjtEnableBit.mjENBL_OVERRIDE)


def inclusion_margin(model, a, b, pair):
    """Signed separation where MuJoCo creates a constraint for this pair."""
    if model.opt.enableflags & _OVERRIDE:
        return model.opt.o_margin
    if pair is not None:
        return model.pair_margin[pair]
    return model.geom_margin[a] + model.geom_margin[b]


class SourceContactWindow:
    def __init__(self, model):
        self.model = model
        self.explicit = {
            (min(a, b), max(a, b)): i for i, (a, b) in enumerate(zip(model.pair_geom1, model.pair_geom2, strict=True))
        }
        self.nonnegative_margins = not (np.any(model.geom_margin < 0) or np.any(model.pair_margin < 0))

    def exclude(self, event):
        """Return the source exclude flag, or None for a prediction outside its detection window."""
        distance = event["separation_m"]
        # A recorded SDK impulse is evidence of an actual solved load. PhysX
        # can apply it across a small positive separation while approaching.
        m = self.model
        override = m.opt.enableflags & _OVERRIDE
        if distance < 0.0 and (m.opt.o_margin >= 0 if override else self.nonnegative_margins):
            return 0
        if event["force_n"] is not None and any(event["force_n"]):
            return 0
        a, b = event["geom_a"], event["geom_b"]
        pair = self.explicit.get((a, b) if a < b else (b, a))
        margin = inclusion_margin(m, a, b, pair)
        if distance < margin:
            return 0
        gap = m.geom_gap[a] + m.geom_gap[b] if pair is None else m.pair_gap[pair]
        if distance <= margin + gap:
            return 1
        return None

    def rows(self, events):
        for event in events:
            flag = self.exclude(event)
            if flag is not None:
                yield event, flag
