"""Replay frozen RoboARC tabletop scenes in PhysX."""


def __getattr__(name):
    if name == "MJCFPhysX":
        from .physics import MJCFPhysX

        return MJCFPhysX
    if name == "FrozenPhysXTask":
        from .frozen import FrozenPhysXTask

        return FrozenPhysXTask
    raise AttributeError(name)
