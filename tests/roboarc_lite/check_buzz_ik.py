"""Check two measured, near-limit Cartesian requests against the released Franka kinematics."""

import argparse
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from task.RoboDojo.buzz_wire.robot import ARM, FrozenRobot, _compile


def check(instance, source):
    robot = FrozenRobot.__new__(FrozenRobot)
    robot.model = _compile(instance, source)
    robot.data = mujoco.MjData(robot.model)
    robot.ids = np.array([robot.model.joint(name).id for name in ARM])
    robot.hand = robot.model.body("hand").id
    lower, upper = robot.model.jnt_range[robot.ids].T
    seed = [0.23704067, 1.76276790, -2.48707520, -0.44410536, 0.56389076, 0.52380490, 2.17010536]
    # The two independently run policies requested similar wrist motions at
    # the bend. Express each request in the current TCP frame for either mount.
    cases = [
        ([0.25479409, 1.74756491, -2.44504738, -0.45797908, 0.53601217, 0.53361303, 2.17396641],
         [-0.00413216, -0.00012335, 0.00054782], [0.00273188, 0.01666121, 0.00511644]),
        ([0.24494980, 1.74425614, -2.47251821, -0.44089690, 0.56482244, 0.52461553, 2.17619753],
         [-0.00405478, -0.00028413, 0.00092422], [0.00085358, 0.01884917, 0.00514772]),
    ]
    for measured, offset, turn in cases:
        measured = np.asarray(measured)
        pos, quat = robot.fk(measured)
        frame = Rotation.from_quat(quat, scalar_first=True)
        target = pos + frame.apply(offset)
        rotation = frame * Rotation.from_rotvec(turn)
        with patch.object(robot, "positions", return_value=measured):
            q = robot.ik(target, rotation.as_quat(scalar_first=True), seed)
            np.testing.assert_array_equal(robot.ik(pos, quat), measured)
        reached, orientation = robot.fk(q)
        error = (rotation * Rotation.from_quat(orientation, scalar_first=True).inv()).magnitude()
        assert np.all((q >= lower) & (q <= upper))
        assert np.linalg.norm(reached - target) < 3e-5 and error < 1e-5


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance", type=Path, required=True)
    parser.add_argument("--roboarc", type=Path, required=True)
    args = parser.parse_args()
    check(args.instance, args.roboarc)
