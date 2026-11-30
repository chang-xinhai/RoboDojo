"""Closed-loop Cartesian wand controller for the RoboExact Isaac port.

Agent consumes only the public scene description and observations. There is
no simulation import, grade read, action playback, or object-state command.
All positions below are in world metres and action quaternions use WXYZ.
"""
import numpy as np
from scipy.spatial.transform import Rotation


UP = np.array([0., 0., 1.])
GRASP_PITCH_DEG = 60.0
GRASP_YAW_DEG = -30.0
PAD_REACH_M = .012
GRIP_HEIGHT_BIAS_M = .007
CLOSURE_TARGET = .70


def unit(a):
    return a / np.linalg.norm(a)


def rotation(pose):
    return Rotation.from_quat(np.roll(np.asarray(pose[3:7]), -1))


def pose(p, r):
    return np.r_[p, np.roll(r.as_quat(), 1)].tolist()


def angle(a, b):
    return (a.inv() * b).magnitude()


def between(a, b, fraction):
    return a * Rotation.from_rotvec((a.inv() * b).as_rotvec() * np.clip(fraction, 0., 1.))


def transverse(x, normal):
    return unit(x - np.dot(x, normal) * normal)


def frame(x, z):
    x = transverse(x, z)
    return Rotation.from_matrix(np.column_stack((x, np.cross(z, x), z)))


class Curve:
    def __init__(self, points):
        points = np.asarray(points)
        self.points = points[np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-8]]
        self.s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(self.points, axis=0), axis=1))]

    def at(self, s):
        return np.array([np.interp(s, self.s, col) for col in self.points.T])

    def tangent(self, s):
        return unit(self.at(s + .005) - self.at(s - .005))


class OrientationPlan:
    """Pick radial handle directions by minimizing motion and deck interference."""
    def __init__(self, rail, initial, final, tcp, grip, pitch):
        stations = np.linspace(0, rail.s[-1], int(rail.s[-1] / .004) + 2)
        base_z = rail.points[0, 2] - .010
        inside = unit(np.r_[rail.points[-1, :2] - rail.points[0, :2], 0.])
        side = np.cross(UP, inside)
        if np.dot(side, tcp - rail.points.mean(axis=0)) < 0:
            side *= -1
        theta = np.arange(72) * (2 * np.pi / 72)
        initial_x = initial.apply([1, 0, 0])
        initial_z = initial.apply([0, 0, 1])
        polarity = 1 if np.dot(rail.tangent(0), initial_z) > 0 else -1
        axes, costs = [], []
        for i, s in enumerate(stations):
            center = rail.at(s)
            tangent = polarity * rail.tangent(s)
            # At a descending leg, an oblique threading angle leaves space
            # beneath the handle and limits inversion of the robot hand.
            tilt = np.clip(-tangent[2], 0, 1) * np.clip(s / .045, 0, 1)
            z = unit(tangent + tilt * side * 1.25)
            prev = initial_x if i == 0 else axes[-1][0][:, 0]
            x0 = transverse(prev, z)
            y0 = np.cross(z, x0)
            xs = np.cos(theta)[:, None] * x0 + np.sin(theta)[:, None] * y0
            ys = np.cross(z, xs)
            zs = np.broadcast_to(z, xs.shape)
            candidates = np.stack((xs, ys, zs), axis=-1)
            axes.append(candidates)
            grip_points = center + xs * grip
            wrist_back = np.cos(pitch) * xs + np.sin(pitch) * zs
            wrist = grip_points + .095 * wrist_back
            # Plan against the observed deck height and favor wrist positions
            # on the robot side of the rail. The weights have metre units.
            floor_loss = 600. * np.maximum(base_z + .029 - wrist[:, 2], 0.) ** 2
            grasp_loss = 400. * np.maximum(base_z + .011 - grip_points[:, 2], 0.) ** 2
            reach = .06 * np.linalg.norm(wrist - tcp, axis=1) ** 2
            cost = (floor_loss + grasp_loss + reach) * (stations[1] - stations[0])
            if i == 0:
                cost += 20. * (1 - xs.dot(initial_x))
            if i == len(stations) - 1:
                cost += .08 * (1 - xs.dot(final.apply([1., 0., 0.])))
            costs.append(cost)
        backpointers, scores = [], costs[0]
        index = np.arange(len(theta))
        delta = (index[:, None] - index[None, :] + 36) % 72 - 36
        transition = .00008 * delta ** 2
        for cost in costs[1:]:
            table = scores[:, None] + transition
            backpointers.append(np.argmin(table, axis=0))
            scores = cost + table.min(axis=0)
        chosen = [int(np.argmin(scores))]
        for parents in reversed(backpointers):
            chosen.append(parents[chosen[-1]])
        self.stations = stations
        self.rotations = [Rotation.from_matrix(a[k]) for a, k in zip(axes, reversed(chosen))]

    def at(self, s):
        i = int(np.clip(np.searchsorted(self.stations, s, side='right') - 1, 0, len(self.stations)-2))
        f = (s - self.stations[i]) / (self.stations[i+1] - self.stations[i])
        return between(self.rotations[i], self.rotations[i+1], f)


class Agent:
    def __init__(self, description):
        self.scene = description
        self.rail = Curve(description['rail_world_m'])
        self.pitch = np.deg2rad(GRASP_PITCH_DEG)
        self.grip = np.array(description['grip_local_m'])
        self.finish = np.array(description['finish_pose_wxyz'])
        # At the insulated end the hand can set the near edge of the loop
        # onto the deck with the handle raised. Gravity lowers the handle
        # toward its specified azimuth while the receiver guides the loop.
        handle = rotation(self.finish).apply([1., 0., 0.])
        horizontal = transverse(handle, UP)
        pitch = np.deg2rad(56.)
        self.landing_r = frame(np.cos(pitch)*horizontal + np.sin(pitch)*UP,
                               np.sin(pitch)*horizontal - np.cos(pitch)*UP)
        radius = description['loop_centerline_radius_m']
        tube = description['wand_tube_radius_m']
        deck_estimate = self.finish[2] - tube - radius*abs(np.dot(handle,UP))
        self.touchdown = self.finish[:3].copy()
        self.touchdown[2] = deck_estimate + radius*np.sin(pitch) + tube + .00045
        self.phase = 'lift_for_transit'
        self.calls = 0
        self.adjustments = 0
        self.s = 0.
        self.ticks = 0
        self.decision = {}
        self.orientations = None

    def phase_change(self, name):
        self.phase = name
        self.ticks = 0

    def acquisition(self, obs):
        wand = np.asarray(obs['wand_pose_wxyz'])
        r = rotation(wand)
        grip = wand[:3] + r.apply(self.grip)
        x, y, z = r.as_matrix().T
        yaw = np.deg2rad(GRASP_YAW_DEG)
        x, y = np.cos(yaw) * x + np.sin(yaw) * y, -np.sin(yaw) * x + np.cos(yaw) * y
        approach = -np.cos(self.pitch) * x - np.sin(self.pitch) * z
        # Ordering the pad closing direction leaves a half turn about the
        # tool approach available for choosing a reachable wrist yaw.
        tx = unit(np.cross(y, approach))
        desired = frame(tx, approach)
        alternate = desired * Rotation.from_rotvec([0., 0., np.pi])
        if self.orientations is None:
            self.tool_yaw_flip = angle(self.tcp_r, alternate) < angle(self.tcp_r, desired)
            self.orientations = OrientationPlan(self.rail, r, rotation(self.finish), self.tcp, self.grip[0], self.pitch)
        if self.tool_yaw_flip:
            desired = alternate
        contact = grip - PAD_REACH_M * approach + UP * GRIP_HEIGHT_BIAS_M
        return contact, desired, approach

    def command(self, pos, rot, aperture, max_m=.016, max_r=.13):
        delta = np.asarray(pos) - self.tcp
        length = np.linalg.norm(delta)
        a = angle(self.tcp_r, rot)
        goal = self.tcp + delta * min(1., max_m / max(length, 1.e-12))
        goal_rot = between(self.tcp_r, rot, min(1., max_r / max(a, 1.e-12)))
        self.decision.update(phase=self.phase, phase_ticks=self.ticks,
                             requested_tcp_position_m=np.asarray(pos).tolist(),
                             tcp_error_m=float(length), tcp_error_rad=float(a))
        return {'tcp_pose_wxyz': pose(goal, goal_rot), 'gripper': float(aperture)}

    def move_wand(self, obs, goal, orient):
        wand = np.asarray(obs['wand_pose_wxyz'])
        wr = rotation(wand)
        # Re-estimate the grasp transform from simultaneous measured poses.
        # Move the loop center and ring orientation together. Independent
        # clipping of a long wrist translation and rotation can sweep the
        # ring into a bend even when the final TCP pose is safe.
        residual = np.asarray(goal) - wand[:3]
        if self.phase in ('traverse', 'land'):
            residual -= self.wand_drift(obs)
        pos_limit = .0038
        intermediate_center = wand[:3] + residual * min(1.,pos_limit/max(np.linalg.norm(residual),1e-9))
        fraction = min(1., .042/max(angle(wr,orient),1e-9))
        intermediate_r = between(wr,orient,fraction)
        rel = intermediate_r * wr.inv()
        target_r = rel * self.tcp_r
        target = intermediate_center + rel.apply(self.tcp - wand[:3])
        self.decision.update(loop_target_m=np.asarray(goal).tolist(), loop_error_m=float(np.linalg.norm(goal-wand[:3])),
                             loop_error_rad=float(angle(wr, orient)), planned_arclength_m=float(self.s))
        action = self.command(target, target_r, CLOSURE_TARGET, .009, .095)
        if self.phase in ('traverse','land'):
            q, _ = self.route_configuration(self.s)
            measured = np.asarray(obs['joint_positions'][:7])
            seed_delta = q - measured
            fraction = min(1., .12 / max(np.max(np.abs(seed_delta)), 1e-9))
            action['ik_seed'] = (measured + fraction * seed_delta).tolist()
        return action

    def wand_drift(self, obs):
        drift = .05 * np.asarray(obs['wand_velocity'][:3], dtype=float)
        if self.phase == 'traverse':
            lo = self.rail.at(max(0., self.s - .001))
            hi = self.rail.at(min(self.rail.s[-1], self.s + .001))
            tangent = np.asarray(hi) - lo
            tangent = tangent / max(np.linalg.norm(tangent), 1e-9)
            drift -= np.dot(drift, tangent) * tangent
        return drift * min(1., .0015 / max(np.linalg.norm(drift), 1e-9))

    def route_configuration(self, s):
        i = int(np.clip(np.searchsorted(ROBOT_KNOTS[:,0], s, side='right')-1, 0, len(ROBOT_KNOTS)-2))
        first, second = ROBOT_KNOTS[i:i+2]
        f = np.clip((s-first[0])/(second[0]-first[0]),0.,1.)
        q = first[1:8]*(1-f)+second[1:8]*f
        u = between(Rotation.from_quat(np.roll(first[8:],-1)),
                    Rotation.from_quat(np.roll(second[8:],-1)), f)
        return q,u

    def route_rotation(self, s):
        return self.route_configuration(s)[1]

    def open_joint_move(self, obs, target, aperture=0.):
        measured = np.asarray(obs['joint_positions'][:7])
        target = np.asarray(target)
        delta = target - measured
        self.decision.update(phase=self.phase,phase_ticks=self.ticks,
                             requested_arm_joints=target.tolist(),max_joint_error_rad=float(max(abs(delta))))
        return np.r_[measured+delta*min(1., .075/max(np.max(abs(delta)),1e-9)),aperture].tolist()

    def act(self, obs):
        self.calls += 1
        self.ticks += 1
        tcp = np.asarray(obs['tcp_pose_wxyz'])
        self.tcp, self.tcp_r = tcp[:3], rotation(tcp)
        wand = np.array(obs['wand_pose_wxyz'])
        wr = rotation(wand)
        acquired = bool(obs['grasp_active'])
        self.decision = {'tick': self.calls, 'grasp_active': acquired, 'loop_observed_m': wand[:3].tolist()}
        if self.phase == 'lift_for_transit':
            if self.ticks == 1:
                self.lift_pos = self.tcp.copy()
                self.lift_pos[2] = self.rail.points[:,2].max() + .101
                self.lift_r = self.tcp_r
            if np.linalg.norm(self.tcp - self.lift_pos) > .006:
                return self.command(self.lift_pos, self.lift_r, 0.)
            self.phase_change('high_transit')
        if self.phase == 'high_transit':
            contact, desired, approach = self.acquisition(obs)
            pre = contact - .064 * approach + UP * .032
            high = pre.copy()
            high[2] = self.lift_pos[2]
            if np.linalg.norm(self.tcp - high) > .006 or angle(self.tcp_r, desired) > .08:
                return self.command(high, desired, 0.)
            self.phase_change('hover')
        if self.phase in ('hover', 'descend', 'close'):
            contact, desired, approach = self.acquisition(obs)
            if self.phase == 'hover':
                pre = contact - .064 * approach + UP * .032
                if np.linalg.norm(self.tcp-pre) < .004 and angle(self.tcp_r, desired) < .06:
                    self.phase_change('descend')
                else:
                    return self.command(pre, desired, 0.)
            if self.phase == 'descend':
                if np.linalg.norm(self.tcp-contact) < .0020 and angle(self.tcp_r, desired) < .045:
                    self.phase_change('close')
                else:
                    return self.command(contact, desired, 0., .007)
            if self.phase == 'close':
                if acquired:
                    self.phase_change('settle_grasp')
                    self.pinch_pos,self.pinch_rot = self.tcp.copy(),self.tcp_r
                    self.initial_orientation = wr
                    self.initial_wand = wand[:3].copy()
                else:
                    return self.command(contact, desired, min(CLOSURE_TARGET, (self.ticks + 1)*.016), .003)

        if self.phase == 'settle_grasp':
            if self.ticks < 10:
                return self.command(self.pinch_pos,self.pinch_rot,CLOSURE_TARGET,.003,.03)
            self.phase_change('enter')
        if self.phase in ('enter','traverse','land') and not acquired:
            self.phase_change('lost_hold')
        if self.phase == 'enter':
            target = self.rail.at(.002)
            if np.linalg.norm(wand[:3]-target) < .0025:
                self.s = .002
                self.phase_change('traverse')
            else:
                return self.move_wand(obs, target, self.initial_orientation)
        if self.phase == 'traverse':
            pos = self.rail.at(self.s)
            r = self.route_rotation(self.s)
            candidate = min(self.s + .0018, self.rail.s[-1] - .0045)
            q0, _ = self.route_configuration(self.s)
            q1, r1 = self.route_configuration(candidate)
            pacing = min(1., .035/max(angle(r,r1),1e-9), .035/max(np.max(np.abs(q1-q0)),1e-9))
            pos_limit = .0023 if pacing > .8 else .0012
            angle_limit = .075 if pacing > .8 else .045
            offset = wand[:3] - pos
            predicted_offset = offset + self.wand_drift(obs)
            tracking_error = max(np.linalg.norm(offset), np.linalg.norm(predicted_offset))
            if tracking_error < pos_limit and angle(wr, r) < angle_limit:
                self.s = self.s + (candidate-self.s)*pacing
                pos, r = self.rail.at(self.s), self.route_rotation(self.s)
                if self.s >= self.rail.s[-1] - .00450001:
                    self.phase_change('land')
            return self.move_wand(obs, pos, r)
        if self.phase == 'land':
            r = self.route_rotation(self.rail.s[-1])
            dp = np.linalg.norm(wand[:3] - self.touchdown)
            a = angle(wr, r)
            if dp < .0022 and a < .10:
                self.phase_change('release')
                self.withdraw_from = self.tcp.copy()
                self.withdraw_rot = self.tcp_r
            else:
                return self.move_wand(obs, self.touchdown, r)
        if self.phase == 'release':
            if self.ticks > 15:
                self.phase_change('park_depart' if self.adjustments == 0 else 'withdraw')
            else:
                return self.command(self.withdraw_from, self.withdraw_rot, 0.)
        # Open-arm escape from the final carrying posture to a free position
        # on the positive-X side of the post, then a top-down approach. These
        # two waypoints were found by geometric collision checks on this robot.
        depart = [0.14317,0.33909,-0.43682,-1.61336,0.14446,1.90131,0.80397]
        prepare = [-0.01084,0.26532,-0.29294,-1.85564,0.08827,2.10843,0.40598]
        qmeas = np.asarray(obs['joint_positions'][:7])
        if self.phase == 'park_depart':
            if max(abs(qmeas-np.asarray(depart))) > .035:
                return self.open_joint_move(obs,depart)
            self.phase_change('park_observe')
        if self.phase == 'park_prepare':
            if max(abs(qmeas-np.asarray(prepare))) > .035:
                return self.open_joint_move(obs,prepare)
            self.phase_change('finish_hover')
        if self.phase in ('withdraw','park_observe'):
            first = self.phase=='park_observe'
            retreat = self.withdraw_from + UP*.09
            resting = self.open_joint_move(obs,depart) if first else self.command(retreat,self.withdraw_rot,0.)
            if self.ticks < (50 if first else 85) or self.adjustments >= 2:
                return resting
            target = rotation(self.finish)
            equivalent = target * Rotation.from_rotvec([np.pi,0.,0.])
            self.park_rot = target if angle(wr,target) < angle(wr,equivalent) else equivalent
            if np.linalg.norm(wand[:3]-self.finish[:3]) < .004 and angle(wr,self.park_rot)<.14:
                return resting
            self.adjustments += 1
            self.phase_change('park_prepare' if first else 'finish_hover')
            shaft = wr.apply([1.,0.,0.])
            self.setting_r = frame(transverse(shaft,UP), -UP)
            if first:
                return self.open_joint_move(obs,prepare)
        # A ring on the insulated descending post can slide onto the deck
        # when the grasp breaks. Reacquire it only after the measured wand
        # actually comes to rest near the finish side.
        if (self.phase == 'lost_hold' and self.s > self.rail.s[-1]-.24
                and self.ticks>50 and np.linalg.norm(wand[:3]-self.finish[:3])<.020):
            self.adjustments += 1
            shaft = wr.apply([1.,0.,0.])
            self.setting_r = frame(transverse(shaft,UP),-UP)
            normal = rotation(self.finish)
            reverse = normal*Rotation.from_rotvec([np.pi,0,0])
            self.park_rot = normal if angle(wr,normal)<angle(wr,reverse) else reverse
            self.phase_change('slide_prepare')
        if self.phase == 'slide_prepare':
            qstart=[.00684,.28522,-.33217,-1.83241,.10651,2.10033,.62925]
            if max(abs(qmeas-np.asarray(qstart)))>.033:
                return self.open_joint_move(obs,qstart)
            self.phase_change('finish_hover')
        if (self.phase=='finish_hover' and wr.apply([1.,0.,0.])[0]<-.35
                and not getattr(self,'side_pick',False)):
            self.side_pick=True
            self.side_waypoint=0
            self.phase_change('side_route')
            axis=transverse(wr.apply([1.,0.,0.]),UP)
            axis=-Rotation.from_rotvec(UP*np.deg2rad(-40.)).apply(axis)
            self.side_approach=-np.cos(np.deg2rad(40.))*axis-np.sin(np.deg2rad(40.))*UP
            lateral=np.cross(UP,axis)
            tcp_x=unit(np.cross(lateral,self.side_approach))
            self.setting_r=frame(tcp_x,self.side_approach)*Rotation.from_rotvec([0,0,np.pi])
        if self.phase=='side_retreat' and not getattr(self,'presized_grip',False):
            self.side_waypoint=1
            self.phase_change('side_route')
        if self.phase=='side_route':
            # Narrow the jaws at the outer waypoint, before approaching the
            # vertical post, so the fixture cannot become trapped between them.
            route=np.array([
                [.00684,.28522,-.33217,-1.83241,.10651,2.10033,.62925],
                [-.10079,.22289,-.45290,-1.79737,.00190,2.12438,.50757],
                [-.19938,.57871,-.42306,-1.47759,.57452,1.35192,1.14922],
                [-.24259,.64020,-.44211,-1.40325,.67257,1.19512,1.25815]])
            pregrip=.46 if self.side_waypoint>=2 else 0.
            if max(abs(qmeas-route[self.side_waypoint]))>.025:
                return self.open_joint_move(obs,route[self.side_waypoint],pregrip)
            if self.side_waypoint==1 and float(obs['joint_positions'][-1])<.425:
                return self.open_joint_move(obs,route[1],.46)
            if self.side_waypoint==1:
                self.presized_grip=True
            self.side_waypoint+=1
            if self.side_waypoint<len(route):
                return self.open_joint_move(obs,route[self.side_waypoint],.46 if self.side_waypoint>=2 else 0.)
            self.phase_change('finish_hover')
        if (getattr(self,'side_pick',False) and self.phase=='finish_grip' and not acquired
                and self.ticks>90 and float(obs['joint_positions'][-1])<.53
                and not getattr(self,'retracted_side_pick',False)):
            self.retracted_side_pick=True
            self.phase_change('side_retreat')
        if self.phase=='side_retreat':
            outward=wand[:3]+wr.apply(self.grip+np.array([.010,0,0]))
            back=outward-.040*self.side_approach+UP*.060
            if np.linalg.norm(self.tcp-back)>.003:
                return self.command(back,self.setting_r,.38,.008)
            self.phase_change('finish_hover')
        if self.phase.startswith('finish_'):
            grip = wand[:3] + wr.apply(self.grip) + UP*.0175
            high = grip + UP*.064
            if getattr(self,'side_pick',False):
                grip=wand[:3]+wr.apply(self.grip+np.array([.010,0.,0.]))-.012*self.side_approach+.007*UP
                high=grip+.060*UP-.018*self.side_approach
            if self.phase == 'finish_hover':
                if np.linalg.norm(self.tcp-high)>.004 or angle(self.tcp_r,self.setting_r)>.07:
                    return self.command(high,self.setting_r,.44 if getattr(self,'side_pick',False) else 0.)
                self.phase_change('finish_descend')
            if self.phase == 'finish_descend':
                if np.linalg.norm(self.tcp-grip)>.0016:
                    return self.command(grip,self.setting_r,.44 if getattr(self,'side_pick',False) else 0.,.006)
                self.phase_change('finish_grip')
            if self.phase == 'finish_grip':
                if not acquired:
                    return self.command(grip,self.setting_r,min(CLOSURE_TARGET,(.44 if getattr(self,'side_pick',False) else 0.)+(self.ticks+1)*.016),.003)
                self.raise_target = wand[:3] + UP*.010
                self.raise_rot = wr
                self.phase_change('finish_raise')
            if not acquired:
                self.phase_change('lost_hold')
            elif self.phase == 'finish_raise':
                if np.linalg.norm(wand[:3]-self.raise_target)>.0018:
                    return self.move_wand(obs,self.raise_target,self.raise_rot)
                self.phase_change('finish_align')
            if self.phase == 'finish_align':
                elevated = self.finish[:3]+UP*.010
                if np.linalg.norm(wand[:3]-elevated)>.0018 or angle(wr,self.park_rot)>.055:
                    return self.move_wand(obs,elevated,self.park_rot)
                self.phase_change('finish_lower')
            if self.phase == 'finish_lower':
                deposited=self.finish[:3]+UP*.0006
                if np.linalg.norm(wand[:3]-deposited)>.0035 or angle(wr,self.park_rot)>.08:
                    return self.move_wand(obs,deposited,self.park_rot)
                self.withdraw_from,self.withdraw_rot=self.tcp.copy(),self.tcp_r
                self.phase_change('release')
                return self.command(self.withdraw_from,self.withdraw_rot,0.)
        return self.command(self.tcp, self.tcp_r, 0.)


# Robot-only geometric plan. Each row is metric wire arclength, seven Panda IK
# seed coordinates, and the planned wand WXYZ orientation. Current measured
# poses determine each TCP target. This table was computed from the public
# geometry and our own measured grasp transform, without a reference motion.
ROBOT_KNOTS = np.fromstring("""
0.000000 -0.271169 0.391245 -0.329333 -1.861879 -0.354941 1.936673 -0.151486 0.876001 0.007471 -0.002430 0.482245
0.001698 -0.269289 0.389183 -0.329820 -1.861465 -0.358274 1.933384 -0.151244 0.875521 0.007070 -0.000966 0.483127
0.003396 -0.267893 0.386859 -0.330302 -1.861010 -0.360477 1.930422 -0.150854 0.875321 0.006576 -0.000121 0.483497
0.005094 -0.266807 0.384366 -0.330776 -1.860526 -0.361968 1.927661 -0.150448 0.875283 0.006047 0.000332 0.483574
0.006792 -0.265925 0.381765 -0.331236 -1.860022 -0.363011 1.925026 -0.150086 0.875335 0.005509 0.000533 0.483486
0.008491 -0.265164 0.379123 -0.331679 -1.859473 -0.363803 1.922417 -0.149850 0.875419 0.005002 0.000604 0.483338
0.010189 -0.264484 0.376461 -0.332108 -1.858884 -0.364431 1.919817 -0.149728 0.875518 0.004525 0.000591 0.483164
0.011887 -0.263859 0.373788 -0.332524 -1.858264 -0.364949 1.917220 -0.149697 0.875624 0.004072 0.000521 0.482975
0.013585 -0.263274 0.371111 -0.332931 -1.857615 -0.365391 1.914624 -0.149737 0.875733 0.003638 0.000411 0.482781
0.015283 -0.262708 0.368458 -0.333329 -1.856917 -0.365800 1.911988 -0.149877 0.875832 0.003237 0.000296 0.482606
0.016981 -0.262154 0.365833 -0.333719 -1.856171 -0.366185 1.909312 -0.150101 0.875920 0.002865 0.000178 0.482448
0.018679 -0.261609 0.363230 -0.334103 -1.855384 -0.366549 1.906607 -0.150383 0.876003 0.002513 0.000058 0.482300
0.020377 -0.261073 0.360647 -0.334485 -1.854561 -0.366894 1.903880 -0.150709 0.876081 0.002175 -0.000065 0.482158
0.022075 -0.260538 0.358099 -0.334862 -1.853689 -0.367234 1.901109 -0.151097 0.876151 0.001861 -0.000179 0.482034
0.023774 -0.260002 0.355587 -0.335235 -1.852766 -0.367571 1.898295 -0.151542 0.876211 0.001569 -0.000281 0.481925
0.025472 -0.259466 0.353105 -0.335607 -1.851800 -0.367901 1.895447 -0.152027 0.876266 0.001293 -0.000378 0.481826
0.027170 -0.258932 0.350648 -0.335978 -1.850797 -0.368223 1.892576 -0.152541 0.876318 0.001027 -0.000472 0.481732
0.028868 -0.258396 0.348225 -0.336347 -1.849749 -0.368542 1.889668 -0.153097 0.876364 0.000777 -0.000556 0.481649
0.030566 -0.257858 0.345838 -0.336713 -1.848652 -0.368859 1.886720 -0.153696 0.876403 0.000546 -0.000629 0.481578
0.032264 -0.257319 0.343480 -0.337078 -1.847513 -0.369171 1.883742 -0.154327 0.876438 0.000328 -0.000696 0.481513
0.033962 -0.256781 0.341148 -0.337443 -1.846339 -0.369477 1.880742 -0.154981 0.876472 0.000117 -0.000760 0.481453
0.035660 -0.256242 0.338846 -0.337806 -1.845125 -0.369780 1.877714 -0.155664 0.876501 -0.000081 -0.000817 0.481399
0.037359 -0.255703 0.336578 -0.338167 -1.843865 -0.370079 1.874651 -0.156385 0.876525 -0.000264 -0.000865 0.481355
0.039057 -0.255164 0.334338 -0.338526 -1.842566 -0.370372 1.871562 -0.157131 0.876547 -0.000437 -0.000908 0.481315
0.040755 -0.254626 0.332121 -0.338884 -1.841233 -0.370660 1.868455 -0.157896 0.876567 -0.000603 -0.000949 0.481279
0.042453 -0.254089 0.329931 -0.339241 -1.839865 -0.370944 1.865327 -0.158684 0.876584 -0.000760 -0.000987 0.481246
0.044151 -0.253553 0.327772 -0.339595 -1.838455 -0.371223 1.862169 -0.159503 0.876598 -0.000905 -0.001018 0.481221
0.045849 -0.253018 0.325639 -0.339947 -1.837009 -0.371496 1.858989 -0.160343 0.876610 -0.001041 -0.001045 0.481199
0.047547 -0.252486 0.323529 -0.340297 -1.835532 -0.371764 1.855795 -0.161201 0.876621 -0.001172 -0.001071 0.481179
0.049245 -0.251955 0.321441 -0.340645 -1.834024 -0.372028 1.852585 -0.162074 0.876630 -0.001297 -0.001096 0.481162
0.050943 -0.251428 0.319381 -0.340990 -1.832476 -0.372286 1.849351 -0.162974 0.876637 -0.001411 -0.001116 0.481150
0.052642 -0.250903 0.317346 -0.341332 -1.830896 -0.372540 1.846100 -0.163892 0.876642 -0.001519 -0.001134 0.481140
0.054340 -0.250380 0.315332 -0.341673 -1.829287 -0.372788 1.842836 -0.164824 0.876646 -0.001622 -0.001151 0.481133
0.056038 -0.249860 0.313337 -0.342011 -1.827650 -0.373033 1.839563 -0.165768 0.876649 -0.001722 -0.001168 0.481127
0.057736 -0.249345 0.311369 -0.342344 -1.825978 -0.373272 1.836269 -0.166733 0.876650 -0.001813 -0.001183 0.481124
0.059434 -0.248833 0.309423 -0.342675 -1.824275 -0.373507 1.832962 -0.167712 0.876650 -0.001900 -0.001196 0.481123
0.061132 -0.248324 0.307496 -0.343003 -1.822546 -0.373738 1.829646 -0.168703 0.876650 -0.001983 -0.001210 0.481123
0.062830 -0.247818 0.305587 -0.343329 -1.820793 -0.373967 1.826323 -0.169703 0.876649 -0.002064 -0.001224 0.481125
0.064528 -0.247317 0.303702 -0.343650 -1.819008 -0.374190 1.822986 -0.170719 0.876647 -0.002140 -0.001236 0.481128
0.066226 -0.246820 0.301837 -0.343967 -1.817195 -0.374410 1.819638 -0.171745 0.876644 -0.002213 -0.001249 0.481133
0.067925 -0.246327 0.299989 -0.344281 -1.815358 -0.374628 1.816285 -0.172781 0.876641 -0.002283 -0.001262 0.481139
0.069623 -0.245837 0.298158 -0.344593 -1.813499 -0.374843 1.812928 -0.173823 0.876637 -0.002353 -0.001275 0.481146
0.071321 -0.245352 0.296347 -0.344899 -1.811614 -0.375056 1.809562 -0.174874 0.876632 -0.002420 -0.001289 0.481153
0.073019 -0.244872 0.294553 -0.345202 -1.809704 -0.375266 1.806191 -0.175933 0.876627 -0.002485 -0.001304 0.481162
0.074717 -0.244396 0.292776 -0.345501 -1.807774 -0.375475 1.802817 -0.176997 0.876622 -0.002550 -0.001319 0.481171
0.076415 -0.243923 0.291013 -0.345796 -1.805824 -0.375684 1.799442 -0.178066 0.876616 -0.002616 -0.001336 0.481181
0.078113 -0.243455 0.289266 -0.346087 -1.803853 -0.375892 1.796066 -0.179138 0.876611 -0.002682 -0.001355 0.481191
0.079811 -0.242992 0.287533 -0.346373 -1.801864 -0.376100 1.792690 -0.180211 0.876605 -0.002750 -0.001374 0.481201
0.081509 -0.242534 0.285813 -0.346654 -1.799858 -0.376308 1.789316 -0.181287 0.876599 -0.002819 -0.001396 0.481212
0.083208 -0.242078 0.284105 -0.346932 -1.797836 -0.376518 1.785944 -0.182365 0.876592 -0.002890 -0.001419 0.481224
0.084906 -0.241627 0.282407 -0.347205 -1.795802 -0.376730 1.782580 -0.183437 0.876586 -0.002966 -0.001445 0.481234
0.086604 -0.241182 0.280717 -0.347472 -1.793758 -0.376945 1.779225 -0.184505 0.876580 -0.003047 -0.001474 0.481245
0.088302 -0.240740 0.279036 -0.347734 -1.791703 -0.377164 1.775879 -0.185569 0.876573 -0.003133 -0.001505 0.481256
0.090000 -0.240302 0.277364 -0.347992 -1.789637 -0.377387 1.772540 -0.186631 0.876566 -0.003223 -0.001539 0.481268
0.091698 -0.239868 0.275693 -0.348243 -1.787570 -0.377616 1.769221 -0.187679 0.876560 -0.003322 -0.001578 0.481279
0.093396 -0.239440 0.274021 -0.348488 -1.785506 -0.377853 1.765924 -0.188711 0.876554 -0.003433 -0.001622 0.481288
0.095094 -0.239015 0.272350 -0.348726 -1.783442 -0.378098 1.762646 -0.189731 0.876549 -0.003553 -0.001670 0.481297
0.096793 -0.238593 0.270681 -0.348959 -1.781376 -0.378351 1.759385 -0.190743 0.876542 -0.003681 -0.001722 0.481308
0.098491 -0.238176 0.269004 -0.349184 -1.779323 -0.378616 1.756157 -0.191730 0.876536 -0.003825 -0.001780 0.481317
0.100189 -0.237764 0.267310 -0.349400 -1.777294 -0.378897 1.752973 -0.192683 0.876532 -0.003989 -0.001848 0.481324
0.101887 -0.237356 0.265605 -0.349608 -1.775281 -0.379194 1.749826 -0.193611 0.876527 -0.004170 -0.001922 0.481330
0.103585 -0.236950 0.263893 -0.349809 -1.773280 -0.379504 1.746707 -0.194522 0.876522 -0.004365 -0.002000 0.481338
0.105283 -0.236548 0.262159 -0.350000 -1.771311 -0.379833 1.743640 -0.195395 0.876517 -0.004583 -0.002089 0.481344
0.106981 -0.236152 0.260384 -0.350178 -1.769397 -0.380190 1.740649 -0.196206 0.876515 -0.004836 -0.002192 0.481346
0.108679 -0.235758 0.258579 -0.350344 -1.767526 -0.380573 1.737720 -0.196973 0.876512 -0.005117 -0.002305 0.481346
0.110377 -0.235367 0.256752 -0.350501 -1.765687 -0.380978 1.734839 -0.197709 0.876509 -0.005420 -0.002426 0.481349
0.112076 -0.234979 0.254887 -0.350645 -1.763901 -0.381413 1.732030 -0.198392 0.876506 -0.005754 -0.002558 0.481350
0.113774 -0.234596 0.252947 -0.350771 -1.762217 -0.381893 1.729345 -0.198971 0.876506 -0.006146 -0.002714 0.481343
0.115472 -0.234215 0.250949 -0.350880 -1.760615 -0.382414 1.726757 -0.199478 0.876507 -0.006582 -0.002884 0.481335
0.117170 -0.233835 0.248906 -0.350976 -1.759075 -0.382971 1.724248 -0.199931 0.876506 -0.007052 -0.003066 0.481329
0.118868 -0.233457 0.246809 -0.351056 -1.757612 -0.383570 1.721831 -0.200316 0.876505 -0.007563 -0.003261 0.481323
0.120566 -0.233083 0.244587 -0.351110 -1.756317 -0.384237 1.719605 -0.200540 0.876509 -0.008163 -0.003490 0.481303
0.122264 -0.232710 0.242268 -0.351140 -1.755157 -0.384969 1.717527 -0.200648 0.876514 -0.008828 -0.003741 0.481281
0.123962 -0.232338 0.239874 -0.351150 -1.754102 -0.385758 1.715567 -0.200673 0.876516 -0.009546 -0.004008 0.481261
0.125660 -0.231966 0.237407 -0.351138 -1.753149 -0.386601 1.713722 -0.200616 0.876516 -0.010314 -0.004289 0.481243
0.127359 -0.231599 0.234749 -0.351089 -1.752454 -0.387549 1.712154 -0.200317 0.876524 -0.011211 -0.004620 0.481205
0.129057 -0.231233 0.231943 -0.351005 -1.751963 -0.388592 1.710803 -0.199846 0.876532 -0.012206 -0.004981 0.481162
0.130755 -0.230868 0.229021 -0.350890 -1.751634 -0.389720 1.709623 -0.199249 0.876537 -0.013275 -0.005364 0.481122
0.132453 -0.230503 0.226009 -0.350748 -1.751432 -0.390919 1.708576 -0.198561 0.876535 -0.014403 -0.005761 0.481089
0.134151 -0.230144 0.222723 -0.350551 -1.751599 -0.392267 1.707918 -0.197527 0.876544 -0.015713 -0.006225 0.481025
0.135849 -0.229790 0.219225 -0.350303 -1.752058 -0.393752 1.707560 -0.196246 0.876553 -0.017159 -0.006733 0.480952
0.137547 -0.229438 0.215561 -0.350010 -1.752747 -0.395356 1.707437 -0.194785 0.876557 -0.018710 -0.007270 0.480880
0.139245 -0.229089 0.211770 -0.349676 -1.753614 -0.397062 1.707494 -0.193191 0.876551 -0.020341 -0.007826 0.480815
0.140943 -0.228755 0.207655 -0.349269 -1.754922 -0.398956 1.708009 -0.191173 0.876558 -0.022191 -0.008458 0.480710
0.142642 -0.228433 0.203260 -0.348789 -1.756615 -0.401034 1.708916 -0.188810 0.876565 -0.024225 -0.009147 0.480586
0.144340 -0.228121 0.198644 -0.348245 -1.758614 -0.403273 1.710131 -0.186199 0.876564 -0.026398 -0.009875 0.480459
0.146038 -0.227818 0.193854 -0.347646 -1.760856 -0.405649 1.711587 -0.183405 0.876550 -0.028680 -0.010631 0.480338
0.147736 -0.227543 0.188689 -0.346953 -1.763607 -0.408252 1.713571 -0.180111 0.876546 -0.031216 -0.011477 0.480168
0.149434 -0.227277 0.183166 -0.346183 -1.766851 -0.411087 1.716059 -0.176361 0.876543 -0.033990 -0.012403 0.479962
0.151132 -0.227018 0.177361 -0.345347 -1.770487 -0.414126 1.718941 -0.172282 0.876527 -0.036946 -0.013384 0.479746
0.152830 -0.226773 0.171334 -0.344447 -1.774436 -0.417342 1.722135 -0.167963 0.876492 -0.040041 -0.014406 0.479532
0.154528 -0.226536 0.164891 -0.343480 -1.778949 -0.420807 1.725920 -0.163084 0.876463 -0.043421 -0.015538 0.479256
0.156226 -0.226311 0.158010 -0.342439 -1.784061 -0.424547 1.730329 -0.157626 0.876433 -0.047099 -0.016784 0.478921
0.157925 -0.226109 0.150786 -0.341317 -1.789650 -0.428540 1.735226 -0.151751 0.876384 -0.051000 -0.018109 0.478563
0.159623 -0.225941 0.143291 -0.340112 -1.795620 -0.432762 1.740506 -0.145572 0.876304 -0.055074 -0.019491 0.478202
0.161321 -0.225802 0.135350 -0.338839 -1.802191 -0.437251 1.746431 -0.138788 0.876221 -0.059453 -0.021010 0.477766
0.163019 -0.225693 0.126886 -0.337497 -1.809468 -0.442047 1.753117 -0.131298 0.876133 -0.064190 -0.022699 0.477237
0.164717 -0.226111 0.117512 -0.335454 -1.817975 -0.447582 1.760951 -0.123238 0.875895 -0.069344 -0.024548 0.476861
0.166415 -0.226554 0.107901 -0.333367 -1.826837 -0.453362 1.769172 -0.114774 0.875630 -0.074695 -0.026463 0.476437
0.168113 -0.227068 0.097891 -0.331208 -1.836253 -0.459423 1.778023 -0.105651 0.875353 -0.080358 -0.028528 0.475904
0.169811 -0.227695 0.087333 -0.328942 -1.846417 -0.465833 1.787726 -0.095651 0.875070 -0.086436 -0.030807 0.475218
0.171510 -0.228415 0.076365 -0.326584 -1.857165 -0.472593 1.798083 -0.085023 0.874744 -0.092822 -0.033232 0.474450
0.173208 -0.229218 0.065095 -0.324151 -1.868366 -0.479682 1.808947 -0.073939 0.874356 -0.099437 -0.035759 0.473641
0.174906 -0.230154 0.053413 -0.321642 -1.880135 -0.487064 1.820501 -0.062176 0.873932 -0.106371 -0.038488 0.472701
0.176604 -0.231306 0.041109 -0.319034 -1.892718 -0.494742 1.833093 -0.049333 0.873507 -0.113787 -0.041568 0.471497
0.178302 -0.232635 0.028353 -0.316333 -1.905936 -0.502777 1.846482 -0.035730 0.873025 -0.121554 -0.044884 0.470146
0.180000 -0.234122 0.015237 -0.313547 -1.919678 -0.511177 1.860443 -0.021573 0.872463 -0.129563 -0.048361 0.468704
0.181698 -0.235792 0.001732 -0.310696 -1.933960 -0.519894 1.875059 -0.006745 0.871836 -0.137851 -0.052062 0.467107
0.183396 -0.237628 -0.012494 -0.307966 -1.949035 -0.528578 1.890468 0.009282 0.871289 -0.146496 -0.056251 0.465006
0.185094 -0.239550 -0.027133 -0.305399 -1.964589 -0.537322 1.906513 0.026112 0.870738 -0.155394 -0.060802 0.462570
0.186793 -0.241674 -0.042237 -0.302726 -1.980790 -0.546493 1.922976 0.043566 0.870100 -0.164452 -0.065497 0.459990
0.188491 -0.244275 -0.057873 -0.299569 -1.997883 -0.556562 1.940084 0.061682 0.869260 -0.173765 -0.070222 0.457451
0.190189 -0.247224 -0.074082 -0.296328 -2.015749 -0.567008 1.958118 0.080869 0.868347 -0.183440 -0.075330 0.454586
0.191887 -0.250554 -0.090871 -0.292883 -2.034490 -0.578035 1.976820 0.100881 0.867306 -0.193337 -0.080644 0.451551
0.193585 -0.254109 -0.107898 -0.289464 -2.053609 -0.589412 1.996020 0.121445 0.866139 -0.203370 -0.086180 0.448349
0.195283 -0.257881 -0.125152 -0.286064 -2.073116 -0.601142 2.015530 0.142455 0.864852 -0.213445 -0.091868 0.445008
0.196981 -0.261987 -0.142708 -0.282639 -2.093115 -0.613235 2.035611 0.164218 0.863457 -0.223668 -0.097822 0.441413
0.198679 -0.266383 -0.160435 -0.279221 -2.113434 -0.625751 2.056169 0.186524 0.861909 -0.233992 -0.103984 0.437662
0.200377 -0.270454 -0.177771 -0.276352 -2.133284 -0.638105 2.076092 0.209187 0.860431 -0.244053 -0.110166 0.433543
0.202076 -0.275503 -0.195830 -0.272829 -2.154387 -0.651692 2.097418 0.232268 0.858517 -0.254412 -0.116556 0.429695
0.203774 -0.280320 -0.213372 -0.269794 -2.174831 -0.665077 2.118104 0.255737 0.856678 -0.264522 -0.122987 0.425447
0.205472 -0.285555 -0.231063 -0.266705 -2.195654 -0.678932 2.139275 0.279574 0.854655 -0.274624 -0.129591 0.421133
0.207170 -0.291094 -0.248718 -0.263645 -2.216552 -0.693224 2.160708 0.303704 0.852461 -0.284683 -0.136313 0.416755
0.208868 -0.297550 -0.266803 -0.260172 -2.238384 -0.708389 2.183245 0.328242 0.849946 -0.294836 -0.143253 0.412483
0.210566 -0.304217 -0.284564 -0.256844 -2.259899 -0.723717 2.205691 0.352963 0.847344 -0.304808 -0.150262 0.408071
0.212264 -0.309803 -0.301828 -0.255056 -2.280383 -0.738010 2.227407 0.377525 0.844937 -0.314245 -0.157630 0.403094
0.213962 -0.317226 -0.319017 -0.251615 -2.301656 -0.754156 2.249814 0.402536 0.842074 -0.323854 -0.164572 0.398681
0.215660 -0.324892 -0.335907 -0.248338 -2.322618 -0.770442 2.272230 0.427719 0.839127 -0.333275 -0.171622 0.394132
0.217359 -0.332755 -0.352283 -0.245191 -2.343143 -0.786738 2.294319 0.452867 0.836165 -0.342358 -0.178619 0.389505
0.219057 -0.340297 -0.368105 -0.242705 -2.362825 -0.802446 2.315822 0.477769 0.833302 -0.350993 -0.185728 0.384601
0.220755 -0.348239 -0.383553 -0.240052 -2.382343 -0.818869 2.337232 0.502750 0.830278 -0.359456 -0.192648 0.379890
0.222453 -0.356349 -0.398535 -0.237580 -2.401483 -0.835365 2.358495 0.527751 0.827237 -0.367619 -0.199562 0.375115
0.224151 -0.364602 -0.412925 -0.235119 -2.419963 -0.851884 2.379157 0.552422 0.824187 -0.375432 -0.206278 0.370427
0.225849 -0.373057 -0.426588 -0.232578 -2.437808 -0.868384 2.399179 0.576704 0.821170 -0.382846 -0.212712 0.365873
0.227547 -0.382120 -0.439709 -0.229622 -2.455167 -0.884958 2.418894 0.600766 0.818120 -0.390011 -0.218950 0.361430
0.229245 -0.391252 -0.452372 -0.226799 -2.471965 -0.901452 2.438231 0.624668 0.815093 -0.396887 -0.225124 0.356965
0.230944 -0.400392 -0.464503 -0.223981 -2.488013 -0.917759 2.456787 0.648145 0.812118 -0.403436 -0.231074 0.352574
0.232642 -0.409483 -0.476041 -0.221092 -2.503217 -0.933765 2.474322 0.671047 0.809232 -0.409634 -0.236703 0.348303
0.234340 -0.418401 -0.487119 -0.218321 -2.517692 -0.949475 2.491025 0.693541 0.806432 -0.415524 -0.242135 0.344060
0.236038 -0.427407 -0.497822 -0.215483 -2.531609 -0.964990 2.507185 0.715756 0.803678 -0.421179 -0.247418 0.339844
0.237736 -0.436435 -0.508084 -0.212528 -2.544871 -0.980145 2.522580 0.737595 0.801015 -0.426572 -0.252484 0.335652
0.239434 -0.445368 -0.517821 -0.209408 -2.557340 -0.994718 2.536892 0.758912 0.798505 -0.431669 -0.257239 0.331483
0.241132 -0.454206 -0.527158 -0.206205 -2.569172 -1.008803 2.550370 0.779845 0.796114 -0.436521 -0.261778 0.327299
0.242830 -0.462972 -0.536187 -0.202960 -2.580486 -1.022494 2.563205 0.800491 0.793814 -0.441167 -0.266164 0.323090
0.244528 -0.471623 -0.544886 -0.199641 -2.591246 -1.035685 2.575285 0.820815 0.791631 -0.445605 -0.270368 0.318838
0.246227 -0.479774 -0.553151 -0.196381 -2.601220 -1.047993 2.586069 0.840646 0.789671 -0.449766 -0.274297 0.314471
0.247925 -0.487913 -0.561088 -0.192854 -2.610683 -1.059713 2.596057 0.860111 0.787833 -0.453753 -0.277990 0.310080
0.249623 -0.495992 -0.568783 -0.189175 -2.619729 -1.070930 2.605409 0.879293 0.786092 -0.457589 -0.281518 0.305646
0.251321 -0.503954 -0.576246 -0.185376 -2.628357 -1.081591 2.614097 0.898205 0.784460 -0.461278 -0.284890 0.301137
0.253019 -0.511630 -0.583353 -0.181388 -2.636363 -1.091251 2.621659 0.916719 0.783036 -0.464778 -0.288011 0.296457
0.254717 -0.519045 -0.590201 -0.177275 -2.643887 -1.100124 2.628327 0.934900 0.781765 -0.468125 -0.290933 0.291650
0.256415 -0.525851 -0.596872 -0.173437 -2.650850 -1.107002 2.633997 0.951051 0.780750 -0.471027 -0.293670 0.286915
0.258113 -0.532559 -0.603409 -0.169473 -2.657566 -1.113602 2.639190 0.967341 0.779794 -0.473898 -0.296307 0.282037
0.259811 -0.538985 -0.609682 -0.165331 -2.663814 -1.119419 2.643444 0.983713 0.779004 -0.476693 -0.298778 0.276855
0.261510 -0.545175 -0.615748 -0.161033 -2.669689 -1.124606 2.646912 1.000105 0.778336 -0.479426 -0.301096 0.271451
0.263208 -0.551160 -0.621655 -0.156599 -2.675264 -1.129281 2.649714 1.016480 0.777755 -0.482108 -0.303270 0.265887
0.264906 -0.555861 -0.627299 -0.152766 -2.680146 -1.132965 2.650967 1.033360 0.777440 -0.484675 -0.305391 0.259639
0.266604 -0.558572 -0.632567 -0.151732 -2.682548 -1.124209 2.651682 1.052542 0.778834 -0.486030 -0.310738 0.246241
0.268302 -0.559513 -0.638052 -0.151752 -2.685157 -1.116752 2.650839 1.066121 0.779954 -0.486844 -0.314621 0.235942
0.270000 -0.561692 -0.643244 -0.150071 -2.687907 -1.111003 2.649725 1.080534 0.780791 -0.488025 -0.317792 0.226283
0.271698 -0.564887 -0.648186 -0.146952 -2.690761 -1.106562 2.648344 1.095465 0.781402 -0.489501 -0.320347 0.217204
0.273396 -0.568625 -0.652821 -0.142652 -2.693545 -1.103099 2.646218 1.110390 0.781876 -0.491191 -0.322185 0.208803
0.275094 -0.571614 -0.657899 -0.139367 -2.696836 -1.101659 2.644496 1.125159 0.782025 -0.492939 -0.323987 0.201199
0.276793 -0.575362 -0.662185 -0.133965 -2.699567 -1.100629 2.640968 1.140406 0.782215 -0.495023 -0.324723 0.194028
0.278491 -0.579804 -0.666169 -0.127321 -2.702230 -1.100134 2.636915 1.155559 0.782310 -0.497318 -0.324880 0.187400
0.280189 -0.583939 -0.670046 -0.120476 -2.704865 -1.100114 2.632133 1.169146 0.782359 -0.499596 -0.324429 0.181835
0.281887 -0.587828 -0.673828 -0.113410 -2.707507 -1.100624 2.626733 1.181293 0.782358 -0.501879 -0.323415 0.177302
0.283585 -0.590074 -0.678833 -0.109125 -2.711359 -1.102762 2.622946 1.189020 0.782050 -0.503669 -0.322585 0.175083
0.285283 -0.592040 -0.683784 -0.104469 -2.715417 -1.106079 2.618416 1.193953 0.781672 -0.505458 -0.320800 0.174895
0.286981 -0.596165 -0.687442 -0.095988 -2.718707 -1.110659 2.612201 1.204781 0.781183 -0.508344 -0.318307 0.173265
0.288679 -0.599793 -0.691033 -0.087174 -2.722312 -1.117152 2.605086 1.212969 0.780535 -0.511328 -0.314721 0.173954
0.290378 -0.604000 -0.693512 -0.075976 -2.725218 -1.124833 2.595722 1.224140 0.779832 -0.515034 -0.310158 0.174367
0.292076 -0.608547 -0.695983 -0.064914 -2.727877 -1.129969 2.586947 1.235125 0.779290 -0.518463 -0.306193 0.173633
0.293774 -0.611481 -0.699436 -0.057704 -2.730317 -1.129633 2.580247 1.243448 0.779260 -0.520594 -0.304254 0.170779
0.295472 -0.615161 -0.700729 -0.047441 -2.730462 -1.127035 2.569807 1.258466 0.779608 -0.523483 -0.301896 0.164424
0.297170 -0.618554 -0.700473 -0.035566 -2.729117 -1.123610 2.556200 1.275420 0.780170 -0.526731 -0.298611 0.157229
0.298868 -0.621037 -0.701762 -0.027157 -2.728718 -1.118711 2.545868 1.289472 0.780671 -0.529091 -0.296903 0.149882
0.300566 -0.623738 -0.700648 -0.015190 -2.726619 -1.114733 2.530667 1.304809 0.781284 -0.532247 -0.292872 0.143298
0.302264 -0.626148 -0.699153 -0.003298 -2.724244 -1.110709 2.514944 1.319370 0.781879 -0.535367 -0.288546 0.137071
0.303962 -0.628369 -0.697437 0.008347 -2.721711 -1.106576 2.499112 1.333387 0.782431 -0.538427 -0.284143 0.131002
0.305661 -0.630379 -0.695282 0.019990 -2.718858 -1.102379 2.482748 1.346938 0.782967 -0.541476 -0.279474 0.125143
0.307359 -0.632263 -0.692670 0.031708 -2.715697 -1.098207 2.465883 1.360191 0.783468 -0.544546 -0.274545 0.119468
0.309057 -0.633985 -0.689376 0.043916 -2.712105 -1.094187 2.448033 1.373303 0.783925 -0.547722 -0.269148 0.114111
0.310755 -0.635615 -0.685493 0.056406 -2.708165 -1.090332 2.429506 1.386272 0.784322 -0.550977 -0.263407 0.108998
0.312453 -0.637070 -0.681156 0.069125 -2.703964 -1.086517 2.410500 1.399145 0.784640 -0.554268 -0.257475 0.104088
0.314151 -0.638384 -0.676460 0.081718 -2.699513 -1.082589 2.391314 1.411890 0.784901 -0.557528 -0.251505 0.099187
0.315849 -0.639366 -0.671706 0.093698 -2.694972 -1.078372 2.372400 1.424208 0.785132 -0.560620 -0.245742 0.094257
0.317547 -0.640060 -0.666860 0.105226 -2.690345 -1.073976 2.353719 1.436167 0.785318 -0.563578 -0.240143 0.089373
0.319245 -0.640227 -0.665347 0.112802 -2.687920 -1.069018 2.340679 1.447346 0.785294 -0.565713 -0.237249 0.083639
0.320944 -0.640639 -0.659092 0.124799 -2.682252 -1.064406 2.320508 1.459114 0.785464 -0.568702 -0.231061 0.078963
0.322642 -0.641075 -0.651643 0.137561 -2.675918 -1.060362 2.298993 1.471196 0.785519 -0.571937 -0.224226 0.074631
0.324340 -0.641539 -0.643269 0.150735 -2.669051 -1.056659 2.276618 1.483618 0.785454 -0.575330 -0.217021 0.070426
0.326038 -0.642013 -0.633913 0.164361 -2.661650 -1.053350 2.253394 1.496238 0.785257 -0.578869 -0.209434 0.066476
0.327736 -0.642558 -0.623823 0.178103 -2.653829 -1.050262 2.229680 1.509072 0.784936 -0.582493 -0.201653 0.062558
0.329434 -0.642869 -0.613327 0.191479 -2.645800 -1.047361 2.205966 1.521756 0.784517 -0.586065 -0.193924 0.058775
0.331132 -0.642784 -0.604613 0.202780 -2.638929 -1.044250 2.185242 1.534182 0.783972 -0.589229 -0.187664 0.054572
0.332830 -0.642385 -0.598311 0.212056 -2.633832 -1.041293 2.168194 1.545912 0.783276 -0.591993 -0.182989 0.050368
0.334528 -0.642747 -0.585292 0.226171 -2.624565 -1.039541 2.142618 1.558021 0.782550 -0.595794 -0.174273 0.047688
0.336227 -0.643087 -0.572683 0.239151 -2.615263 -1.037117 2.118200 1.570727 0.781749 -0.599371 -0.166371 0.044097
0.337925 -0.643354 -0.557434 0.252738 -2.603940 -1.034547 2.090937 1.584268 0.780906 -0.603131 -0.157498 0.040162
0.339623 -0.643616 -0.541645 0.265841 -2.592102 -1.031855 2.063618 1.598123 0.779964 -0.606824 -0.148769 0.035884
0.341321 -0.643922 -0.525214 0.278615 -2.579744 -1.029184 2.036026 1.612167 0.778913 -0.610491 -0.140028 0.031414
0.343019 -0.644125 -0.508197 0.290453 -2.566362 -1.025594 2.008460 1.626649 0.777907 -0.613885 -0.131636 0.026022
0.344717 -0.644276 -0.490795 0.301403 -2.552202 -1.021317 1.980953 1.641346 0.776927 -0.617040 -0.123486 0.019914
0.346415 -0.644406 -0.473017 0.311674 -2.537416 -1.016719 1.953583 1.656077 0.775930 -0.620008 -0.115513 0.013429
0.348113 -0.644565 -0.454932 0.321386 -2.522143 -1.011997 1.926396 1.670749 0.774888 -0.622825 -0.107670 0.006735
0.349811 -0.644683 -0.436611 0.330396 -2.506342 -1.006997 1.899350 1.685387 0.773832 -0.625455 -0.099954 -0.000296
0.351510 -0.644727 -0.417803 0.338790 -2.489831 -1.001856 1.872343 1.699990 0.772755 -0.627909 -0.092319 -0.007559
0.353208 -0.644714 -0.398506 0.346654 -2.472690 -0.996666 1.845128 1.714531 0.771633 -0.630237 -0.084606 -0.014990
0.354906 -0.644679 -0.378784 0.354053 -2.454990 -0.991523 1.817868 1.728998 0.770449 -0.632451 -0.076867 -0.022512
0.356604 -0.644578 -0.358965 0.360863 -2.436953 -0.986416 1.790961 1.743351 0.769207 -0.634520 -0.069265 -0.030123
0.358302 -0.644309 -0.338978 0.367075 -2.418575 -0.981387 1.764159 1.757601 0.767897 -0.636476 -0.061681 -0.037794
0.360000 -0.643753 -0.319023 0.372689 -2.400174 -0.976807 1.737858 1.771786 0.766455 -0.638394 -0.054285 -0.045300
0.361698 -0.643372 -0.296924 0.378033 -2.379409 -0.971591 1.709469 1.785977 0.765071 -0.640078 -0.045997 -0.053389
0.363396 -0.642840 -0.274903 0.382886 -2.358602 -0.966719 1.681514 1.800024 0.763558 -0.641707 -0.037815 -0.061333
0.365095 -0.642141 -0.252739 0.387208 -2.337483 -0.962068 1.653806 1.813890 0.761953 -0.643241 -0.029663 -0.069204
0.366793 -0.641222 -0.230867 0.391103 -2.316628 -0.957889 1.626645 1.827651 0.760179 -0.644792 -0.021661 -0.076823
0.368491 -0.640309 -0.208646 0.394569 -2.295116 -0.953690 1.599538 1.841285 0.758344 -0.646205 -0.013612 -0.084548
0.370189 -0.639026 -0.187878 0.397707 -2.275236 -0.950484 1.574202 1.854724 0.756260 -0.647803 -0.006223 -0.091564
0.371887 -0.637585 -0.166479 0.400445 -2.254604 -0.947304 1.548375 1.867912 0.754120 -0.649298 0.001474 -0.098558
0.373585 -0.635951 -0.144994 0.402818 -2.233804 -0.944278 1.522535 1.880932 0.751869 -0.650762 0.009271 -0.105436
0.375283 -0.634172 -0.123466 0.404861 -2.212849 -0.941368 1.496727 1.893836 0.749499 -0.652198 0.017145 -0.112232
0.376981 -0.632215 -0.101954 0.406563 -2.191814 -0.938600 1.471009 1.906610 0.747006 -0.653616 0.025076 -0.118912
0.378679 -0.629964 -0.080543 0.407868 -2.170850 -0.936060 1.445471 1.919197 0.744386 -0.655040 0.033031 -0.125383
0.380378 -0.627489 -0.059234 0.408811 -2.149899 -0.933667 1.420116 1.931655 0.741639 -0.656462 0.041003 -0.131714
0.382076 -0.624849 -0.038024 0.409428 -2.128926 -0.931367 1.394942 1.944014 0.738764 -0.657874 0.048990 -0.137948
0.383774 -0.622041 -0.016939 0.409715 -2.107945 -0.929145 1.369977 1.956294 0.735757 -0.659281 0.056978 -0.144095
0.385472 -0.618931 0.003924 0.409570 -2.087079 -0.927042 1.345319 1.968514 0.732607 -0.660708 0.064918 -0.150125
0.387170 -0.615589 0.024595 0.409043 -2.066273 -0.925010 1.320937 1.980677 0.729318 -0.662144 0.072824 -0.156064
0.388868 -0.612071 0.045096 0.408178 -2.045488 -0.923016 1.296810 1.992784 0.725893 -0.663584 0.080710 -0.161929
0.390566 -0.608400 0.065427 0.406993 -2.024712 -0.921038 1.272934 2.004845 0.722329 -0.665027 0.088576 -0.167733
0.392264 -0.604414 0.085459 0.405339 -2.004080 -0.919100 1.249442 2.016963 0.718599 -0.666510 0.096342 -0.173489
0.393962 -0.600183 0.105241 0.403279 -1.983538 -0.917174 1.226284 2.029094 0.714712 -0.668021 0.104039 -0.179193
0.395661 -0.595768 0.124811 0.400865 -1.963041 -0.915238 1.203420 2.041208 0.710677 -0.669549 0.111693 -0.184845
0.397359 -0.591221 0.144196 0.398141 -1.942554 -0.913273 1.180820 2.053283 0.706499 -0.671084 0.119319 -0.190445
0.399057 -0.586343 0.163247 0.394906 -1.922212 -0.911281 1.158632 2.065557 0.702115 -0.672690 0.126809 -0.196069
0.400755 -0.580542 0.182175 0.390310 -1.901511 -0.908858 1.136689 2.077892 0.697573 -0.674224 0.134338 -0.201911
0.402453 -0.574555 0.200770 0.385426 -1.881091 -0.906533 1.115162 2.090253 0.692838 -0.675856 0.141745 -0.207611
0.404151 -0.568454 0.219087 0.380286 -1.860848 -0.904232 1.093995 2.102601 0.687931 -0.677551 0.149062 -0.213204
0.405849 -0.561995 0.236999 0.374614 -1.840865 -0.901920 1.073311 2.115272 0.682760 -0.679383 0.156181 -0.218825
0.407547 -0.555240 0.254569 0.368454 -1.821070 -0.899560 1.053052 2.128157 0.677353 -0.681320 0.163146 -0.224453
0.409245 -0.548279 0.271860 0.361880 -1.801393 -0.897123 1.033156 2.141143 0.671741 -0.683325 0.170004 -0.230065
0.410944 -0.541183 0.288919 0.354953 -1.781782 -0.894589 1.013577 2.154154 0.665949 -0.685369 0.176786 -0.235644
0.412642 -0.533699 0.305678 0.347389 -1.762285 -0.891953 0.994369 2.167649 0.659819 -0.687574 0.183392 -0.241346
0.414340 -0.525847 0.322169 0.339195 -1.742874 -0.889199 0.975503 2.181550 0.653365 -0.689922 0.189846 -0.247146
0.416038 -0.517732 0.338445 0.330469 -1.723504 -0.886309 0.956939 2.195667 0.646641 -0.692360 0.196197 -0.252981
0.417736 -0.510093 0.354398 0.322125 -1.704388 -0.883445 0.938728 2.209913 0.639751 -0.694851 0.202358 -0.258750
0.419434 -0.501510 0.370257 0.312404 -1.685128 -0.880333 0.920717 2.224842 0.632349 -0.697569 0.208427 -0.264747
0.421132 -0.492368 0.386078 0.301738 -1.665835 -0.877008 0.902956 2.240514 0.624454 -0.700501 0.214385 -0.270915
0.422830 -0.482857 0.401882 0.290321 -1.646473 -0.873468 0.885399 2.256620 0.616154 -0.703571 0.220279 -0.277161
0.424529 -0.473268 0.417748 0.278451 -1.627179 -0.869673 0.868185 2.273032 0.607563 -0.706702 0.226136 -0.283376
0.426227 -0.463262 0.433626 0.265741 -1.607937 -0.865668 0.851259 2.290008 0.598501 -0.710021 0.231892 -0.289641
0.427925 -0.452762 0.449512 0.252091 -1.588766 -0.861450 0.834631 2.307609 0.588916 -0.713561 0.237519 -0.295960
0.429623 -0.441972 0.465516 0.237625 -1.569666 -0.856935 0.818353 2.325593 0.578912 -0.717222 0.243100 -0.302252
0.431321 -0.431018 0.481505 0.222525 -1.550588 -0.852130 0.802370 2.343754 0.568558 -0.720949 0.248596 -0.308505
0.433019 -0.419835 0.497461 0.206684 -1.531759 -0.847037 0.786882 2.362199 0.557830 -0.724781 0.253950 -0.314687
0.434717 -0.408289 0.513264 0.189988 -1.513278 -0.841687 0.771950 2.380980 0.546688 -0.728766 0.259070 -0.320805
0.436415 -0.396539 0.528925 0.172610 -1.495063 -0.836033 0.757516 2.399911 0.535219 -0.732821 0.263984 -0.326843
0.438113 -0.384763 0.544608 0.154595 -1.477093 -0.830021 0.743593 2.418897 0.523460 -0.736890 0.268793 -0.332765
0.439812 -0.372826 0.560100 0.135952 -1.459446 -0.823697 0.730204 2.437960 0.511415 -0.741005 0.273355 -0.338591
0.441510 -0.360582 0.575390 0.116468 -1.442343 -0.817081 0.717527 2.457224 0.499025 -0.745228 0.277607 -0.344302
0.443208 -0.348167 0.590552 0.096251 -1.425637 -0.810122 0.705449 2.476538 0.486346 -0.749487 0.281616 -0.349899
0.444906 -0.335664 0.605598 0.075445 -1.409227 -0.802799 0.693872 2.495803 0.473435 -0.753732 0.285396 -0.355382
0.446604 -0.323145 0.620601 0.053969 -1.393255 -0.795130 0.682918 2.515071 0.460255 -0.757981 0.288968 -0.360732
0.448302 -0.310224 0.635313 0.031672 -1.377940 -0.787203 0.672693 2.534516 0.446757 -0.762341 0.292095 -0.365958
0.450000 -0.297141 0.649880 0.008673 -1.363167 -0.778952 0.663136 2.553997 0.432999 -0.766724 0.294895 -0.371057
0.451698 -0.284034 0.664368 -0.014923 -1.348833 -0.770347 0.654163 2.573418 0.419024 -0.771073 0.297429 -0.376033
0.453396 -0.270835 0.678758 -0.039066 -1.334914 -0.761399 0.645714 2.592800 0.404844 -0.775394 0.299652 -0.380885
0.455095 -0.257272 0.692958 -0.064112 -1.321871 -0.752281 0.638111 2.612499 0.390260 -0.779862 0.301371 -0.385600
0.456793 -0.243421 0.707003 -0.089855 -1.309452 -0.742878 0.631165 2.632307 0.375410 -0.784364 0.302641 -0.390191
0.458491 -0.229485 0.720998 -0.116187 -1.297553 -0.733147 0.624810 2.652104 0.360344 -0.788825 0.303565 -0.394659
0.460189 -0.215564 0.735002 -0.143046 -1.286138 -0.723120 0.618992 2.671848 0.345062 -0.793227 0.304179 -0.398996
0.461887 -0.200838 0.749146 -0.170833 -1.275726 -0.713471 0.613727 2.692171 0.329088 -0.798057 0.304050 -0.402940
0.463585 -0.188684 0.759648 -0.195025 -1.267549 -0.702326 0.611430 2.711164 0.315895 -0.801257 0.303349 -0.407647
0.465283 -0.192964 0.798175 -0.217161 -1.226890 -0.690872 0.579326 2.718708 0.295936 -0.802503 0.318898 -0.408307
0.466981 -0.189995 0.807168 -0.233923 -1.211312 -0.676075 0.568368 2.793605 0.260865 -0.810434 0.309603 -0.423429
0.468679 -0.145016 0.817584 -0.308868 -1.208733 -0.645321 0.576752 2.868602 0.216779 -0.821091 0.291856 -0.440042
0.470378 -0.100235 0.831510 -0.383764 -1.208528 -0.615640 0.589117 2.897299 0.191227 -0.825787 0.282522 -0.449098
0.472076 -0.051271 0.848375 -0.458762 -1.215605 -0.591437 0.607306 2.897300 0.177222 -0.829841 0.275367 -0.451806
0.473774 -0.010373 0.861024 -0.521822 -1.223780 -0.567041 0.625921 2.897300 0.167310 -0.831635 0.269045 -0.456076
0.475472 0.036065 0.882013 -0.596822 -1.229897 -0.537881 0.644355 2.897300 0.153302 -0.833994 0.262062 -0.460734
0.477170 0.084493 0.906987 -0.671822 -1.239415 -0.511402 0.664248 2.897300 0.138191 -0.837867 0.252735 -0.463688
0.478868 0.131493 0.935492 -0.746797 -1.248912 -0.482893 0.684020 2.897300 0.122426 -0.841267 0.243176 -0.467062
0.480566 0.176017 0.969352 -0.821748 -1.256952 -0.452415 0.702235 2.897300 0.105137 -0.844401 0.233613 -0.470486
0.482264 0.190445 0.982505 -0.846409 -1.260269 -0.439462 0.709861 2.897300 0.100163 -0.845119 0.230595 -0.471771
0.483963 0.194542 0.987036 -0.852974 -1.262108 -0.433260 0.713944 2.897300 0.099930 -0.845017 0.230007 -0.472289
0.485661 0.200128 0.992869 -0.862134 -1.264195 -0.426034 0.718568 2.897300 0.099008 -0.845023 0.229025 -0.472950
0.487359 0.204241 0.997591 -0.868766 -1.265997 -0.419788 0.722613 2.897300 0.098693 -0.844937 0.228394 -0.473473
0.489057 0.240268 1.052353 -0.943423 -1.264013 -0.390720 0.729336 2.897300 0.072593 -0.850653 0.218729 -0.472522
0.490755 0.239570 1.051492 -0.941951 -1.264649 -0.386335 0.731855 2.897300 0.075133 -0.849571 0.219560 -0.473685
0.492453 0.238692 1.050309 -0.940512 -1.265814 -0.381137 0.734712 2.897300 0.077931 -0.848239 0.220777 -0.475053
0.494151 0.239905 1.049404 -0.939082 -1.269414 -0.378356 0.739152 2.897300 0.080557 -0.847857 0.220721 -0.475322
0.495849 0.238669 1.047561 -0.935835 -1.270868 -0.375020 0.741971 2.897300 0.083626 -0.846848 0.221683 -0.476143
0.497547 0.236429 1.044323 -0.929468 -1.273056 -0.373883 0.744804 2.897300 0.087432 -0.846116 0.222718 -0.476277
0.499246 0.226783 1.034938 -0.910188 -1.273151 -0.378596 0.744344 2.897300 0.094334 -0.845073 0.225643 -0.475435
0.500944 0.216022 1.025138 -0.889118 -1.273246 -0.384159 0.743609 2.897300 0.101560 -0.844032 0.228737 -0.474316
0.502642 0.212941 1.023400 -0.882490 -1.273936 -0.383737 0.745156 2.897300 0.104632 -0.843577 0.229740 -0.473973
0.504340 0.215408 1.027039 -0.886204 -1.275253 -0.378782 0.748478 2.897300 0.104897 -0.843447 0.229397 -0.474312
0.506038 0.217869 1.030609 -0.890010 -1.276551 -0.373615 0.751856 2.897300 0.105202 -0.843240 0.229080 -0.474765
0.507736 0.220265 1.034175 -0.893534 -1.277887 -0.368782 0.755165 2.897300 0.105495 -0.843117 0.228723 -0.475090
0.509434 0.222688 1.037770 -0.897133 -1.279233 -0.363833 0.758487 2.897300 0.105782 -0.842971 0.228379 -0.475451
0.511132 0.228908 1.070130 -0.921586 -1.267024 -0.354957 0.750277 2.897300 0.091512 -0.847351 0.226661 -0.471430
0.512830 0.229103 1.069650 -0.921548 -1.268572 -0.349532 0.753773 2.897300 0.093904 -0.846111 0.227391 -0.472834
0.514529 0.231046 1.068745 -0.920436 -1.273302 -0.347109 0.759209 2.897242 0.096525 -0.845862 0.227005 -0.472936
0.516227 0.231437 1.067731 -0.918944 -1.275715 -0.343946 0.763133 2.897294 0.099055 -0.845138 0.227165 -0.473630
0.517925 0.231436 1.066209 -0.916966 -1.278562 -0.340338 0.767249 2.897264 0.101955 -0.844187 0.227738 -0.474435
0.519623 0.231265 1.064710 -0.914779 -1.280741 -0.337177 0.770962 2.897267 0.104750 -0.843288 0.228145 -0.475230
0.521321 0.231114 1.067230 -0.913907 -1.281021 -0.334789 0.772836 2.897274 0.105691 -0.843370 0.228279 -0.474811
0.523019 0.233114 1.095971 -0.931115 -1.269026 -0.328024 0.763394 2.897265 0.093538 -0.847406 0.228025 -0.470275
0.524717 0.234450 1.096124 -0.931450 -1.271194 -0.323980 0.767529 2.897242 0.095567 -0.846737 0.227863 -0.471150
0.526415 0.235575 1.095340 -0.930392 -1.274447 -0.320965 0.772117 2.897207 0.098042 -0.846182 0.227775 -0.471680
0.528113 0.235783 1.094613 -0.928980 -1.275977 -0.317743 0.775485 2.897144 0.100446 -0.845415 0.227956 -0.472462
0.529812 0.235525 1.093361 -0.927098 -1.278029 -0.314094 0.779116 2.897139 0.103138 -0.844421 0.228555 -0.473370
0.531510 0.235449 1.093877 -0.925831 -1.279045 -0.310987 0.781961 2.897035 0.105064 -0.843899 0.228827 -0.473746
0.533208 0.244432 1.132411 -0.958846 -1.267383 -0.295594 0.775611 2.879993 0.095692 -0.847219 0.230353 -0.469042
0.534906 0.246352 1.132944 -0.959029 -1.269600 -0.292675 0.779674 2.880697 0.097173 -0.847005 0.229471 -0.469556
0.536604 0.249934 1.137218 -0.968993 -1.270264 -0.280378 0.781888 2.895080 0.090460 -0.845940 0.226847 -0.474070
0.538302 0.252865 1.137292 -0.968552 -1.274778 -0.278248 0.789670 2.875752 0.101327 -0.844806 0.229755 -0.472491
0.540000 0.253081 1.136367 -0.966105 -1.277084 -0.275984 0.793551 2.875067 0.104211 -0.844246 0.229976 -0.472757
0.541698 0.251992 1.138659 -0.963600 -1.276475 -0.274699 0.794370 2.877486 0.104223 -0.844623 0.229732 -0.472199
0.543396 0.256241 1.168313 -0.982030 -1.267644 -0.268280 0.788705 2.861413 0.099043 -0.848369 0.231291 -0.465795
0.545095 0.260745 1.174041 -0.993176 -1.267872 -0.256478 0.791171 2.871783 0.093413 -0.847565 0.228550 -0.469759
0.546793 0.264752 1.176640 -0.998423 -1.271409 -0.249006 0.798544 2.852891 0.102734 -0.845570 0.231812 -0.469809
0.548491 0.263172 1.174163 -0.994401 -1.272581 -0.246181 0.800110 2.865076 0.100552 -0.845161 0.230373 -0.471721
0.550189 0.263150 1.174411 -0.992186 -1.273729 -0.244248 0.803094 2.863063 0.103417 -0.844785 0.230834 -0.471550
0.551887 0.260882 1.196753 -0.995848 -1.263113 -0.247333 0.793855 2.859267 0.096546 -0.849765 0.230767 -0.464032
0.553585 0.261376 1.196416 -0.994958 -1.264584 -0.243632 0.797605 2.856764 0.099909 -0.848820 0.231403 -0.464732
0.555283 0.261672 1.195933 -0.994461 -1.266045 -0.239159 0.801129 2.856934 0.102114 -0.847779 0.231727 -0.465989
0.556981 0.261512 1.195385 -0.994056 -1.266945 -0.234172 0.802829 2.870156 0.098483 -0.847353 0.229624 -0.468579
0.558680 0.260546 1.194214 -0.992325 -1.267696 -0.229493 0.805763 2.868929 0.101679 -0.845899 0.230936 -0.469878
0.560378 0.262330 1.195453 -0.995551 -1.269199 -0.222312 0.809214 2.873195 0.101172 -0.844856 0.230156 -0.472240
0.562076 0.270536 1.238836 -1.041280 -1.253738 -0.191855 0.796310 2.884098 0.076661 -0.846806 0.226936 -0.474913
0.563774 0.273863 1.242722 -1.049026 -1.255438 -0.181065 0.799572 2.889206 0.074506 -0.845513 0.225857 -0.478064
0.565472 0.276033 1.245649 -1.055053 -1.256358 -0.171034 0.801989 2.894722 0.072582 -0.844119 0.225134 -0.481155
0.567170 0.278448 1.248796 -1.060883 -1.257042 -0.161569 0.804360 2.896645 0.072148 -0.842735 0.224957 -0.483722
0.568868 0.280433 1.251564 -1.065866 -1.257792 -0.152242 0.806688 2.896869 0.072715 -0.841202 0.225456 -0.486067
0.570566 0.281963 1.253907 -1.070474 -1.258333 -0.142761 0.808709 2.896888 0.073519 -0.839478 0.226305 -0.488525
0.572264 0.284511 1.259251 -1.080214 -1.257192 -0.129429 0.809120 2.897186 0.072550 -0.837350 0.227015 -0.491981
0.573963 0.285931 1.261748 -1.084511 -1.257270 -0.120339 0.810312 2.897148 0.073240 -0.835733 0.227928 -0.494202
0.575661 0.285501 1.261612 -1.083668 -1.256761 -0.115229 0.810909 2.895753 0.075749 -0.834429 0.229493 -0.495301
0.577359 0.286578 1.265102 -1.090360 -1.255557 -0.103200 0.810475 2.896195 0.075561 -0.832168 0.231033 -0.498409
0.579057 0.303715 1.316534 -1.165345 -1.247412 -0.043828 0.799839 2.897300 0.051432 -0.827740 0.228815 -0.509750
0.580755 0.313894 1.359535 -1.227565 -1.240929 0.008411 0.787918 2.897300 0.031805 -0.822554 0.228505 -0.519787
0.582453 0.312853 1.359124 -1.226408 -1.239094 0.013437 0.786240 2.897300 0.033565 -0.821291 0.230364 -0.520853
0.584151 0.308767 1.343808 -1.204761 -1.239158 0.003502 0.788606 2.897300 0.042608 -0.821070 0.232925 -0.519399
0.585849 0.304704 1.330661 -1.185639 -1.238864 -0.004663 0.790990 2.888640 0.054541 -0.820296 0.237065 -0.517629
0.587547 0.300271 1.317469 -1.165694 -1.238903 -0.013435 0.795467 2.860724 0.075377 -0.818476 0.244840 -0.514265
0.589246 0.297190 1.309338 -1.153635 -1.238371 -0.016183 0.798936 2.827620 0.095970 -0.815435 0.253351 -0.511536
0.590944 0.297965 1.314954 -1.160482 -1.236257 -0.005298 0.801160 2.773129 0.119698 -0.810045 0.264951 -0.509216
0.592642 0.302274 1.329699 -1.184349 -1.234114 0.019449 0.800633 2.724633 0.136094 -0.803106 0.274932 -0.510794
0.594340 0.308567 1.351449 -1.219978 -1.232205 0.053640 0.798134 2.674845 0.149783 -0.794886 0.284496 -0.514571
0.596038 0.308801 1.360010 -1.230951 -1.228793 0.068428 0.797596 2.619322 0.172625 -0.787662 0.295728 -0.512186
0.597736 0.316065 1.376757 -1.265677 -1.232436 0.106091 0.800695 2.544322 0.200811 -0.773962 0.308600 -0.515194
0.599434 0.310437 1.382275 -1.260375 -1.221400 0.103663 0.794463 2.501503 0.218924 -0.770766 0.317872 -0.506902
0.601132 0.321432 1.395221 -1.300036 -1.232962 0.149780 0.802049 2.426503 0.249415 -0.752680 0.328569 -0.513135
0.602830 0.311796 1.417013 -1.301908 -1.210000 0.147924 0.786567 2.352637 0.273763 -0.748484 0.342970 -0.497189
0.604529 0.321631 1.410443 -1.320725 -1.227458 0.180626 0.799296 2.302502 0.301643 -0.730626 0.348982 -0.503397
0.606227 0.328186 1.410036 -1.339642 -1.238079 0.210109 0.805987 2.248754 0.328006 -0.713998 0.355295 -0.506344
0.607925 0.328184 1.424946 -1.356017 -1.232778 0.229279 0.801196 2.173754 0.356560 -0.700574 0.365539 -0.498441
0.609623 0.327641 1.402013 -1.335033 -1.237786 0.224940 0.810964 2.133249 0.385417 -0.687065 0.371647 -0.491197
0.611321 0.321698 1.366292 -1.292881 -1.240667 0.207980 0.825044 2.062525 0.432311 -0.665653 0.382357 -0.473093
0.613019 0.317638 1.332677 -1.266540 -1.250046 0.208069 0.838568 2.007619 0.470819 -0.641577 0.389086 -0.464028
0.614717 0.310877 1.284773 -1.231597 -1.265968 0.210579 0.859182 1.934846 0.521735 -0.605895 0.395465 -0.451985
0.616415 0.310103 1.209774 -1.198787 -1.308228 0.228818 0.901630 1.861047 0.581740 -0.555073 0.391923 -0.447066
0.618114 0.331301 1.159771 -1.182794 -1.350123 0.227671 0.948167 1.800685 0.623925 -0.528489 0.378407 -0.433850
0.619812 0.359569 1.084776 -1.153999 -1.408496 0.211285 1.015502 1.739880 0.672036 -0.500055 0.356127 -0.414109
0.621510 0.387330 1.009776 -1.131719 -1.466599 0.195475 1.081185 1.690821 0.712590 -0.474348 0.331683 -0.396479
0.623208 0.410082 0.944365 -1.116022 -1.515487 0.182331 1.135899 1.648880 0.745201 -0.451577 0.309613 -0.380648
0.624906 0.429667 0.886723 -1.105364 -1.557507 0.171686 1.182468 1.610609 0.772508 -0.430720 0.289460 -0.365958
0.626604 0.446625 0.835298 -1.098336 -1.593931 0.163398 1.222427 1.574017 0.796119 -0.410899 0.270982 -0.352030
0.628302 0.461532 0.788432 -1.094102 -1.626164 0.157021 1.257366 1.538477 0.816941 -0.391711 0.253751 -0.338791
0.630000 0.475514 0.747216 -1.093178 -1.654291 0.152961 1.287437 1.503226 0.835272 -0.373427 0.237837 -0.326048
0.631698 0.487821 0.706407 -1.092908 -1.680842 0.149672 1.315533 1.468377 0.852326 -0.354719 0.222093 -0.313671
0.633397 0.489493 0.677537 -1.092547 -1.695274 0.154278 1.329385 1.438704 0.864879 -0.336165 0.211840 -0.306760
0.635095 0.491646 0.668688 -1.096381 -1.698371 0.159296 1.330957 1.418741 0.871037 -0.326695 0.207852 -0.302262
0.636793 0.494990 0.660075 -1.097914 -1.701333 0.158225 1.333155 1.406300 0.875267 -0.321684 0.204501 -0.297667
0.638491 0.497420 0.656035 -1.099585 -1.701213 0.156547 1.332048 1.401472 0.876841 -0.320139 0.203195 -0.295590
0.640189 0.498331 0.647314 -1.103116 -1.703767 0.161648 1.332956 1.379502 0.883064 -0.309970 0.199239 -0.290554
0.641887 0.500802 0.639052 -1.104807 -1.706233 0.161595 1.334489 1.362287 0.888051 -0.303354 0.195769 -0.284634
0.643585 0.504326 0.632286 -1.105587 -1.707989 0.157796 1.335744 1.352770 0.891012 -0.300755 0.193312 -0.279774
0.645283 0.506504 0.624501 -1.104846 -1.709528 0.154052 1.336790 1.339873 0.894866 -0.296654 0.190676 -0.273594
0.646981 0.507065 0.617704 -1.104796 -1.710008 0.152378 1.336350 1.332064 0.897366 -0.293079 0.188684 -0.270623
0.648680 0.510785 0.599120 -1.101268 -1.717779 0.145809 1.344408 1.308451 0.905068 -0.284040 0.181922 -0.258993
0.650378 0.518002 0.589208 -1.099962 -1.722105 0.136073 1.349082 1.291692 0.909781 -0.281406 0.178104 -0.247765
0.652076 0.582816 0.514209 -1.104379 -1.783576 0.078125 1.417537 1.216692 0.933234 -0.270286 0.145423 -0.186739
0.653774 0.630511 0.452914 -1.103436 -1.828804 0.026526 1.463891 1.145743 0.949784 -0.257471 0.122540 -0.128854
0.655472 0.646732 0.419859 -1.097834 -1.847094 0.000869 1.480270 1.106796 0.957222 -0.247610 0.112472 -0.098815
0.657170 0.652737 0.407292 -1.097259 -1.851506 -0.007578 1.482773 1.088478 0.960127 -0.242380 0.108845 -0.086958
0.658868 0.667175 0.383612 -1.092687 -1.864340 -0.028354 1.491531 1.033786 0.966656 -0.229164 0.101976 -0.051582
0.660566 0.675031 0.370341 -1.090095 -1.869739 -0.040395 1.493435 1.000144 0.969814 -0.220884 0.098720 -0.030427
0.662264 0.680158 0.363413 -1.091760 -1.870957 -0.045488 1.492618 0.989244 0.970823 -0.218037 0.097017 -0.023472
0.663963 0.683881 0.358738 -1.092897 -1.870646 -0.049674 1.490381 0.980749 0.971463 -0.216055 0.096194 -0.018061
0.665661 0.687020 0.356180 -1.094218 -1.869168 -0.052938 1.487091 0.973924 0.971821 -0.214806 0.096074 -0.013849
0.667359 0.689680 0.354206 -1.095318 -1.867256 -0.055877 1.483387 0.967285 0.972121 -0.213620 0.096171 -0.009897
0.669057 0.687851 0.360903 -1.094795 -1.860059 -0.055732 1.474826 0.967305 0.971392 -0.215382 0.099485 -0.010489
0.670755 0.683783 0.372426 -1.093646 -1.849990 -0.054045 1.463653 0.971404 0.970012 -0.218973 0.104589 -0.013718
0.672453 0.678446 0.384135 -1.091609 -1.839309 -0.051978 1.451781 0.973740 0.968739 -0.221834 0.109835 -0.016452
0.674151 0.672436 0.395416 -1.089000 -1.828486 -0.049868 1.439674 0.974284 0.967619 -0.223935 0.114996 -0.018499
0.675849 0.666070 0.406286 -1.086066 -1.817631 -0.047822 1.427469 0.973515 0.966614 -0.225480 0.120067 -0.020007
0.677548 0.658681 0.416851 -1.082223 -1.806433 -0.045754 1.414824 0.971115 0.965762 -0.226273 0.125168 -0.020905
0.679246 0.649098 0.433557 -1.078561 -1.791541 -0.041914 1.398820 0.974961 0.963840 -0.229750 0.132559 -0.025611
0.680944 0.638338 0.448556 -1.073608 -1.776715 -0.038145 1.382616 0.974077 0.962455 -0.231119 0.139505 -0.028335
0.682642 0.627316 0.462204 -1.068123 -1.762213 -0.034729 1.366576 0.970434 0.961403 -0.231257 0.146080 -0.029766
0.684340 0.616257 0.475100 -1.062477 -1.747875 -0.031523 1.350593 0.964858 0.960564 -0.230561 0.152442 -0.030330
0.686038 0.604547 0.487367 -1.056073 -1.733399 -0.028602 1.334363 0.957695 0.959904 -0.229071 0.158748 -0.030172
0.687736 0.593841 0.499528 -1.050502 -1.719315 -0.026261 1.318625 0.952419 0.959002 -0.228360 0.165020 -0.030593
0.689434 0.582374 0.511522 -1.044296 -1.704818 -0.023884 1.302359 0.945222 0.958280 -0.226760 0.171350 -0.030319
0.691132 0.570808 0.523322 -1.038008 -1.690227 -0.021592 1.285924 0.936738 0.957665 -0.224600 0.177651 -0.029543
0.692831 0.558362 0.535220 -1.031061 -1.675022 -0.019178 1.268744 0.926236 0.957212 -0.221497 0.184105 -0.028105
0.694529 0.544183 0.549636 -1.023754 -1.657584 -0.015965 1.249295 0.916161 0.956446 -0.218452 0.191656 -0.027539
0.696227 0.530325 0.563482 -1.016542 -1.640392 -0.013139 1.230036 0.905142 0.955762 -0.214956 0.199027 -0.026473
0.697925 0.520752 0.576025 -1.012673 -1.625853 -0.011370 1.213721 0.897432 0.954781 -0.213285 0.205476 -0.026142
0.699623 0.513716 0.587270 -1.010394 -1.613248 -0.010965 1.199646 0.894283 0.953389 -0.213642 0.211371 -0.026986
0.701321 0.503715 0.598321 -1.005343 -1.599183 -0.010622 1.183884 0.888642 0.952247 -0.212402 0.217674 -0.026989
0.703019 0.493192 0.609501 -1.000000 -1.584671 -0.010096 1.167563 0.881140 0.951244 -0.210319 0.224057 -0.026433
0.704717 0.481909 0.620930 -0.994190 -1.569515 -0.009368 1.150464 0.871633 0.950379 -0.207283 0.230595 -0.025300
0.706415 0.470633 0.632407 -0.988471 -1.554226 -0.008661 1.133170 0.861096 0.949559 -0.203798 0.237141 -0.023849
0.708114 0.459432 0.643900 -0.982867 -1.538863 -0.008043 1.115750 0.849767 0.948757 -0.199966 0.243687 -0.022152
0.709812 0.448477 0.655335 -0.977478 -1.523571 -0.007599 1.098371 0.837994 0.947941 -0.195952 0.250197 -0.020302
0.711510 0.437788 0.666736 -0.972330 -1.508354 -0.007331 1.081042 0.825843 0.947099 -0.191791 0.256676 -0.018333
0.713208 0.427393 0.678149 -0.967478 -1.493211 -0.007216 1.063761 0.813325 0.946224 -0.187503 0.263130 -0.016268
0.714906 0.417266 0.689566 -0.962889 -1.478141 -0.007275 1.046528 0.800490 0.945309 -0.183104 0.269565 -0.014125
0.716604 0.407383 0.700988 -0.958534 -1.463139 -0.007519 1.029337 0.787367 0.944347 -0.178603 0.275985 -0.011920
0.718302 0.397799 0.712514 -0.954540 -1.448184 -0.007883 1.012164 0.773854 0.943336 -0.173990 0.282402 -0.009655
0.720000 0.385453 0.726248 -0.949301 -1.430254 -0.007170 0.991508 0.754365 0.942505 -0.166459 0.289720 -0.006112
0.721698 0.371486 0.741600 -0.943468 -1.410302 -0.005928 0.968445 0.730666 0.941694 -0.156889 0.297649 -0.001708
0.723397 0.356869 0.757987 -0.937559 -1.389219 -0.004630 0.943982 0.704389 0.940776 -0.146091 0.305923 0.003176
0.725095 0.342077 0.776192 -0.932316 -1.366927 -0.003667 0.918184 0.678439 0.939342 -0.135536 0.314979 0.007404
0.726793 0.329119 0.792163 -0.927355 -1.346976 -0.004293 0.895032 0.656635 0.937703 -0.126797 0.323294 0.010822
0.728491 0.317926 0.806119 -0.922759 -1.329267 -0.006238 0.874380 0.638290 0.935938 -0.119674 0.330926 0.013616
0.730189 0.312179 0.815731 -0.921019 -1.317544 -0.009914 0.860696 0.630168 0.934069 -0.117835 0.336790 0.014243
0.731887 0.308473 0.822934 -0.919837 -1.308592 -0.014649 0.850239 0.627183 0.932164 -0.118441 0.341834 0.013858
0.733585 0.305812 0.830528 -0.920126 -1.300073 -0.019047 0.840236 0.623613 0.930247 -0.119229 0.346762 0.013464
0.735283 0.304349 0.837161 -0.921017 -1.292937 -0.023866 0.831802 0.621916 0.928312 -0.121096 0.351299 0.012733
0.736981 0.303195 0.845102 -0.923400 -1.285129 -0.027734 0.822683 0.618813 0.926340 -0.122610 0.355976 0.011908
0.738680 0.304208 0.852006 -0.927548 -1.279308 -0.031660 0.815985 0.619276 0.924319 -0.126163 0.360020 0.010178
0.740378 0.308553 0.855684 -0.933252 -1.277358 -0.036161 0.814223 0.630108 0.922143 -0.134466 0.362676 0.006056
0.742076 0.316737 0.856657 -0.941126 -1.279453 -0.041369 0.817363 0.649093 0.919736 -0.146986 0.363978 0.000214
0.743774 0.327792 0.855605 -0.950460 -1.284479 -0.047158 0.824150 0.675218 0.916944 -0.162969 0.364146 -0.007201
0.745472 0.340578 0.852950 -0.960102 -1.291468 -0.053763 0.833352 0.706784 0.913660 -0.181362 0.363437 -0.015717
0.747170 0.353742 0.850010 -0.969446 -1.298841 -0.060982 0.842959 0.739710 0.909915 -0.200301 0.362405 -0.024416
0.748868 0.366916 0.847754 -0.979077 -1.305666 -0.067797 0.852092 0.773314 0.905723 -0.219340 0.361157 -0.033499
0.750566 0.379916 0.845821 -0.988345 -1.312189 -0.074866 0.860819 0.806748 0.901123 -0.238184 0.359778 -0.042489
0.752265 0.392563 0.844336 -0.997279 -1.318171 -0.081894 0.868942 0.840145 0.896136 -0.256772 0.358267 -0.051514
0.753963 0.404503 0.843424 -1.005724 -1.323305 -0.088642 0.876135 0.872997 0.890849 -0.274771 0.356692 -0.060497
0.755661 0.409645 0.844832 -1.009841 -1.322516 -0.093527 0.876624 0.896486 0.886413 -0.287043 0.356791 -0.067659
0.757359 0.415163 0.845765 -1.014508 -1.321997 -0.097585 0.877715 0.922279 0.881771 -0.299827 0.356170 -0.075675
0.759057 0.421317 0.846250 -1.019303 -1.322100 -0.101838 0.879501 0.949164 0.876866 -0.313027 0.355095 -0.083826
0.760755 0.427142 0.846746 -1.023753 -1.321903 -0.105829 0.880968 0.975555 0.871914 -0.325745 0.353871 -0.091826
0.762453 0.426222 0.852020 -1.026454 -1.314681 -0.107001 0.875235 0.999549 0.866472 -0.336020 0.355056 -0.101256
0.764151 0.415390 0.860848 -1.023507 -1.298605 -0.104342 0.859557 1.004656 0.863887 -0.336354 0.359495 -0.106437
0.765849 0.399117 0.870252 -1.016549 -1.278266 -0.100148 0.839271 1.004390 0.862418 -0.332611 0.365223 -0.110531
0.767548 0.387070 0.877700 -1.012783 -1.261599 -0.095969 0.823425 1.012135 0.860051 -0.332470 0.368994 -0.116707
0.769246 0.379534 0.883187 -1.012234 -1.248895 -0.091835 0.812183 1.026053 0.857041 -0.335432 0.370848 -0.124248
0.770944 0.375308 0.887215 -1.014035 -1.239173 -0.087374 0.804370 1.043685 0.853726 -0.340242 0.371245 -0.132527
0.772642 0.373139 0.889841 -1.016657 -1.231593 -0.083271 0.798872 1.063453 0.850244 -0.346115 0.370705 -0.140955
0.774340 0.360902 0.896018 -1.012181 -1.215300 -0.076692 0.783385 1.065005 0.849720 -0.342373 0.373938 -0.144661
0.776038 0.351853 0.904587 -1.014230 -1.200070 -0.069359 0.770024 1.084332 0.845024 -0.346591 0.376454 -0.155218
0.777736 0.344704 0.909802 -1.015159 -1.187906 -0.063002 0.759756 1.104749 0.840839 -0.350966 0.377649 -0.164904
0.779434 0.338894 0.912963 -1.017005 -1.177707 -0.055098 0.751742 1.127184 0.837005 -0.355317 0.377506 -0.175104
0.781132 0.322717 0.920734 -1.013207 -1.157907 -0.043614 0.733005 1.133396 0.835791 -0.350692 0.381385 -0.181699
0.782831 0.314272 0.926940 -1.016469 -1.144553 -0.032600 0.721573 1.154862 0.831474 -0.353723 0.382568 -0.192801
0.784529 0.308649 0.929856 -1.018346 -1.135080 -0.024071 0.713954 1.177554 0.827413 -0.357712 0.382548 -0.202701
0.786227 0.303686 0.934061 -1.021752 -1.125579 -0.015982 0.706191 1.203327 0.821945 -0.363481 0.382889 -0.213739
0.787925 0.302281 0.942642 -1.032772 -1.116354 -0.005526 0.698588 1.223918 0.816157 -0.369544 0.383403 -0.224337
0.789623 0.295792 0.945705 -1.032705 -1.106413 0.001601 0.689961 1.244503 0.811925 -0.372742 0.384235 -0.232817
0.791321 0.292943 0.946755 -1.034997 -1.100126 0.009002 0.685151 1.267008 0.807745 -0.377066 0.383413 -0.241587
0.793019 0.288719 0.948088 -1.036511 -1.092744 0.017511 0.679044 1.285558 0.804552 -0.379273 0.383043 -0.249251
0.794717 0.283176 0.949362 -1.036640 -1.084522 0.026422 0.671919 1.301393 0.802115 -0.379903 0.383111 -0.255953
0.796415 0.276953 0.950692 -1.036224 -1.075865 0.035866 0.664224 1.315194 0.800236 -0.379426 0.383436 -0.261982
0.798114 0.270015 0.952022 -1.035216 -1.066794 0.045864 0.655989 1.327314 0.798869 -0.377923 0.384001 -0.267442
0.799812 0.258654 0.955241 -1.032759 -1.053746 0.059174 0.643344 1.332909 0.799102 -0.372277 0.386130 -0.271566
0.801510 0.250317 0.955308 -1.030920 -1.044746 0.072268 0.634845 1.341903 0.799443 -0.367723 0.386511 -0.276190
0.803208 0.241802 0.954724 -1.028645 -1.036233 0.086132 0.626667 1.350064 0.800331 -0.362287 0.386747 -0.280438
0.804906 0.231710 0.954886 -1.025702 -1.026490 0.101067 0.616973 1.356854 0.801491 -0.355671 0.387633 -0.284345
0.806604 0.218258 0.956539 -1.021162 -1.013940 0.117930 0.604025 1.361097 0.803158 -0.346780 0.389803 -0.287637
0.808302 0.204258 0.958502 -1.016612 -1.001225 0.135868 0.590599 1.365189 0.804889 -0.337269 0.392191 -0.290844
0.810000 0.188561 0.961374 -1.011625 -0.987315 0.155677 0.575494 1.368053 0.806895 -0.326266 0.395221 -0.293719
0.811699 0.169326 0.965828 -1.005121 -0.970746 0.178496 0.556987 1.368504 0.809477 -0.312431 0.399482 -0.295884
0.813397 0.158725 0.966828 -1.003439 -0.962248 0.197667 0.546908 1.375937 0.810522 -0.304183 0.400872 -0.299715
0.815095 0.135017 0.973252 -0.995387 -0.943212 0.226228 0.524233 1.373674 0.813896 -0.285878 0.406600 -0.300872
0.816793 0.109409 0.979340 -0.986957 -0.925027 0.260438 0.500673 1.370074 0.818269 -0.263720 0.412271 -0.301531
0.818491 0.081519 0.987804 -0.977155 -0.905136 0.296881 0.474101 1.365963 0.822205 -0.239759 0.419241 -0.301217
0.820189 0.061403 0.992618 -0.970135 -0.892944 0.327979 0.455559 1.369293 0.824401 -0.221772 0.423925 -0.302437
0.821887 0.068956 0.988462 -0.982289 -0.900955 0.340013 0.461504 1.387356 0.822238 -0.225353 0.420766 -0.309996
0.823585 0.078261 0.983639 -0.995915 -0.910709 0.351743 0.468976 1.404843 0.820172 -0.229196 0.416959 -0.317700
0.825283 0.087544 0.978338 -1.008493 -0.920782 0.362680 0.476786 1.422460 0.818108 -0.232928 0.413089 -0.325271
0.826982 0.097588 0.974746 -1.023572 -0.930216 0.374252 0.483676 1.437679 0.816006 -0.236466 0.409393 -0.332588
0.828680 0.107534 0.971755 -1.038652 -0.939184 0.385584 0.490024 1.452135 0.813852 -0.239834 0.405896 -0.339666
0.830378 0.115866 0.967889 -1.050184 -0.947722 0.395850 0.496056 1.467713 0.811708 -0.242676 0.402760 -0.346444
0.832076 0.123679 0.965247 -1.061995 -0.955115 0.406309 0.500827 1.482378 0.809415 -0.245284 0.400111 -0.352979
0.833774 0.130746 0.964195 -1.074399 -0.961107 0.417456 0.503907 1.495887 0.806971 -0.247487 0.398089 -0.359268
0.835472 0.137372 0.963720 -1.086806 -0.966534 0.428960 0.506516 1.509287 0.804436 -0.249522 0.396236 -0.365538
0.837170 0.144283 0.964680 -1.100989 -0.971315 0.441109 0.508307 1.521600 0.801731 -0.251631 0.394570 -0.371785
0.838868 0.151200 0.966911 -1.116632 -0.975502 0.454182 0.509367 1.533009 0.798923 -0.253624 0.393041 -0.378042
0.840566 0.158067 0.969657 -1.132504 -0.979329 0.467137 0.510246 1.544578 0.795912 -0.255886 0.391559 -0.384353
0.842265 0.164004 0.971779 -1.146195 -0.982905 0.479230 0.511147 1.557522 0.792723 -0.258193 0.390284 -0.390646
0.843963 0.169579 0.974558 -1.160147 -0.985922 0.491688 0.511672 1.570368 0.789415 -0.260488 0.389101 -0.396951
0.845661 0.174301 0.976829 -1.172137 -0.988587 0.503304 0.512159 1.584365 0.785939 -0.262850 0.388136 -0.403188
0.847359 0.178131 0.979403 -1.183404 -0.990600 0.515182 0.512056 1.598467 0.782404 -0.264922 0.387459 -0.409311
0.849057 0.181103 0.982196 -1.193801 -0.991919 0.527082 0.511470 1.612753 0.778808 -0.266824 0.387038 -0.415289
0.850755 0.182525 0.983522 -1.200376 -0.992933 0.537742 0.511082 1.628886 0.775175 -0.268462 0.386956 -0.421066
0.852453 0.248802 0.988463 -1.241448 -0.999613 0.462768 0.553211 1.703795 0.742172 -0.346227 0.366199 -0.441821
0.854151 0.323703 1.016884 -1.300126 -1.004128 0.387792 0.590647 1.758175 0.704077 -0.425753 0.340334 -0.455173
0.855849 0.398648 1.063616 -1.363453 -1.010506 0.312806 0.625294 1.810093 0.656631 -0.506192 0.311061 -0.464592
0.857548 0.472101 1.132465 -1.433294 -1.020796 0.237814 0.658433 1.868832 0.593910 -0.589666 0.276698 -0.472232
0.859246 0.521066 1.204682 -1.493565 -1.027040 0.187751 0.679353 1.908542 0.538146 -0.651066 0.247744 -0.474483
0.860944 0.532217 1.255217 -1.542490 -1.019223 0.188948 0.677582 1.912417 0.512811 -0.673534 0.236392 -0.476964
0.862642 0.527729 1.310498 -1.608861 -1.002776 0.221242 0.663084 1.887635 0.500016 -0.682253 0.232333 -0.480142
0.864340 0.505812 1.350678 -1.672400 -0.977882 0.277241 0.635693 1.848707 0.503019 -0.674874 0.237069 -0.485092
0.866038 0.485366 1.391437 -1.733441 -0.953153 0.321995 0.610449 1.819547 0.499684 -0.673885 0.238750 -0.489074
0.867736 0.465127 1.431006 -1.791298 -0.927184 0.357380 0.586582 1.798771 0.491461 -0.677674 0.238460 -0.492301
0.869434 0.443733 1.468572 -1.846900 -0.898793 0.386510 0.563147 1.783819 0.480001 -0.684471 0.237084 -0.494864
0.871133 0.420449 1.501493 -1.897968 -0.866834 0.410322 0.539366 1.775043 0.466496 -0.692813 0.235477 -0.496932
0.872831 0.397251 1.526202 -1.936982 -0.831210 0.423625 0.516906 1.777888 0.450060 -0.703187 0.233405 -0.498494
0.874529 0.373648 1.552267 -1.982334 -0.794940 0.438017 0.495329 1.782127 0.431262 -0.715069 0.229355 -0.500086
0.876227 0.356286 1.572449 -2.023642 -0.768093 0.454972 0.480667 1.787222 0.416833 -0.724115 0.223717 -0.501856
0.877925 0.337391 1.586973 -2.058297 -0.736572 0.468981 0.465045 1.796367 0.402709 -0.732855 0.218733 -0.502897
0.879623 0.316972 1.597893 -2.087423 -0.698452 0.477108 0.448555 1.810970 0.386354 -0.743236 0.213379 -0.502793
0.881321 0.294031 1.604174 -2.109233 -0.650237 0.477644 0.430159 1.834133 0.366469 -0.755795 0.207186 -0.501547
0.883019 0.269589 1.605160 -2.122097 -0.592283 0.470645 0.410970 1.866384 0.343875 -0.770077 0.199232 -0.499036
0.884717 0.256512 1.608161 -2.135128 -0.554887 0.466850 0.402763 1.892864 0.326347 -0.781483 0.188926 -0.497080
0.886416 0.251359 1.612600 -2.146774 -0.533420 0.464732 0.401966 1.913712 0.313135 -0.790279 0.178275 -0.495605
0.888114 0.251572 1.617753 -2.157152 -0.524049 0.465019 0.405956 1.929681 0.303875 -0.796570 0.168286 -0.494789
0.889812 0.251842 1.622788 -2.168184 -0.515645 0.466969 0.410081 1.944238 0.295661 -0.802122 0.158653 -0.493978
0.891510 0.252013 1.627648 -2.179714 -0.507942 0.470325 0.414388 1.957162 0.288532 -0.807030 0.149437 -0.493072
0.893208 0.252470 1.632998 -2.191990 -0.501521 0.474235 0.419149 1.968455 0.281960 -0.811616 0.140426 -0.491994
0.894906 0.251979 1.641740 -2.209659 -0.494592 0.477780 0.424303 1.973655 0.275088 -0.817228 0.131310 -0.489104
0.896604 0.251916 1.648860 -2.222088 -0.487666 0.479107 0.430155 1.974958 0.271157 -0.822157 0.123702 -0.485004
0.898302 0.250961 1.658790 -2.237281 -0.479648 0.478178 0.436580 1.968670 0.267796 -0.828182 0.116658 -0.478321
0.900000 0.248083 1.672608 -2.255962 -0.468640 0.472729 0.443510 1.952121 0.264513 -0.836165 0.110417 -0.467622
0.901699 0.244770 1.685092 -2.270152 -0.456470 0.465320 0.450784 1.927408 0.265407 -0.843527 0.106996 -0.454503
0.903397 0.241731 1.697587 -2.286742 -0.446924 0.459822 0.457687 1.913001 0.261837 -0.850653 0.101683 -0.444399
0.905095 0.236287 1.718446 -2.308884 -0.435281 0.439969 0.465397 1.902114 0.246743 -0.862601 0.092857 -0.431757
0.906793 0.231466 1.736822 -2.330441 -0.426973 0.424680 0.472673 1.900105 0.230636 -0.872604 0.083185 -0.422432
0.908491 0.226030 1.754903 -2.351855 -0.419616 0.409889 0.480052 1.896631 0.215258 -0.881860 0.074369 -0.412863
0.910189 0.223143 1.762748 -2.362647 -0.412882 0.404966 0.485959 1.897711 0.208390 -0.886674 0.067982 -0.407138
0.911887 0.225164 1.762800 -2.370009 -0.413227 0.411589 0.489852 1.938638 0.194049 -0.887593 0.053564 -0.414311
0.913585 0.229983 1.762799 -2.396810 -0.427684 0.447055 0.493375 1.993102 0.179498 -0.883576 0.036266 -0.430998
0.915283 0.231482 1.762793 -2.410904 -0.430138 0.461382 0.495658 2.041595 0.162534 -0.882283 0.020383 -0.441298
0.916982 0.238856 1.762798 -2.417943 -0.446072 0.478683 0.502477 2.078319 0.154527 -0.878263 0.009135 -0.452428
0.918680 0.238168 1.762798 -2.427826 -0.443028 0.488089 0.505176 2.102989 0.146236 -0.877894 -0.000431 -0.455979
0.920378 0.237042 1.762799 -2.442673 -0.441538 0.504704 0.507719 2.121681 0.141462 -0.876734 -0.008255 -0.459628
0.922076 0.236526 1.762789 -2.453823 -0.440524 0.518418 0.511319 2.133936 0.139483 -0.875887 -0.014274 -0.461696
0.923774 0.236509 1.762782 -2.464486 -0.440878 0.532493 0.515228 2.145829 0.137996 -0.874746 -0.020013 -0.464086
0.925472 0.236703 1.762776 -2.475065 -0.442051 0.546995 0.519247 2.157402 0.136837 -0.873392 -0.025531 -0.466701
0.927170 0.236968 1.762771 -2.485701 -0.443740 0.561880 0.523284 2.168639 0.135929 -0.871878 -0.030854 -0.469469
0.928345 0.237367 1.762754 -2.493246 -0.445746 0.572920 0.526144 2.176690 0.135435 -0.870576 -0.034494 -0.471767
0.930000 0.238371 1.761978 -2.520381 -0.459366 0.613038 0.527416 2.202416 0.132888 -0.863772 -0.041483 -0.484271
0.931178 0.238902 1.762103 -2.522742 -0.459599 0.617636 0.531216 2.204783 0.133935 -0.863562 -0.043894 -0.484144
0.932357 0.239467 1.762128 -2.526423 -0.460778 0.624328 0.534785 2.208194 0.134931 -0.862910 -0.046393 -0.484797
0.933535 0.240063 1.762038 -2.531186 -0.462809 0.632845 0.538143 2.212437 0.135936 -0.861856 -0.048924 -0.486140
0.934714 0.240690 1.761808 -2.536776 -0.465586 0.642913 0.541313 2.217312 0.137016 -0.860442 -0.051436 -0.488078
0.935892 0.241349 1.761399 -2.542920 -0.468994 0.654258 0.544314 2.222654 0.138229 -0.858704 -0.053880 -0.490528
0.937071 0.242047 1.760756 -2.549356 -0.472929 0.666651 0.547156 2.228345 0.139633 -0.856664 -0.056209 -0.493427
0.938249 0.242789 1.759805 -2.555835 -0.477298 0.679912 0.549841 2.234310 0.141283 -0.854332 -0.058379 -0.496736
0.939427 0.243590 1.758457 -2.562118 -0.482028 0.693913 0.552363 2.240514 0.143239 -0.851705 -0.060343 -0.500440
0.940606 0.244464 1.756611 -2.567983 -0.487064 0.708568 0.554712 2.246949 0.145560 -0.848764 -0.062053 -0.504540
0.941784 0.245426 1.754149 -2.573213 -0.492364 0.723839 0.556876 2.253594 0.148330 -0.845482 -0.063447 -0.509051
0.942963 0.246488 1.750964 -2.577634 -0.497921 0.739733 0.558835 2.260480 0.151608 -0.841814 -0.064471 -0.514011
0.944141 0.247652 1.746929 -2.581079 -0.503717 0.756295 0.560570 2.267534 0.155509 -0.837717 -0.065039 -0.519438
0.945320 0.248908 1.741940 -2.583421 -0.509766 0.773591 0.562055 2.274736 0.160118 -0.833135 -0.065079 -0.525369
0.946498 0.250233 1.735908 -2.584568 -0.516087 0.791692 0.563267 2.282056 0.165501 -0.828013 -0.064519 -0.531828
0.947676 0.251588 1.728787 -2.584458 -0.522693 0.810622 0.564189 2.289441 0.171703 -0.822309 -0.063300 -0.538814
0.948855 0.252922 1.720582 -2.583064 -0.529592 0.830349 0.564819 2.296814 0.178728 -0.815999 -0.061382 -0.546291
0.950033 0.254176 1.711336 -2.580385 -0.536779 0.850797 0.565165 2.304088 0.186559 -0.809078 -0.058744 -0.554201
0.951212 0.255290 1.701133 -2.576444 -0.544241 0.871840 0.565249 2.311169 0.195144 -0.801557 -0.055387 -0.562457
0.952390 0.256208 1.690072 -2.571265 -0.551958 0.893331 0.565097 2.317967 0.204424 -0.793458 -0.051327 -0.570965
0.953569 0.256886 1.678258 -2.564869 -0.559902 0.915104 0.564748 2.324404 0.214330 -0.784810 -0.046593 -0.579626
0.954747 0.257287 1.665801 -2.557276 -0.568041 0.936991 0.564239 2.330413 0.224790 -0.775644 -0.041225 -0.588342
0.955925 0.257381 1.652820 -2.548534 -0.576330 0.958826 0.563613 2.335943 0.235718 -0.766007 -0.035282 -0.597014
0.957104 0.257150 1.639432 -2.538697 -0.584720 0.980453 0.562912 2.340956 0.247029 -0.755946 -0.028829 -0.605550
0.958282 0.256583 1.625765 -2.527848 -0.593161 1.001726 0.562178 2.345432 0.258625 -0.745519 -0.021949 -0.613866
0.959461 0.255680 1.611940 -2.516088 -0.601604 1.022518 0.561454 2.349364 0.270411 -0.734788 -0.014728 -0.621890
0.960639 0.254451 1.598080 -2.503538 -0.610011 1.042734 0.560774 2.352757 0.282291 -0.723816 -0.007256 -0.629563
0.961818 0.252909 1.584284 -2.490321 -0.618351 1.062309 0.560169 2.355630 0.294183 -0.712658 0.000383 -0.636848
0.962996 0.251070 1.570613 -2.476521 -0.626593 1.081220 0.559654 2.358008 0.306034 -0.701352 0.008129 -0.643726
0.964174 0.248946 1.557082 -2.462177 -0.634709 1.099468 0.559238 2.359922 0.317821 -0.689917 0.015944 -0.650193
0.965353 0.246542 1.543676 -2.447285 -0.642666 1.117073 0.558924 2.361403 0.329542 -0.678356 0.023810 -0.656253
0.966531 0.243860 1.530351 -2.431799 -0.650429 1.134054 0.558713 2.362478 0.341213 -0.666661 0.031724 -0.661914
0.967710 0.240901 1.517051 -2.415641 -0.657964 1.150420 0.558610 2.363172 0.352859 -0.654814 0.039689 -0.667184
0.968888 0.237664 1.503721 -2.398721 -0.665245 1.166167 0.558627 2.363505 0.364505 -0.642796 0.047712 -0.672066
0.970067 0.234154 1.490330 -2.380974 -0.672253 1.181269 0.558782 2.363491 0.376158 -0.630600 0.055783 -0.676562
0.971245 0.230387 1.476890 -2.362407 -0.678987 1.195691 0.559100 2.363151 0.387795 -0.618240 0.063871 -0.680672
0.972423 0.226387 1.463451 -2.343090 -0.685452 1.209392 0.559604 2.362528 0.399354 -0.605753 0.071924 -0.684402
0.973602 0.222187 1.450095 -2.323180 -0.691768 1.222399 0.560265 2.361961 0.410630 -0.593165 0.079902 -0.687862
0.974780 0.217829 1.436939 -2.302900 -0.698016 1.234721 0.561055 2.361751 0.421410 -0.580548 0.087746 -0.691143
0.975959 0.213367 1.424127 -2.282554 -0.704222 1.246354 0.561956 2.362162 0.431478 -0.568025 0.095379 -0.694317
0.977137 0.208872 1.411828 -2.262506 -0.710399 1.257285 0.562932 2.363550 0.440566 -0.555764 0.102715 -0.697480
0.978316 0.204432 1.400227 -2.243182 -0.716538 1.267489 0.563941 2.366376 0.448345 -0.543974 0.109660 -0.700752
0.979494 0.200165 1.389529 -2.225067 -0.722593 1.276907 0.564934 2.371211 0.454428 -0.532926 0.116105 -0.704277
0.980672 0.196210 1.379948 -2.208689 -0.728467 1.285426 0.565865 2.378721 0.458372 -0.522943 0.121928 -0.708208
0.981851 0.192740 1.371703 -2.194612 -0.733994 1.292864 0.566701 2.389661 0.459684 -0.514413 0.126975 -0.712704
0.983029 0.189956 1.365018 -2.183411 -0.738930 1.298943 0.567436 2.404829 0.457832 -0.507770 0.131049 -0.717904
0.984208 0.188098 1.360120 -2.175680 -0.742919 1.303259 0.568105 2.425049 0.452241 -0.503501 0.133873 -0.723908
0.985386 0.187449 1.357308 -2.172057 -0.745458 1.305231 0.568798 2.451156 0.442266 -0.502171 0.135048 -0.730744
0.986565 0.188357 1.356968 -2.173290 -0.745849 1.304050 0.569687 2.483972 0.427160 -0.504426 0.133954 -0.738339
0.987743 0.191306 1.359624 -2.180454 -0.743183 1.298585 0.571051 2.524387 0.405942 -0.511006 0.129580 -0.746521
0.988921 0.196867 1.366409 -2.194899 -0.736271 1.287300 0.573228 2.573307 0.377319 -0.522832 0.120498 -0.754823
0.990100 0.205747 1.378700 -2.218552 -0.723666 1.268167 0.576738 2.631740 0.339569 -0.540677 0.104439 -0.762531
0.991278 0.218494 1.399029 -2.253559 -0.703655 1.238572 0.582061 2.700592 0.290515 -0.565106 0.078405 -0.768186
0.992457 0.234905 1.430907 -2.301828 -0.673765 1.195102 0.590290 2.774854 0.230423 -0.596058 0.038453 -0.768206
0.993635 0.252870 1.478503 -2.363870 -0.632589 1.134588 0.602013 2.846049 0.161348 -0.632245 -0.018169 -0.757564
0.994814 0.266391 1.539467 -2.431591 -0.583430 1.060811 0.617337 2.889100 0.097953 -0.669816 -0.084666 -0.731152
0.995992 0.270854 1.597037 -2.487668 -0.539074 0.991926 0.632618 2.897300 0.054307 -0.701275 -0.141298 -0.696634
0.997170 0.269435 1.641064 -2.526353 -0.505432 0.937896 0.644240 2.897300 0.024060 -0.723048 -0.181741 -0.666027
0.998349 0.264671 1.678134 -2.557046 -0.476737 0.891045 0.654572 2.886321 0.003184 -0.741465 -0.212891 -0.636315
0.999527 0.257617 1.708471 -2.581425 -0.450746 0.850703 0.664074 2.863591 -0.008659 -0.758523 -0.235682 -0.607472
1.000706 0.248489 1.733165 -2.601575 -0.423609 0.814366 0.672114 2.836233 -0.015927 -0.774774 -0.253062 -0.579165
1.001884 0.237291 1.750176 -2.616906 -0.391244 0.782079 0.677698 2.808947 -0.019893 -0.789986 -0.266059 -0.552032
1.003063 0.223812 1.759084 -2.627841 -0.349876 0.752748 0.679984 2.785109 -0.022057 -0.804221 -0.276297 -0.525740
1.004241 0.209205 1.762800 -2.636238 -0.303574 0.725687 0.680387 2.764431 -0.023359 -0.817204 -0.284974 -0.500421
1.005419 0.194273 1.762800 -2.642651 -0.254956 0.701000 0.679569 2.745971 -0.023712 -0.828915 -0.292295 -0.476341
1.006598 0.185604 1.762800 -2.644561 -0.227093 0.686653 0.682050 2.720538 -0.017426 -0.838185 -0.293092 -0.459608
1.007776 0.182639 1.762800 -2.641607 -0.217211 0.680930 0.687209 2.689964 -0.005573 -0.845428 -0.288400 -0.449494
1.008955 0.180961 1.762800 -2.636744 -0.211031 0.676229 0.692599 2.660012 0.006773 -0.851825 -0.282768 -0.440897
1.010133 0.179594 1.762800 -2.630249 -0.205380 0.670253 0.697930 2.631950 0.018449 -0.857656 -0.277340 -0.432630
1.011312 0.178631 1.762800 -2.621259 -0.200254 0.662312 0.703015 2.605561 0.029564 -0.863017 -0.271955 -0.424698
1.012490 0.178252 1.762800 -2.608866 -0.196116 0.651590 0.708228 2.580785 0.040197 -0.867880 -0.266673 -0.417198
1.013668 0.178207 1.762800 -2.592271 -0.192005 0.636581 0.713327 2.557629 0.050107 -0.872449 -0.261627 -0.409722
1.014847 0.178969 1.762800 -2.570118 -0.189146 0.616747 0.718623 2.535753 0.059671 -0.876638 -0.256547 -0.402653
1.016025 0.180312 1.762800 -2.541718 -0.186806 0.590685 0.724097 2.515202 0.068648 -0.880602 -0.251631 -0.395613
1.017204 0.182460 1.762800 -2.506229 -0.185517 0.557915 0.729704 2.495706 0.077212 -0.884356 -0.246655 -0.388735
1.018382 0.185378 1.762800 -2.463573 -0.185305 0.518113 0.735689 2.477181 0.085344 -0.887948 -0.241725 -0.381883
1.019561 0.189147 1.762800 -2.413970 -0.186436 0.471647 0.741835 2.459287 0.093154 -0.891436 -0.236608 -0.375074
1.020739 0.193622 1.762800 -2.358104 -0.188751 0.418827 0.748299 2.442007 0.100554 -0.894884 -0.231443 -0.368110
1.021918 0.199336 1.762800 -2.296496 -0.193606 0.360921 0.755278 2.424915 0.107892 -0.898231 -0.225884 -0.361271
1.023096 0.205821 1.762800 -2.230077 -0.200003 0.297913 0.762525 2.408029 0.114832 -0.901667 -0.220108 -0.354065
1.024274 0.214120 1.762800 -2.159395 -0.210302 0.231424 0.770776 2.391325 0.121710 -0.905034 -0.213861 -0.346933
1.025453 0.224532 1.762800 -2.085323 -0.225043 0.162090 0.779977 2.374924 0.128301 -0.908435 -0.207065 -0.339718
1.026631 0.237965 1.762800 -2.009357 -0.246078 0.091648 0.791028 2.359485 0.134459 -0.911821 -0.199891 -0.332485
1.027810 0.256263 1.762800 -1.934728 -0.276943 0.024397 0.804904 2.346174 0.140050 -0.915003 -0.192345 -0.325819
1.028988 0.278242 1.762800 -1.865909 -0.315208 -0.036678 0.821200 2.336362 0.144295 -0.918052 -0.185402 -0.319351
1.030167 0.302622 1.762800 -1.810871 -0.358280 -0.083178 0.839028 2.332607 0.146844 -0.920356 -0.180273 -0.314458
1.031345 0.328846 1.762800 -1.766087 -0.404565 -0.119406 0.858002 2.336262 0.147060 -0.921959 -0.177644 -0.311139
1.032523 0.367059 1.762800 -1.712481 -0.471721 -0.164197 0.886099 2.351363 0.143116 -0.923829 -0.178077 -0.307158
1.033702 0.381613 1.756823 -1.668771 -0.495275 -0.202697 0.894943 2.367875 0.139566 -0.924658 -0.180033 -0.305152
1.034880 0.394091 1.745308 -1.616086 -0.514735 -0.247238 0.901316 2.385829 0.137626 -0.925182 -0.181500 -0.303572
1.036059 0.404565 1.729674 -1.559633 -0.531193 -0.293001 0.905515 2.406220 0.136668 -0.925138 -0.183042 -0.303211
1.037237 0.412962 1.713070 -1.503544 -0.545550 -0.338983 0.907938 2.428582 0.135111 -0.924957 -0.185170 -0.303170
1.038416 0.419453 1.696048 -1.449838 -0.558001 -0.382746 0.908846 2.452380 0.133227 -0.924492 -0.187810 -0.303796
1.039594 0.424249 1.679830 -1.400375 -0.568774 -0.423074 0.908609 2.476571 0.130901 -0.923862 -0.190878 -0.304811
1.040772 0.427636 1.665338 -1.356557 -0.577984 -0.458923 0.907623 2.499868 0.128258 -0.923177 -0.194153 -0.305939
1.041951 0.429930 1.653049 -1.319271 -0.585663 -0.489355 0.906291 2.520850 0.125710 -0.922516 -0.197281 -0.306988
1.043129 0.431438 1.643156 -1.288816 -0.591858 -0.513931 0.904949 2.538514 0.123607 -0.921937 -0.199976 -0.307835
1.044308 0.432408 1.635494 -1.264553 -0.596704 -0.533127 0.903758 2.552796 0.122043 -0.921461 -0.202163 -0.308457
1.045486 0.433025 1.629767 -1.245563 -0.600392 -0.547711 0.902794 2.563965 0.121020 -0.921090 -0.203845 -0.308859
1.046665 0.433415 1.625619 -1.230822 -0.603131 -0.558556 0.902067 2.572485 0.120483 -0.920817 -0.205076 -0.309069
1.047843 0.433662 1.622695 -1.219353 -0.605125 -0.566515 0.901554 2.578889 0.120346 -0.920626 -0.205935 -0.309122
1.049021 0.433817 1.620684 -1.210306 -0.606560 -0.572333 0.901215 2.583681 0.120523 -0.920498 -0.206506 -0.309053
1.050200 0.433912 1.619330 -1.202993 -0.607587 -0.576617 0.901008 2.587294 0.120930 -0.920417 -0.206864 -0.308893
1.051378 0.433968 1.618436 -1.196887 -0.608325 -0.579834 0.900897 2.590074 0.121503 -0.920371 -0.207070 -0.308668
1.052557 0.433997 1.617856 -1.191601 -0.608864 -0.582330 0.900855 2.592281 0.122191 -0.920348 -0.207171 -0.308396
1.053735 0.434006 1.617486 -1.186858 -0.609268 -0.584348 0.900861 2.594103 0.122955 -0.920341 -0.207203 -0.308092
1.054914 0.434001 1.617254 -1.182469 -0.609583 -0.586058 0.900900 2.595672 0.123770 -0.920344 -0.207189 -0.307766
1.056092 0.433986 1.617112 -1.178306 -0.609839 -0.587573 0.900963 2.597076 0.124617 -0.920354 -0.207147 -0.307423
1.057270 0.433961 1.617027 -1.174285 -0.610058 -0.588969 0.901042 2.598375 0.125485 -0.920368 -0.207087 -0.307070
1.058449 0.433929 1.616980 -1.170351 -0.610252 -0.590293 0.901135 2.599608 0.126367 -0.920383 -0.207017 -0.306708
1.059627 0.433890 1.616955 -1.166471 -0.610431 -0.591577 0.901237 2.600798 0.127257 -0.920400 -0.206941 -0.306340
1.060806 0.433845 1.616947 -1.162622 -0.610600 -0.592838 0.901347 2.601962 0.128151 -0.920418 -0.206863 -0.305966
1.061984 0.433794 1.616948 -1.158791 -0.610762 -0.594091 0.901465 2.603110 0.129049 -0.920436 -0.206784 -0.305589
1.063163 0.433737 1.616957 -1.154970 -0.610920 -0.595341 0.901590 2.604246 0.129948 -0.920454 -0.206705 -0.305207
1.064341 0.433675 1.616971 -1.151153 -0.611074 -0.596594 0.901721 2.605376 0.130849 -0.920471 -0.206628 -0.304822
1.065519 0.433607 1.616990 -1.147339 -0.611226 -0.597852 0.901857 2.606501 0.131750 -0.920488 -0.206552 -0.304434
1.066698 0.433532 1.617012 -1.143525 -0.611374 -0.599116 0.901999 2.607623 0.132650 -0.920505 -0.206478 -0.304042
1.067876 0.433451 1.617039 -1.139712 -0.611518 -0.600388 0.902144 2.608745 0.133549 -0.920521 -0.206407 -0.303649
1.069055 0.433360 1.617056 -1.135891 -0.611651 -0.601653 0.902293 2.609871 0.134456 -0.920532 -0.206336 -0.303263
1.070233 0.433165 1.616509 -1.131821 -0.611560 -0.602359 0.902415 2.611113 0.135731 -0.920383 -0.206140 -0.303280
1.071412 0.432598 1.613882 -1.126831 -0.610675 -0.600991 0.902440 2.612767 0.138365 -0.919649 -0.205466 -0.304769
1.072590 0.432000 1.611226 -1.121820 -0.609784 -0.599600 0.902473 2.614416 0.141018 -0.918901 -0.204770 -0.306276
1.073768 0.431378 1.608597 -1.116812 -0.608907 -0.598239 0.902516 2.616044 0.143656 -0.918152 -0.204065 -0.307760
1.074947 0.430735 1.605994 -1.111807 -0.608043 -0.596909 0.902570 2.617652 0.146279 -0.917405 -0.203350 -0.309223
1.076125 0.430069 1.603415 -1.106804 -0.607194 -0.595611 0.902635 2.619237 0.148889 -0.916659 -0.202624 -0.310662
1.077304 0.429382 1.600862 -1.101802 -0.606359 -0.594344 0.902711 2.620798 0.151486 -0.915914 -0.201889 -0.312080
1.078482 0.428673 1.598332 -1.096801 -0.605537 -0.593108 0.902799 2.622337 0.154071 -0.915170 -0.201144 -0.313475
1.079661 0.427944 1.595825 -1.091799 -0.604729 -0.591902 0.902898 2.623853 0.156644 -0.914427 -0.200389 -0.314849
1.080839 0.427193 1.593342 -1.086797 -0.603934 -0.590727 0.903007 2.625346 0.159206 -0.913685 -0.199624 -0.316202
1.082017 0.426421 1.590882 -1.081794 -0.603151 -0.589580 0.903128 2.626816 0.161757 -0.912943 -0.198850 -0.317534
1.083196 0.425629 1.588444 -1.076791 -0.602380 -0.588463 0.903260 2.628265 0.164297 -0.912202 -0.198068 -0.318846
1.084374 0.424817 1.586028 -1.071788 -0.601622 -0.587374 0.903402 2.629692 0.166826 -0.911462 -0.197276 -0.320137
1.085553 0.423984 1.583634 -1.066783 -0.600875 -0.586314 0.903555 2.631098 0.169344 -0.910723 -0.196476 -0.321410
1.086731 0.423131 1.581262 -1.061778 -0.600139 -0.585281 0.903718 2.632483 0.171852 -0.909983 -0.195668 -0.322663
1.087910 0.422258 1.578912 -1.056771 -0.599413 -0.584275 0.903892 2.633847 0.174350 -0.909244 -0.194852 -0.323898
1.089088 0.421366 1.576583 -1.051764 -0.598698 -0.583296 0.904076 2.635192 0.176838 -0.908506 -0.194028 -0.325114
1.090266 0.420454 1.574276 -1.046756 -0.597993 -0.582344 0.904270 2.636517 0.179316 -0.907767 -0.193197 -0.326312
1.091445 0.419522 1.571990 -1.041748 -0.597298 -0.581417 0.904474 2.637823 0.181784 -0.907029 -0.192359 -0.327493
1.092623 0.418572 1.569724 -1.036738 -0.596611 -0.580515 0.904688 2.639111 0.184242 -0.906291 -0.191514 -0.328656
1.093802 0.417602 1.567480 -1.031729 -0.595934 -0.579639 0.904912 2.640380 0.186690 -0.905552 -0.190662 -0.329802
1.094980 0.416614 1.565258 -1.026720 -0.595266 -0.578785 0.905146 2.641631 0.189129 -0.904814 -0.189804 -0.330932
1.096159 0.415607 1.563056 -1.021712 -0.594606 -0.577955 0.905390 2.642864 0.191558 -0.904076 -0.188940 -0.332046
1.097337 0.414583 1.560876 -1.016707 -0.593955 -0.577145 0.905644 2.644080 0.193977 -0.903337 -0.188070 -0.333144
1.098515 0.413541 1.558718 -1.011707 -0.593311 -0.576353 0.905909 2.645279 0.196387 -0.902598 -0.187195 -0.334226
1.099694 0.412483 1.556583 -1.006715 -0.592676 -0.575578 0.906184 2.646462 0.198787 -0.901858 -0.186315 -0.335294
1.100872 0.411410 1.554472 -1.001736 -0.592051 -0.574814 0.906470 2.647628 0.201176 -0.901118 -0.185431 -0.336348
1.102051 0.410324 1.552385 -0.996774 -0.591434 -0.574056 0.906769 2.648780 0.203554 -0.900377 -0.184542 -0.337387
1.103229 0.409228 1.550326 -0.991838 -0.590830 -0.573297 0.907082 2.649917 0.205921 -0.899636 -0.183651 -0.338414
1.104408 0.408125 1.548295 -0.986940 -0.590240 -0.572527 0.907413 2.651040 0.208276 -0.898893 -0.182758 -0.339429
1.105586 0.407020 1.546297 -0.982096 -0.589668 -0.571730 0.907763 2.652152 0.210616 -0.898149 -0.181864 -0.340433
1.106764 0.405922 1.544336 -0.977329 -0.589120 -0.570886 0.908139 2.653254 0.212941 -0.897403 -0.180971 -0.341429
1.107943 0.404840 1.542419 -0.972670 -0.588603 -0.569966 0.908547 2.654349 0.215246 -0.896655 -0.180082 -0.342417
1.109121 0.403785 1.540553 -0.968157 -0.588124 -0.568939 0.908995 2.655440 0.217528 -0.895904 -0.179199 -0.343402
1.110300 0.402768 1.538747 -0.963827 -0.587694 -0.567770 0.909491 2.656530 0.219785 -0.895150 -0.178327 -0.344386
1.111478 0.401801 1.537005 -0.959710 -0.587317 -0.566432 0.910040 2.657622 0.222012 -0.894391 -0.177465 -0.345371
1.112657 0.400886 1.535330 -0.955819 -0.586997 -0.564915 0.910646 2.658717 0.224208 -0.893629 -0.176617 -0.346358
1.113835 0.400020 1.533715 -0.952135 -0.586730 -0.563234 0.911303 2.659815 0.226377 -0.892863 -0.175780 -0.347347
1.115013 0.399184 1.532146 -0.948596 -0.586503 -0.561445 0.911999 2.660911 0.228522 -0.892095 -0.174949 -0.348335
1.116192 0.398356 1.530606 -0.945126 -0.586297 -0.559613 0.912719 2.662001 0.230653 -0.891324 -0.174120 -0.349317
1.117370 0.397515 1.529078 -0.941657 -0.586098 -0.557799 0.913446 2.663080 0.232776 -0.890553 -0.173287 -0.350288
1.118549 0.396645 1.527551 -0.938133 -0.585893 -0.556051 0.914169 2.664144 0.234896 -0.889782 -0.172446 -0.351245
1.119727 0.395740 1.526020 -0.934537 -0.585679 -0.554384 0.914886 2.665192 0.237016 -0.889012 -0.171596 -0.352188
1.120906 0.394797 1.524484 -0.930857 -0.585453 -0.552809 0.915594 2.666225 0.239135 -0.888241 -0.170737 -0.353115
1.122084 0.393808 1.522936 -0.927065 -0.585208 -0.551350 0.916287 2.667238 0.241258 -0.887472 -0.169867 -0.354025
1.123262 0.392764 1.521373 -0.923137 -0.584940 -0.550027 0.916960 2.668232 0.243387 -0.886703 -0.168984 -0.354916
1.124441 0.391670 1.519798 -0.919087 -0.584649 -0.548830 0.917617 2.669206 0.245520 -0.885935 -0.168089 -0.355789
1.125619 0.390538 1.518219 -0.914955 -0.584346 -0.547722 0.918264 2.670164 0.247653 -0.885167 -0.167185 -0.356647
1.126798 0.389385 1.516649 -0.910796 -0.584043 -0.546654 0.918915 2.671111 0.249781 -0.884398 -0.166278 -0.357494
1.127976 0.388229 1.515100 -0.906669 -0.583752 -0.545574 0.919580 2.672052 0.251898 -0.883627 -0.165370 -0.358334
1.129155 0.387086 1.513582 -0.902626 -0.583486 -0.544437 0.920271 2.672992 0.253998 -0.882854 -0.164467 -0.359171
1.130333 0.385969 1.512102 -0.898707 -0.583252 -0.543207 0.920994 2.673934 0.256078 -0.882078 -0.163570 -0.360009
1.131511 0.384882 1.510663 -0.894925 -0.583054 -0.541872 0.921754 2.674880 0.258136 -0.881300 -0.162681 -0.360848
1.132690 0.383819 1.509260 -0.891263 -0.582886 -0.540448 0.922545 2.675827 0.260174 -0.880518 -0.161799 -0.361688
1.133868 0.382777 1.507891 -0.887705 -0.582744 -0.538947 0.923364 2.676776 0.262194 -0.879734 -0.160923 -0.362528
1.135047 0.381757 1.506556 -0.884259 -0.582632 -0.537364 0.924213 2.677726 0.264195 -0.878947 -0.160052 -0.363369
1.136225 0.380759 1.505253 -0.880922 -0.582548 -0.535699 0.925091 2.678679 0.266176 -0.878157 -0.159187 -0.364211
1.137404 0.379772 1.503974 -0.877655 -0.582483 -0.533988 0.925990 2.679632 0.268143 -0.877366 -0.158326 -0.365050
1.138582 0.378781 1.502710 -0.874407 -0.582429 -0.532276 0.926901 2.680578 0.270101 -0.876573 -0.157463 -0.365885
1.139760 0.377768 1.501450 -0.871128 -0.582372 -0.530606 0.927813 2.681515 0.272054 -0.875779 -0.156597 -0.366709
1.140939 0.376724 1.500188 -0.867779 -0.582305 -0.529012 0.928719 2.682438 0.274008 -0.874984 -0.155724 -0.367522
1.142117 0.375644 1.498921 -0.864354 -0.582226 -0.527500 0.929618 2.683347 0.275962 -0.874190 -0.154843 -0.368322
1.143296 0.374534 1.497653 -0.860862 -0.582137 -0.526060 0.930511 2.684243 0.277916 -0.873395 -0.153956 -0.369109
1.144474 0.373391 1.496384 -0.857305 -0.582038 -0.524693 0.931399 2.685125 0.279870 -0.872599 -0.153063 -0.369885
1.145653 0.372215 1.495115 -0.853679 -0.581924 -0.523401 0.932279 2.685993 0.281825 -0.871803 -0.152163 -0.370649
1.146831 0.371012 1.493852 -0.850010 -0.581800 -0.522161 0.933155 2.686849 0.283776 -0.871006 -0.151259 -0.371403
1.148009 0.369801 1.492605 -0.846359 -0.581678 -0.520920 0.934040 2.687700 0.285718 -0.870207 -0.150354 -0.372153
1.149188 0.368605 1.491387 -0.842792 -0.581575 -0.519619 0.934947 2.688553 0.287643 -0.869406 -0.149455 -0.372904
1.150366 0.367443 1.490206 -0.839369 -0.581503 -0.518204 0.935888 2.689416 0.289546 -0.868602 -0.148565 -0.373661
1.151545 0.366325 1.489068 -0.836123 -0.581471 -0.516648 0.936868 2.690291 0.291421 -0.867794 -0.147687 -0.374428
1.152723 0.365402 1.488260 -0.833198 -0.581551 -0.515275 0.937886 2.691186 0.293080 -0.867105 -0.146962 -0.375013
1.153902 0.364719 1.487867 -0.830607 -0.581760 -0.514226 0.938931 2.692098 0.294464 -0.866578 -0.146438 -0.375352
1.155080 0.364230 1.487823 -0.828264 -0.582069 -0.513487 0.939995 2.693024 0.295618 -0.866191 -0.146084 -0.375477
1.156258 0.363880 1.488043 -0.826065 -0.582448 -0.513039 0.941065 2.693955 0.296596 -0.865914 -0.145863 -0.375430
1.157437 0.363615 1.488447 -0.823903 -0.582864 -0.512872 0.942128 2.694885 0.297452 -0.865721 -0.145737 -0.375247
1.158615 0.363383 1.488970 -0.821684 -0.583291 -0.512983 0.943172 2.695805 0.298228 -0.865588 -0.145676 -0.374960
1.159794 0.363146 1.489558 -0.819333 -0.583704 -0.513371 0.944187 2.696709 0.298959 -0.865499 -0.145654 -0.374593
1.160972 0.362877 1.490176 -0.816806 -0.584091 -0.514025 0.945168 2.697594 0.299670 -0.865439 -0.145654 -0.374162
1.162151 0.362572 1.490806 -0.814110 -0.584448 -0.514903 0.946118 2.698460 0.300373 -0.865400 -0.145666 -0.373686
1.163329 0.362240 1.491443 -0.811300 -0.584786 -0.515936 0.947050 2.699315 0.301070 -0.865372 -0.145687 -0.373180
1.164507 0.361901 1.492091 -0.808449 -0.585119 -0.517039 0.947977 2.700170 0.301758 -0.865353 -0.145718 -0.372657
1.165686 0.361581 1.492758 -0.805643 -0.585464 -0.518128 0.948917 2.701035 0.302433 -0.865336 -0.145763 -0.372131
1.166864 0.361302 1.493453 -0.802959 -0.585836 -0.519128 0.949884 2.701920 0.303088 -0.865319 -0.145825 -0.371611
1.168043 0.361082 1.494183 -0.800454 -0.586247 -0.519984 0.950891 2.702834 0.303717 -0.865302 -0.145907 -0.371106
1.169221 0.360929 1.494950 -0.798150 -0.586702 -0.520673 0.951941 2.703778 0.304320 -0.865282 -0.146011 -0.370618
1.170400 0.360830 1.495748 -0.796013 -0.587192 -0.521224 0.953028 2.704748 0.304900 -0.865260 -0.146132 -0.370145
1.171578 0.360767 1.496568 -0.793986 -0.587704 -0.521687 0.954141 2.705735 0.305464 -0.865236 -0.146268 -0.369680
1.172756 0.360717 1.497396 -0.791999 -0.588223 -0.522125 0.955266 2.706730 0.306023 -0.865212 -0.146411 -0.369219
1.173935 0.360657 1.498223 -0.789983 -0.588734 -0.522597 0.956390 2.707721 0.306583 -0.865187 -0.146557 -0.368753
1.175113 0.360569 1.499039 -0.787881 -0.589223 -0.523155 0.957502 2.708700 0.307153 -0.865163 -0.146700 -0.368278
1.176292 0.360438 1.499838 -0.785654 -0.589681 -0.523833 0.958594 2.709659 0.307737 -0.865141 -0.146837 -0.367788
1.177470 0.360264 1.500621 -0.783299 -0.590105 -0.524634 0.959664 2.710595 0.308337 -0.865119 -0.146967 -0.367284
1.178649 0.360047 1.501392 -0.780829 -0.590495 -0.525547 0.960714 2.711505 0.308954 -0.865099 -0.147089 -0.366765
1.179827 0.359787 1.502152 -0.778244 -0.590845 -0.526573 0.961742 2.712381 0.309587 -0.865080 -0.147203 -0.366230
1.181005 0.359481 1.502905 -0.775545 -0.591150 -0.527710 0.962745 2.713215 0.310242 -0.865062 -0.147307 -0.365676
1.182184 0.359134 1.503662 -0.772766 -0.591405 -0.528931 0.963728 2.713996 0.310916 -0.865046 -0.147399 -0.365104
1.183362 0.358767 1.504440 -0.769980 -0.591614 -0.530167 0.964698 2.714716 0.311608 -0.865030 -0.147482 -0.364517
1.184541 0.358405 1.505264 -0.767290 -0.591778 -0.531332 0.965670 2.715367 0.312311 -0.865015 -0.147557 -0.363920
1.185719 0.358079 1.506162 -0.764814 -0.591900 -0.532318 0.966659 2.715934 0.313019 -0.865000 -0.147629 -0.363318
1.186898 0.357820 1.507165 -0.762680 -0.591981 -0.533012 0.967680 2.716403 0.313728 -0.864983 -0.147699 -0.362718
1.188076 0.357696 1.508350 -0.761180 -0.592011 -0.533156 0.968764 2.716720 0.314428 -0.864964 -0.147770 -0.362128
""", sep=" ").reshape(-1,12)
