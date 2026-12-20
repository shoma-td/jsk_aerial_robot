#!/usr/bin/env python3
"""Move the follower to commanded relative poses using ONLY the stereo estimate (stage 3).

    roslaunch beetle stereo_relative_motion.launch       (robots separated and hovering)

Inputs
  /stereo_relative_pose/relative_pose  PoseStamped  T_fc1_fc2 estimate (stage 2 node)
  /<follower>/uav/cog/odom             Odometry     follower's own odometry (to convert
                                                    the relative error into a world target)
Output
  /<follower>/uav/nav                  FlightNav    position targets (world frame, COG)
  ~status  std_msgs/String  JSON every cycle: state, target, estimated gap, error
  ~result  std_msgs/String  JSON per finished target: hold window [t_start, t_end] etc.
                            (stereo_relative_motion_check.py evaluates it against GT)

Targets (~targets): list of [gap_x, gap_y, gap_z, yaw_deg], follower connector in the
leader connector frame (~frame: connector) or T_fc1_fc2 (~frame: fc).
Ctrl-C, abort or /emergency_assembly_interuption -> STAY_HERE.
With ~evaluate the ground truth is LOGGED next to each result (never used for control).
"""
import collections
import json
from pathlib import Path
import sys

import numpy as np
import rospy
import yaml
from aerial_robot_msgs.msg import FlightNav
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from std_msgs.msg import Empty, String

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG / 'script'))
from beetle.stereo.relative_motion import (RelativeMotionController,  # noqa: E402
                                           connector_gap)
from beetle.stereo.rig import inv                                     # noqa: E402
from beetle.stereo.ros_utils import pose_msg_to_T                     # noqa: E402

DEFAULT_TARGETS = [   # connector gap x, y, z [m], yaw [deg]
    [0.50, 0.00, 0.00, 0.0],
    [0.30, 0.00, 0.00, 0.0],
    [0.30, 0.00, 0.10, 0.0],
    [0.40, 0.05, 0.00, 5.0],
    [0.30, 0.00, 0.00, 0.0],
]


class PoseBuffer(object):
    """Recent stamped poses; nearest lookup within tol."""

    def __init__(self, size=500):
        self.buf = collections.deque(maxlen=size)

    def add(self, stamp, T):
        self.buf.append((stamp, T))

    def at(self, stamp, tol=0.05):
        if not self.buf:
            return None
        t, T = min(self.buf, key=lambda x: abs(x[0] - stamp))
        return T if abs(t - stamp) <= tol else None

    def latest(self):
        return self.buf[-1] if self.buf else None


def main():
    rospy.init_node('stereo_relative_motion')
    config = rospy.get_param('~config', str(PKG / 'config' / 'StereoCamera.yaml'))
    targets = rospy.get_param('~targets', DEFAULT_TARGETS)
    frame = rospy.get_param('~frame', 'connector')
    estimate_topic = rospy.get_param('~estimate_topic', '/stereo_relative_pose/relative_pose')
    evaluate = bool(rospy.get_param('~evaluate', False))
    with open(config) as f:
        cfg = yaml.safe_load(f)['stereo']
    leader, follower = cfg.get('leader', 'beetle1'), cfg.get('follower', 'beetle2')
    ctrl = RelativeMotionController(cfg, targets, frame)
    p = ctrl.params
    rospy.loginfo('stereo_relative_motion: %d targets (%s frame): %s', len(targets), frame, targets)

    odom = PoseBuffer()
    est = PoseBuffer(size=5)
    gt = {r: PoseBuffer() for r in (leader, follower)} if evaluate else None
    state = {'stopped': False}

    nav_pub = rospy.Publisher('/%s/uav/nav' % follower, FlightNav, queue_size=10)
    status_pub = rospy.Publisher('~status', String, queue_size=10)
    result_pub = rospy.Publisher('~result', String, queue_size=10, latch=True)
    rospy.Subscriber('/%s/uav/cog/odom' % follower, Odometry,
                     lambda m: odom.add(m.header.stamp.to_sec(), pose_msg_to_T(m.pose.pose)),
                     queue_size=50)
    rospy.Subscriber(estimate_topic, PoseStamped,
                     lambda m: est.add(m.header.stamp.to_sec(), pose_msg_to_T(m.pose)), queue_size=5)
    if evaluate:
        topic = cfg.get('ground_truth', {}).get('odom_topic', '/{robot}/ground_truth')
        for r in (leader, follower):
            rospy.Subscriber(topic.format(robot=r), Odometry,
                             lambda m, r=r: gt[r].add(m.header.stamp.to_sec(), pose_msg_to_T(m.pose.pose)),
                             queue_size=50)
        rospy.logwarn('stereo_relative_motion: ~evaluate=true, ground truth is LOGGED only')

    def stop(reason):
        if state['stopped']:
            return
        state['stopped'] = True
        nav_pub.publish(FlightNav(target=FlightNav.COG, control_frame=FlightNav.WORLD_FRAME,
                                  pos_xy_nav_mode=FlightNav.STAY_HERE_MODE))
        rospy.logwarn('stereo_relative_motion: STAY_HERE (%s)', reason)

    rospy.Subscriber('/emergency_assembly_interuption', Empty, lambda _m: stop('emergency'))
    rospy.on_shutdown(lambda: stop('shutdown'))

    def true_gap(t):
        if gt is None:
            return None
        T1, T2 = gt[leader].at(t), gt[follower].at(t)
        return None if T1 is None or T2 is None else connector_gap(cfg, inv(T1) @ T2)

    n_results = 0
    rate = rospy.Rate(p['rate_hz'])
    while not rospy.is_shutdown() and not state['stopped']:
        now = rospy.get_time()
        e = est.latest()
        T_w_f = odom.at(e[0]) if e is not None else None
        index = ctrl.index
        action, payload = ctrl.update(now, e, T_w_f)
        status = {'state': action, 'index': index, 'target': ctrl.targets[index] if index < len(targets) else None}
        if e is not None:
            status['est_gap'] = [round(float(v), 4) for v in connector_gap(cfg, e[1])]
            status['est_age'] = round(now - e[0], 3)
        if action == 'move':
            msg = FlightNav(target=FlightNav.COG, control_frame=FlightNav.WORLD_FRAME,
                            pos_xy_nav_mode=FlightNav.POS_MODE, pos_z_nav_mode=FlightNav.POS_MODE,
                            yaw_nav_mode=FlightNav.POS_MODE)
            msg.target_pos_x, msg.target_pos_y, msg.target_pos_z = (float(v) for v in payload.position)
            msg.target_yaw = float(payload.yaw)
            nav_pub.publish(msg)
            status.update(error_m=round(payload.error_norm, 4),
                          yaw_error_deg=round(float(np.degrees(payload.yaw_error)), 2),
                          limited=payload.limited)
        elif action == 'abort':
            stop(payload)
        elif action == 'hold':
            status['reason'] = payload
        tg = true_gap(e[0]) if e is not None else None
        if tg is not None:
            status['true_gap'] = [round(float(v), 4) for v in tg]
        status_pub.publish(String(json.dumps(status)))

        for r in ctrl.results[n_results:]:
            res = {'index': r.index, 'target': r.target, 'status': r.status,
                   't_start': r.t_start, 't_end': r.t_end,
                   'est_error_m': r.est_error_m, 'est_yaw_error_deg': r.est_yaw_error_deg}
            tg = true_gap(r.t_end)
            if tg is not None:
                res['true_gap_at_end'] = tg.tolist()
                res['true_error_m'] = float(np.linalg.norm(tg[:3] - np.array(r.target[:3])))
            result_pub.publish(String(json.dumps(res)))
            rospy.loginfo('stereo_relative_motion: target %d %s %s -> %s', r.index, r.target,
                          r.status, json.dumps({k: v for k, v in res.items() if k != 'target'}))
        n_results = len(ctrl.results)
        if action == 'done':
            rospy.loginfo('stereo_relative_motion: all targets finished, holding the last one')
            break
        rospy.loginfo_throttle(1.0, 'stereo_relative_motion: %s' % json.dumps(status))
        try:
            rate.sleep()
        except rospy.ROSTimeMovedBackwardsException:
            pass
        except rospy.ROSInterruptException:
            break


if __name__ == '__main__':
    main()
