"""Docking with the stereo relative pose instead of the AprilTag (stage 4).

Everything except the measurement is inherited from the tag version
(assembly_alignment_forapriltag.DockingMotion): DockingGuidance phases
(prealign -> approach -> complete), velocity commands in the follower body,
hold / abort handling and the SMACH wiring.

Only snapshot() changes. The tag version computes `lc_fc` (follower connector
in the leader connector frame) from a tag detection; here it comes directly
from the stage 2 estimator:
    /stereo_relative_pose/connector_pose   PoseStamped   T_lc_fcon at the image time
Ground truth is not used.

Parameters (~docking/stereo/..., see config/Dockingconfig_forstereo.yaml)
    topic                 estimate topic
    max_age               [s] receive age above which the estimate is not used
    filter_tau            [s] low-pass of p, r (same filter as the tag version)
    track_gain, yaw_gain, max_speed, max_yaw_rate   as in the tag version
    latency_compensation  predict p forward by (now - image stamp) with the
                          guidance velocity of the previous tick
"""
import threading

import numpy as np
import rospy
import tf
from geometry_msgs.msg import PoseStamped

from beetle.assembly_alignment_forapriltag import DockingMotion, pose_to_matrix


class StereoDockingMotion(DockingMotion):

    def __init__(self, leader, follower, attach_dir=1):
        super().__init__(leader, follower, attach_dir)

        def param(name, default):
            return rospy.get_param('~docking/stereo/' + name, default)

        # override the tag-specific gains with the stereo ones
        self.max_age = param('max_age', 0.5)
        self.filter_tau = param('filter_tau', 0.15)
        self.track_gain = param('track_gain', 1.0)
        self.yaw_gain = param('yaw_gain', 0.5)
        self.max_speed = param('max_speed', 0.15)
        self.max_yaw_rate = param('max_yaw_rate', 0.2)
        self.latency_compensation = bool(param('latency_compensation', False))
        topic = param('topic', '/stereo_relative_pose/connector_pose')

        self.stereo_lock = threading.Lock()
        self.lc_fc_meas = None       # T_lc_fcon (4x4)
        self.meas_stamp = None       # image capture time [s]
        self.meas_recv = None        # receive time (rospy.Time)
        self.subscribers.append(rospy.Subscriber(topic, PoseStamped, self.stereo_cb, queue_size=1))
        rospy.loginfo('[StereoDocking] using %s (max_age %.2f s, latency_compensation %s)',
                      topic, self.max_age, self.latency_compensation)

    def stereo_cb(self, msg):
        matrix = pose_to_matrix(msg.pose)
        if not np.all(np.isfinite(matrix)):
            return
        with self.stereo_lock:
            self.lc_fc_meas = matrix
            self.meas_stamp = msg.header.stamp.to_sec()
            self.meas_recv = rospy.Time.now()

    def snapshot(self):
        with self.stereo_lock:
            lc_fc, stamp, recv = self.lc_fc_meas, self.meas_stamp, self.meas_recv
        now = rospy.Time.now()
        if lc_fc is None or (now - recv).to_sec() > self.max_age:
            self.filtered = None
            raise ValueError('no fresh stereo estimate')

        if self.filtered is not None and self.filtered[0] == stamp:
            _, p, r = self.filtered
            return p.copy(), p.copy(), r.copy()

        p = lc_fc[:3, 3].copy()
        p[0] *= self.direction
        r = np.array(tf.transformations.euler_from_matrix(lc_fc))
        if self.latency_compensation:
            age = max(0.0, now.to_sec() - stamp)
            p = p + np.asarray(self.guidance.velocity, dtype=float) * age

        if self.filtered is not None:
            t0, p0, r0 = self.filtered
            dt = stamp - t0
            if dt > 0:
                alpha = dt / (self.filter_tau + dt)
                p = p0 + alpha * (p - p0)
                angle_delta = (r - r0 + np.pi) % (2.0 * np.pi) - np.pi
                r = r0 + alpha * angle_delta
        self.filtered = (stamp, p.copy(), r.copy())
        self.fc_lc_rot = np.linalg.inv(lc_fc)[:3, :3].copy()
        return p.copy(), p.copy(), r.copy()
