#!/usr/bin/env python3
"""Move the follower through waypoints after disassembly, for stage 2 experiments.

    rosrun beetle stereo_separation_motion.py [_robot:=beetle2] [_hold:=3.0]

Waypoints are offsets [dx, dy, dz, dyaw_deg] from the follower's pose when the
script starts, expressed in its heading at that moment (x forward = away from
the leader for direction=1). Position mode, world frame, target = COG, as in
the existing FlightNav users. Ctrl-C or /emergency_assembly_interuption sends
STAY_HERE. Run it only after disassembly_motion has separated the robots.
"""
import numpy as np
import rospy
from aerial_robot_msgs.msg import FlightNav
from nav_msgs.msg import Odometry
from scipy.spatial.transform import Rotation
from std_msgs.msg import Empty

DEFAULT_WAYPOINTS = [   # dx, dy, dz [m], dyaw [deg]
    [0.10, 0.0, 0.00, 0.0],
    [0.20, 0.0, 0.00, 0.0],
    [0.30, 0.0, 0.00, 0.0],
    [0.30, 0.0, 0.10, 0.0],
    [0.30, 0.0, 0.10, 5.0],
    [0.20, 0.0, -0.05, -5.0],
    [0.10, 0.0, 0.00, 0.0],
]


class Mover(object):

    def __init__(self):
        self.robot = rospy.get_param('~robot', 'beetle2')
        self.hold = float(rospy.get_param('~hold', 3.0))
        self.tol = float(rospy.get_param('~tolerance', 0.03))
        self.timeout = float(rospy.get_param('~timeout', 15.0))
        self.waypoints = rospy.get_param('~waypoints', DEFAULT_WAYPOINTS)
        self.odom = None
        self.stopped = False
        self.pub = rospy.Publisher('/%s/uav/nav' % self.robot, FlightNav, queue_size=10)
        rospy.Subscriber('/%s/uav/cog/odom' % self.robot, Odometry, self.odom_cb, queue_size=1)
        rospy.Subscriber('/emergency_assembly_interuption', Empty, lambda _m: self.stop('emergency'))
        rospy.on_shutdown(lambda: self.stop('shutdown'))

    def odom_cb(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_euler('xyz')[2]
        self.odom = (np.array([p.x, p.y, p.z]), yaw)

    def stop(self, reason):
        if not self.stopped:
            self.stopped = True
            msg = FlightNav(target=FlightNav.COG, control_frame=FlightNav.WORLD_FRAME,
                            pos_xy_nav_mode=FlightNav.STAY_HERE_MODE)
            self.pub.publish(msg)
            rospy.logwarn('stereo_separation_motion: stop (%s)', reason)

    def send(self, pos, yaw):
        msg = FlightNav(target=FlightNav.COG, control_frame=FlightNav.WORLD_FRAME,
                        pos_xy_nav_mode=FlightNav.POS_MODE, pos_z_nav_mode=FlightNav.POS_MODE,
                        yaw_nav_mode=FlightNav.POS_MODE)
        msg.target_pos_x, msg.target_pos_y, msg.target_pos_z = (float(v) for v in pos)
        msg.target_yaw = float(yaw)
        self.pub.publish(msg)

    def run(self):
        while self.odom is None and not rospy.is_shutdown():
            rospy.loginfo_throttle(2.0, 'waiting for /%s/uav/cog/odom' % self.robot)
            rospy.sleep(0.1)
        p0, yaw0 = self.odom
        Rz = Rotation.from_euler('z', yaw0).as_matrix()
        rate = rospy.Rate(10)
        for k, (dx, dy, dz, dyaw) in enumerate(self.waypoints):
            target = p0 + Rz @ np.array([dx, dy, dz])
            yaw = yaw0 + np.radians(dyaw)
            rospy.loginfo('waypoint %d/%d: offset %s, yaw %+.1f deg',
                          k + 1, len(self.waypoints), [dx, dy, dz], dyaw)
            t0 = rospy.get_time()
            reached = None
            while not rospy.is_shutdown() and not self.stopped:
                self.send(target, yaw)
                err = np.linalg.norm(self.odom[0] - target)
                now = rospy.get_time()
                if err < self.tol and reached is None:
                    reached = now
                if reached is not None and now - reached >= self.hold:
                    break
                if now - t0 > self.timeout:
                    rospy.logwarn('waypoint %d not reached (error %.3f m), continuing', k + 1, err)
                    break
                rate.sleep()
            if self.stopped or rospy.is_shutdown():
                return
        rospy.loginfo('stereo_separation_motion: done, holding the last waypoint')


if __name__ == '__main__':
    rospy.init_node('stereo_separation_motion')
    Mover().run()
