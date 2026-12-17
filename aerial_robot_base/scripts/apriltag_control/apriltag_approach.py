#!/usr/bin/env python3

import rospy
import threading
import copy
import tf

from apriltag_ros.msg import AprilTagDetectionArray
from geometry_msgs.msg import PoseStamped
from aerial_robot_msgs.msg import FlightNav
from std_msgs.msg import UInt8


class AprilTagApproach:

    def __init__(self):
        # Parameters
        self.target_id = rospy.get_param('~target_id', 0)
        self.max_detection_age = rospy.get_param(
            '~max_detection_age', 1.0
        )

        # Detection data
        self.latest_pose = None
        self.last_detection_time = None
        self.base_frame = rospy.get_param('~base_frame', 'fc')
        self.tf_listener = tf.TransformListener()

        self.lock = threading.Lock()

        self.enable_control = rospy.get_param('~enable_control', False)
        self.standoff_distance = rospy.get_param('~standoff_distance', 0.20)
        self.forward_gain = rospy.get_param('~forward_gain', 0.2)
        self.lateral_gain = rospy.get_param('~lateral_gain', 1.5)
        self.vertical_gain = rospy.get_param('~vertical_gain', 1.5)
        self.max_vertical_speed = rospy.get_param('~max_vertical_speed', 0.1)
        self.vertical_deadband = rospy.get_param('~vertical_deadband', 0.01)
        self.max_forward_speed = rospy.get_param('~max_forward_speed', 0.05)
        self.max_lateral_speed = rospy.get_param('~max_lateral_speed', 0.1)
        self.lateral_deadband = rospy.get_param('~lateral_deadband', 0.01)
        self.hover_state = rospy.get_param('~hover_state', 5)

        self.flight_state = None
        self.flight_state_time = None

        self.nav_pub = rospy.Publisher(
            rospy.get_param('~nav_topic', 'uav/nav'),
            FlightNav,
            queue_size=1
        )
        self.flight_state_sub = rospy.Subscriber(
            rospy.get_param('~flight_state_topic', 'flight_state'),
            UInt8,
            self.flight_state_callback,
            queue_size=1
        )

        # Subscriber
        self.sub = rospy.Subscriber(
            '/tag_detections',
            AprilTagDetectionArray,
            self.tag_callback,
            queue_size=1
        )

        rospy.loginfo(
            "AprilTagApproach initialized. Target ID: %d",
            self.target_id
        )

    def tag_callback(self, msg):

        for detection in msg.detections:

            # Check target ID
            if self.target_id not in detection.id:
                continue

            # Extract pose
            pose = PoseStamped()
            pose.header = detection.pose.header
            pose.pose = detection.pose.pose.pose

            with self.lock:
                self.latest_pose = copy.deepcopy(pose)
                self.last_detection_time = rospy.Time.now()

            rospy.loginfo_throttle(
                2.0,
                "AprilTag %d detected",
                self.target_id
            )

            return

        with self.lock:
            self.latest_pose = None
            self.last_detection_time = None



    def get_pose(self):

        with self.lock:
            if self.latest_pose is None:
                return None

            if self.last_detection_time is None:
                return None

            elapsed = (
                rospy.Time.now() - self.last_detection_time
            ).to_sec()

            if elapsed > self.max_detection_age:
                return None

            return copy.deepcopy(self.latest_pose)


    def is_detected(self):

        return self.get_pose() is not None

    def flight_state_callback(self, msg):
        self.flight_state = msg.data
        self.flight_state_time = rospy.Time.now()


    def is_hovering(self):
        if self.flight_state is None or self.flight_state_time is None:
            return False

        age = (rospy.Time.now() - self.flight_state_time).to_sec()
        return 0.0 <= age <= 0.5 and self.flight_state == self.hover_state


    def calculate_velocity(self, pose):
        # get_pose() が返すのは PoseStamped
        p = pose.pose.position

        # 前方距離が目標距離より大きい間だけ前進
        forward = max(
            0.0,
            min(
                self.max_forward_speed,
                self.forward_gain * (p.z - self.standoff_distance)
            )
        )

        # カメラ +X は右、機体 LOCAL_FRAME +Y は左
        lateral = 0.0
        if abs(p.x) > self.lateral_deadband:
            lateral = max(
                -self.max_lateral_speed,
                min(self.max_lateral_speed, -self.lateral_gain * p.x)
            )

        vertical = 0.0
        if abs(p.y) > self.vertical_deadband:
            vertical = max(
                -self.max_vertical_speed,
                min(self.max_vertical_speed, -self.vertical_gain * p.y)
            )

        return forward, lateral, vertical


    def publish_velocity(self, forward, lateral, vertical):
        msg = FlightNav()
        msg.header.stamp = rospy.Time.now()
        msg.control_frame = FlightNav.LOCAL_FRAME
        msg.target = FlightNav.COG
        msg.pos_xy_nav_mode = FlightNav.VEL_MODE
        msg.pos_z_nav_mode = FlightNav.VEL_MODE
        msg.target_vel_z = vertical
        msg.target_vel_x = forward
        msg.target_vel_y = lateral
        self.nav_pub.publish(msg)



if __name__ == '__main__':

    rospy.init_node('apriltag_approach')

    april_tag = AprilTagApproach()

    rospy.loginfo("Waiting for AprilTag detection...")

    rate = rospy.Rate(10)

    while not rospy.is_shutdown():
        pose = april_tag.get_pose()

        if april_tag.enable_control and april_tag.is_hovering():
            if pose is None:
                # タグが見えない、または古いときは停止指令
                april_tag.publish_velocity(0.0, 0.0, 0.0)
            else:
                forward, lateral, vertical = april_tag.calculate_velocity(pose)
                april_tag.publish_velocity(forward, lateral, vertical)

                p = pose.pose.position
                rospy.loginfo_throttle(0.5,
                    "tag xyz=[%.3f, %.3f, %.3f], vel(f,l,v)=[%.3f, %.3f, %.3f]",
                    p.x, p.y, p.z, forward, lateral, vertical)
        rate.sleep()
