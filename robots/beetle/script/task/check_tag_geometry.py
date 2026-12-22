#!/usr/bin/env python3
"""Ground check of the AprilTag docking geometry (no flight commands are sent).

Place the leader (tag) and follower (camera) on the ground with a known
connector gap, run tag detection, then:

  rosrun beetle check_tag_geometry.py
  rosrun beetle check_tag_geometry.py _config:=/path/to/Dockingconfig_forapriltag.yaml

It uses the same transform chain as assembly_alignment_forapriltag.py
(fc_lc = fc_cam * cam_tag * lc_tag^-1) and prints, about twice a second:
  - the raw tag position in the camera optical frame (distance check)
  - gap / y / z of the follower connector seen from the leader connector
  - the relative roll / pitch / yaw
Compare gap with a tape measurement and y, z, rpy with ~0.
"""
import math
import os
import threading

import numpy as np
import rospkg
import rospy
import tf.transformations as tft
import yaml
from apriltag_ros.msg import AprilTagDetectionArray


def matrix(xyz, rpy):
    m = tft.euler_matrix(*rpy)
    m[:3, 3] = xyz
    return m


class TagGeometryCheck:
    def __init__(self):
        default = os.path.join(rospkg.RosPack().get_path('beetle'), 'config', 'Dockingconfig_forapriltag.yaml')
        path = rospy.get_param('~config', default)
        with open(path) as f:
            tag = yaml.safe_load(f)['docking']['tag']
        self.tag_id = rospy.get_param('~tag_id', tag.get('id', 0))
        self.direction = float(rospy.get_param('~attach_dir', 1.0))
        self.fc_cam = matrix(tag['camera_xyz'], tag['camera_rpy'])
        self.lc_tag = matrix(tag['tag_xyz'], tag['tag_rpy'])
        rospy.loginfo('config: %s', path)
        rospy.loginfo('camera_xyz=%s camera_rpy=%s', tag['camera_xyz'], tag['camera_rpy'])
        rospy.loginfo('tag_xyz=%s tag_rpy=%s', tag['tag_xyz'], tag['tag_rpy'])

        self.lock = threading.Lock()
        self.cam_tag = None
        self.stamp = None
        self.count = 0
        rospy.Subscriber('/tag_detections', AprilTagDetectionArray, self.callback, queue_size=1)

    def callback(self, msg):
        for detection in msg.detections:
            if self.tag_id in detection.id:
                p, q = detection.pose.pose.pose.position, detection.pose.pose.pose.orientation
                m = tft.quaternion_matrix([q.x, q.y, q.z, q.w])
                m[:3, 3] = [p.x, p.y, p.z]
                with self.lock:
                    self.cam_tag, self.stamp = m, rospy.Time.now()
                    self.count += 1
                return

    def report(self, _event):
        with self.lock:
            cam_tag, stamp, count = self.cam_tag, self.stamp, self.count
            self.count = 0
        if cam_tag is None or (rospy.Time.now() - stamp).to_sec() > 0.5:
            rospy.logwarn('tag %d not detected (check /tag_detections_image)', self.tag_id)
            return
        lc_fc = np.linalg.inv(self.fc_cam @ cam_tag @ np.linalg.inv(self.lc_tag))
        p = lc_fc[:3, 3].copy()
        p[0] *= self.direction
        rpy = np.degrees(tft.euler_from_matrix(lc_fc))
        c = cam_tag[:3, 3]
        rospy.loginfo('camera->tag xyz=[%+.3f %+.3f %+.3f] dist=%.3f m | gap=%+.3f y=%+.3f z=%+.3f m | '
                      'rpy=[%+.1f %+.1f %+.1f] deg | %d det/s',
                      c[0], c[1], c[2], np.linalg.norm(c), p[0], p[1], p[2], rpy[0], rpy[1], rpy[2], count*2)


if __name__ == '__main__':
    rospy.init_node('check_tag_geometry')
    node = TagGeometryCheck()
    rospy.Timer(rospy.Duration(0.5), node.report)
    rospy.spin()
