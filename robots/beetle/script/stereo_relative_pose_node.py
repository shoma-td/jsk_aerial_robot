#!/usr/bin/env python3
"""Live relative pose of the follower from the two side cameras and the landmark map (stage 2).

    roslaunch beetle stereo_relative_pose.launch map:=~/bags/stereo_map.npz

Publishes (only when both cameras are localized and the jump check passes)
  ~relative_pose   geometry_msgs/PoseStamped  T_fc1_fc2 (follower fc in <leader>/fc)
  ~connector_pose  geometry_msgs/PoseStamped  T_lc_fcon (what DockingMotion.snapshot() uses)
  TF               <leader>/fc -> <follower>/fc_stereo        (if ~publish_tf)
always
  ~status          std_msgs/String  JSON: status, per-camera status / inliers, gap
  ~landmarks       sensor_msgs/PointCloud2  map in the current leader camera frame
  ~matches         sensor_msgs/Image  PnP inliers on both images (if ~debug_image)
  ~error           geometry_msgs/Vector3Stamped  x: translation err [mm], y: rotation err [deg],
                   z: true gap [m]  (only with ~evaluate: ground truth, for logging only)
"""
import collections
import json
from pathlib import Path
import os
import sys

import cv2
import numpy as np
import rospy
import tf2_ros
import yaml
from geometry_msgs.msg import TransformStamped, Vector3Stamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image, PointCloud2
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Header, String

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG / 'script'))
from beetle.stereo.frame_sync import RosStereoSync, sync_config                 # noqa: E402
from beetle.stereo.ground_truth import relative_fc_pose                         # noqa: E402
from beetle.stereo.landmark_map import LandmarkMap                              # noqa: E402
from beetle.stereo.relative_pose import RelativePoseEstimator, snapshot_values  # noqa: E402
from beetle.stereo.rig import StereoRig, connector_pose, inv, transform_error   # noqa: E402
from beetle.stereo.ros_utils import make_cloud, make_image, make_pose, pose_msg_to_T  # noqa: E402


class GroundTruthBuffer(object):
    """Recent /<robot>/ground_truth poses, for evaluation logging only."""

    def __init__(self, topic, size=300):
        self.buf = collections.deque(maxlen=size)
        self.sub = rospy.Subscriber(topic, Odometry, self.cb, queue_size=50)

    def cb(self, msg):
        self.buf.append((msg.header.stamp.to_sec(), pose_msg_to_T(msg.pose.pose)))

    def at(self, stamp, tol=0.02):
        if not self.buf:
            return None
        t, T = min(self.buf, key=lambda x: abs(x[0] - stamp))
        return T if abs(t - stamp) <= tol else None


def debug_image(pair, rp):
    imgs = []
    for img, cp in ((pair.image1, rp.cam1), (pair.image2, rp.cam2)):
        img = img.copy()
        color = (0, 255, 0) if cp.status == 'tracked' else (0, 200, 255)
        for u, v in cp.uv:
            cv2.circle(img, (int(round(u)), int(round(v))), 2, color, -1)
        cv2.putText(img, '%s %d' % (cp.status, cp.n_inliers), (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color if cp.ok else (0, 0, 255), 2)
        imgs.append(img)
    return np.hstack(imgs)


def main():
    rospy.init_node('stereo_relative_pose')
    config = rospy.get_param('~config', str(PKG / 'config' / 'StereoCamera.yaml'))
    map_path = os.path.expanduser(rospy.get_param('~map', '~/bags/stereo_map.npz'))
    max_rate = float(rospy.get_param('~max_rate', 10.0))
    publish_tf = bool(rospy.get_param('~publish_tf', True))
    want_debug = bool(rospy.get_param('~debug_image', True))
    evaluate = bool(rospy.get_param('~evaluate', False))

    with open(config) as f:
        cfg = yaml.safe_load(f)['stereo']
    leader, follower = cfg.get('leader', 'beetle1'), cfg.get('follower', 'beetle2')
    direction = float(cfg.get('direction', 1))
    cam_frame = '%s/%s' % (leader, cfg.get('frames', {}).get('camera_optical',
                                                             'side_camera_optical_frame'))
    lm = LandmarkMap.load(map_path)
    rospy.loginfo('stereo_relative_pose: %d landmarks from %s (created %s)',
                  len(lm), map_path, lm.meta.get('created'))

    sync = RosStereoSync((leader, follower), sync_config(cfg))
    rig = StereoRig.from_config(cfg).with_cameras(sync.cam1, sync.cam2)
    est = RelativePoseEstimator(lm, rig, cfg)

    pub_rel = rospy.Publisher('~relative_pose', PoseStamped, queue_size=1)
    pub_con = rospy.Publisher('~connector_pose', PoseStamped, queue_size=1)
    pub_status = rospy.Publisher('~status', String, queue_size=1)
    pub_lm = rospy.Publisher('~landmarks', PointCloud2, queue_size=1)
    pub_img = rospy.Publisher('~matches', Image, queue_size=1) if want_debug else None
    pub_err = rospy.Publisher('~error', Vector3Stamped, queue_size=1) if evaluate else None
    tfb = tf2_ros.TransformBroadcaster() if publish_tf else None
    gt = None
    if evaluate:
        topic = cfg.get('ground_truth', {}).get('odom_topic', '/{robot}/ground_truth')
        gt = [GroundTruthBuffer(topic.format(robot=r)) for r in (leader, follower)]
        rospy.logwarn('stereo_relative_pose: ~evaluate=true, ground truth is used for LOGGING only')

    rate = rospy.Rate(max_rate)
    while not rospy.is_shutdown():
        pair = sync.get_latest(timeout=1.0)
        if pair is None:
            rospy.logwarn_throttle(5.0, 'stereo_relative_pose: no synchronized pair (%s)' % sync.stats())
            continue
        rp = est.estimate(pair)
        stamp = rospy.Time.from_sec(pair.t1)
        status = {'status': rp.status, 'cam1': rp.cam1.status, 'cam2': rp.cam2.status,
                  'inliers': [rp.cam1.n_inliers, rp.cam2.n_inliers]}
        if rp.ok:
            p, _, r = rp.snapshot()
            status.update(gap=[round(float(v), 4) for v in p],
                          rpy_deg=[round(float(np.degrees(v)), 2) for v in r])
            fc_header = Header(stamp=stamp, frame_id=leader + '/fc')
            pub_rel.publish(make_pose(fc_header, rp.T_fc1_fc2))
            pub_con.publish(make_pose(Header(stamp=stamp, frame_id=leader + '/connector'),
                                      rp.T_lc_fcon))
            if tfb is not None:
                msg = TransformStamped(header=fc_header, child_frame_id=follower + '/fc_stereo')
                ps = make_pose(fc_header, rp.T_fc1_fc2).pose
                msg.transform.translation.x = ps.position.x
                msg.transform.translation.y = ps.position.y
                msg.transform.translation.z = ps.position.z
                msg.transform.rotation = ps.orientation
                tfb.sendTransform(msg)
            if gt is not None:
                T1, T2 = gt[0].at(pair.t1), gt[1].at(pair.t1)
                if T1 is not None and T2 is not None:
                    T_gt = relative_fc_pose(T1, T2)
                    et, er = transform_error(rp.T_fc1_fc2, T_gt)
                    gap = snapshot_values(connector_pose(cfg, T_gt), direction)[0][0]
                    v = Vector3Stamped(header=fc_header)
                    v.vector.x, v.vector.y, v.vector.z = et * 1e3, er, gap
                    pub_err.publish(v)
                    status['gt_error'] = [round(et * 1e3, 1), round(er, 2)]
        pub_status.publish(String(json.dumps(status)))
        if rp.cam1.ok and pub_lm.get_num_connections() > 0:
            lmc = lm.transformed(inv(rp.cam1.T_map_cam))
            pub_lm.publish(make_cloud(Header(stamp=stamp, frame_id=cam_frame), lmc.X, lmc.color))
        if pub_img is not None and pub_img.get_num_connections() > 0:
            pub_img.publish(make_image(Header(stamp=stamp, frame_id=cam_frame), debug_image(pair, rp)))
        rospy.loginfo_throttle(1.0, 'stereo_relative_pose: %s' % json.dumps(status))
        try:
            rate.sleep()
        except rospy.ROSTimeMovedBackwardsException:
            est.reset()
            rospy.logwarn('stereo_relative_pose: ROS time moved backwards, tracking reset')
        except rospy.ROSInterruptException:
            break


if __name__ == '__main__':
    main()
