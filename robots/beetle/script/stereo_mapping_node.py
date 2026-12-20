#!/usr/bin/env python3
"""Build the landmark map live from the docked stereo pair (stage 1-5).

    roslaunch beetle stereo_mapping.launch          (after docking, while hovering)

For each synchronized pair: match -> triangulate -> localize the leader camera
against the map (PnP) -> fuse. After ~num_pairs accepted pairs the map is
saved to ~output and frozen; the node then keeps localizing the leader and
publishing, so the map can be checked in rviz (it should stay on the wall).

Publishes (frame: <leader>/<frames.camera_optical>, i.e. the CURRENT leader camera)
  ~landmarks  sensor_msgs/PointCloud2  map landmarks (n_obs >= min_obs), RGB
  ~points     sensor_msgs/PointCloud2  points triangulated from the current pair
  ~matches    sensor_msgs/Image        inlier matches of the current pair (if ~debug_image)
"""
import os
from pathlib import Path
import sys

import numpy as np
import rospy
import yaml
from sensor_msgs.msg import Image, PointCloud2, PointField
from std_msgs.msg import Header

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG / 'script'))
from beetle.stereo.camera_model import CameraModel                       # noqa: E402
from beetle.stereo.features import StereoMatcher, draw_matches, features_config  # noqa: E402
from beetle.stereo.frame_sync import RosStereoSync, sync_config          # noqa: E402
from beetle.stereo.landmark_map import StereoMapper, map_config          # noqa: E402
from beetle.stereo.rig import StereoRig, inv                             # noqa: E402
from beetle.stereo.triangulation import triangulation_config             # noqa: E402


def make_cloud(header, X, color=None):
    """PointCloud2 (x, y, z[, rgb]) from (N, 3) points and optional (N, 3) BGR uint8."""
    X = np.asarray(X, np.float32).reshape(-1, 3)
    fields = [PointField('x', 0, PointField.FLOAT32, 1),
              PointField('y', 4, PointField.FLOAT32, 1),
              PointField('z', 8, PointField.FLOAT32, 1)]
    if color is None:
        data, step = X, 12
    else:
        c = np.asarray(color, np.uint32).reshape(-1, 3)
        rgb = (c[:, 2] << 16) | (c[:, 1] << 8) | c[:, 0]          # BGR -> packed RGB
        data = np.zeros(len(X), dtype=[('xyz', np.float32, 3), ('rgb', np.uint32)])
        data['xyz'], data['rgb'] = X, rgb
        fields.append(PointField('rgb', 12, PointField.FLOAT32, 1))
        step = 16
    return PointCloud2(header=header, height=1, width=len(X), fields=fields,
                       is_bigendian=False, point_step=step, row_step=step * len(X),
                       data=data.tobytes(), is_dense=True)


def make_image(header, img):
    return Image(header=header, height=img.shape[0], width=img.shape[1], encoding='bgr8',
                 is_bigendian=0, step=img.shape[1] * 3, data=img.tobytes())


def main():
    rospy.init_node('stereo_mapping')
    config = rospy.get_param('~config', str(PKG / 'config' / 'StereoCamera.yaml'))
    num_pairs = int(rospy.get_param('~num_pairs', 30))
    output = os.path.expanduser(rospy.get_param('~output', '~/.ros/stereo_map.npz'))
    docked = bool(rospy.get_param('~docked', True))
    max_rate = float(rospy.get_param('~max_rate', 5.0))
    debug_image = bool(rospy.get_param('~debug_image', True))

    with open(config) as f:
        cfg = yaml.safe_load(f)['stereo']
    robots = (cfg.get('leader', 'beetle1'), cfg.get('follower', 'beetle2'))
    frame_id = '%s/%s' % (robots[0], cfg.get('frames', {}).get('camera_optical',
                                                               'side_camera_optical_frame'))

    sync = RosStereoSync(robots, sync_config(cfg))
    nominal = cfg.get('intrinsics', {}).get('nominal')
    if nominal:
        ref = CameraModel.from_hfov(nominal['width'], nominal['height'], nominal['hfov'])
        tol = cfg['intrinsics'].get('tolerance_px', 0.5)
        for name, cam in zip(robots, (sync.cam1, sync.cam2)):
            ok, diff = cam.check_against(ref, tol)
            if not ok:
                rospy.logwarn('%s camera_info differs from nominal by %.2f px', name, diff)
    rig = StereoRig.from_config(cfg).with_cameras(sync.cam1, sync.cam2)
    mparams = map_config(cfg)
    mapper = StereoMapper(rig, StereoMatcher(features_config(cfg)),
                          triangulation_config(cfg), mparams)
    rospy.loginfo('stereo_mapping: %s\n  -> %s after %d pairs', rig, output, num_pairs)

    pub_lm = rospy.Publisher('~landmarks', PointCloud2, queue_size=1)
    pub_pts = rospy.Publisher('~points', PointCloud2, queue_size=1)
    pub_img = rospy.Publisher('~matches', Image, queue_size=1) if debug_image else None
    state = {'saved': False}

    def save():
        if mapper.n_pairs == 0:
            rospy.logwarn('stereo_mapping: no pair accepted, nothing saved')
            return
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        lm = mapper.result()
        lm.save(output)
        state['saved'] = True
        rospy.loginfo('stereo_mapping: saved %d landmarks (%d before min_obs=%d) from %d pairs to %s',
                      len(lm), lm.meta['n_before_filter'], lm.meta['min_obs'],
                      mapper.n_pairs, output)

    rospy.on_shutdown(lambda: None if state['saved'] else save())

    rate = rospy.Rate(max_rate)
    while not rospy.is_shutdown():
        pair = sync.get_latest(timeout=1.0)
        if pair is None:
            rospy.logwarn_throttle(5.0, 'stereo_mapping: no synchronized pair (%s)' % sync.stats())
            continue
        frozen = state['saved']
        info = mapper.add_pair(pair, docked=docked, update=not frozen)
        header = Header(stamp=rospy.Time.from_sec(pair.t1), frame_id=frame_id)
        good = info['good']

        pub_pts.publish(make_cloud(header, good.X))
        if info['T_map_c1'] is not None:
            lm = mapper.map.filtered(mparams['min_obs']).transformed(inv(info['T_map_c1']))
            pub_lm.publish(make_cloud(header, lm.X, lm.color))
        if pub_img is not None and pub_img.get_num_connections() > 0 and good.matches is not None:
            pub_img.publish(make_image(header, draw_matches(pair.image1, pair.image2,
                                                            good.matches, show_rejected=False)))

        rospy.loginfo('pair %d %s%s: good %d, map-matched %d, pnp %d, fused %d, added %d, map %d',
                      pair.index, info['status'], ' (frozen)' if frozen else '', info['n_good'],
                      info['n_matched_map'], info['n_pnp_inliers'], info['n_fused'],
                      info['n_added'], len(mapper.map))
        if not frozen and mapper.n_pairs >= num_pairs:
            save()
        try:
            rate.sleep()
        except rospy.ROSTimeMovedBackwardsException:
            # Gazebo reset / looping bag: keep the map, just continue
            rospy.logwarn('stereo_mapping: ROS time moved backwards')
        except rospy.ROSInterruptException:
            break                                   # Ctrl-C (map is saved by on_shutdown)


if __name__ == '__main__':
    main()
