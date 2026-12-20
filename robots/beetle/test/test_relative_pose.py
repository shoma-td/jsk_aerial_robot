#!/usr/bin/env python3
"""Unit tests for beetle.stereo.relative_pose (stage 2). No ROS / Gazebo / bag needed.

The map is built from synthetic docked pairs (test_landmark_map helpers). Then
the follower separates: it moves sideways, climbs and yaws, while the leader
keeps drifting. Every image is rendered with the plane homography, so the true
relative pose of every pair is known.
"""
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'script'))
sys.path.insert(0, str(HERE))
from test_features import H, POSTER, W, docked_rig                                # noqa: E402
from test_landmark_map import drift, make_pairs, render                           # noqa: E402
from beetle.stereo.frame_sync import StereoPair                                   # noqa: E402
from beetle.stereo.landmark_map import StereoMapper                               # noqa: E402
from beetle.stereo.relative_pose import (MapLocalizer, RelativePoseEstimator,     # noqa: E402
                                         snapshot_values)
from beetle.stereo.rig import (StereoRig, connector_pose, inv, make_transform,    # noqa: E402
                               transform_error)

CFG = {   # same values as config/StereoCamera.yaml (kept here so the test is self-contained)
    'leader': 'beetle1', 'follower': 'beetle2', 'direction': 1,
    'extrinsics': {
        'root_to_fc': {'xyz': [0.0, 0.0, 0.06747]},
        'fc_to_camera_link': {'xyz': [0.0, 0.24, 0.13853], 'rpy': [0.0, 0.0, 1.570796]},
        'camera_link_to_optical': {'rpy': [-1.570796, 0.0, -1.570796]},
    },
    'docking': {'leader_connector': {'xyz': [0.26, 0.0, 0.0]},
                'follower_connector': {'xyz': [-0.26, 0.0, 0.0]}},
}


def separation(k):
    """True T_c1_c2 at step k: sideways, up (y is down in the optical frame), yaw back."""
    return docked_rig().T_c1_c2 @ make_transform(
        (0.03 * k, -0.01 * k, 0.01 * k), np.deg2rad((0.4 * k, -1.0 * k, 0.3 * k)))


def separated_pair(img_ref, rig, k, t):
    T1 = drift(5 + k)
    T2 = T1 @ separation(k)
    return StereoPair(index=k, t1=t, t2=t, image1=render(img_ref, rig.cam1.K, T1),
                      image2=render(img_ref, rig.cam2.K, T2), cam1=rig.cam1, cam2=rig.cam2)


class ConnectorTest(unittest.TestCase):

    def test_docked_is_identity(self):
        rig = StereoRig.from_config(CFG)
        np.testing.assert_allclose(connector_pose(CFG, rig.T_fc1_fc2), np.eye(4), atol=1e-12)
        p, q, r = snapshot_values(connector_pose(CFG, rig.T_fc1_fc2))
        np.testing.assert_allclose(p, 0, atol=1e-12)
        np.testing.assert_allclose(r, 0, atol=1e-12)
        self.assertIsNot(p, q)

    def test_gap_and_direction(self):
        rig = StereoRig.from_config(CFG)
        T = make_transform((0.10, 0.0, 0.02)) @ rig.T_fc1_fc2   # follower 10 cm further, 2 cm up
        p, _, _ = snapshot_values(connector_pose(CFG, T), direction=1)
        np.testing.assert_allclose(p, [0.10, 0.0, 0.02], atol=1e-12)
        p, _, _ = snapshot_values(connector_pose(CFG, T), direction=-1)
        self.assertAlmostEqual(p[0], -0.10)

    def test_yaw(self):
        rig = StereoRig.from_config(CFG)
        T = rig.T_fc1_fc2 @ make_transform(rpy=(0.0, 0.0, np.deg2rad(5.0)))
        _, _, r = snapshot_values(connector_pose(CFG, T))
        self.assertAlmostEqual(np.degrees(r[2]), 5.0, places=6)


@unittest.skipUnless(POSTER.exists(), 'poster texture not found')
class RelativePoseTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.rig = docked_rig()
        cls.img_ref = cv2.resize(cv2.imread(str(POSTER)), (W, H), interpolation=cv2.INTER_AREA)
        mapper = StereoMapper(cls.rig)
        for pair in make_pairs(5, cls.rig, cls.img_ref):
            mapper.add_pair(pair)
        cls.lm = mapper.result(min_obs=2)

    def test_separation_sequence(self):
        est = RelativePoseEstimator(self.lm, self.rig)
        statuses = []
        for k in range(13):
            rp = est.estimate(separated_pair(self.img_ref, self.rig, k, 200.0 + 0.1 * k))
            statuses.append((rp.cam1.status, rp.cam2.status))
            self.assertEqual(rp.status, 'ok', 'step %d: %s' % (k, rp.status))
            dt, dr = transform_error(rp.T_c1_c2, separation(k))
            self.assertLess(dt, 0.005, 'step %d translation %.4f m' % (k, dt))
            self.assertLess(dr, 0.3, 'step %d rotation %.3f deg' % (k, dr))
            self.assertLess(rp.cam2.reproj_rms_px, 1.0)
        self.assertEqual(statuses[0], ('global', 'global'))
        self.assertTrue(all(s == ('tracked', 'tracked') for s in statuses[1:]), statuses)

    def test_bad_prediction_falls_back_to_global(self):
        loc = MapLocalizer(self.lm)
        pair = separated_pair(self.img_ref, self.rig, 6, 0.0)
        T_true = drift(11) @ separation(6)
        T_bad = T_true @ make_transform((0.5, 0.0, 0.0))
        cp = loc.localize(pair.image2, self.rig.cam2, T_bad)
        self.assertEqual(cp.status, 'global')
        self.assertLess(transform_error(cp.T_map_cam, T_true)[0], 0.005)

    def test_inlier_drop_triggers_global(self):
        # prediction slightly off so guided matching still returns a pose, but
        # with far fewer inliers than the previous frame: global must be tried
        loc = MapLocalizer(self.lm)
        pair = separated_pair(self.img_ref, self.rig, 6, 0.0)
        T_true = drift(11) @ separation(6)
        T_off = T_true @ make_transform((0.05, 0.0, 0.0))
        cp = loc.localize(pair.image2, self.rig.cam2, T_off, prev_inliers=100000)
        self.assertLess(transform_error(cp.T_map_cam, T_true)[0], 0.005)

    def test_lost_on_blank_image(self):
        est = RelativePoseEstimator(self.lm, self.rig)
        blank = np.zeros((H, W, 3), np.uint8)
        good = separated_pair(self.img_ref, self.rig, 0, 0.0)
        pair = StereoPair(0, 0.0, 0.0, good.image1, blank, self.rig.cam1, self.rig.cam2)
        rp = est.estimate(pair)
        self.assertEqual(rp.status, 'lost2')
        self.assertTrue(rp.cam1.ok)
        with self.assertRaises(ValueError):
            rp.snapshot()

    def test_jump_rejected_then_recovers(self):
        est = RelativePoseEstimator(self.lm, self.rig)
        self.assertEqual(est.estimate(separated_pair(self.img_ref, self.rig, 0, 10.0)).status, 'ok')
        # 0.1 s later the relative pose is 0.3 m away: physically impossible -> 'jump'
        rp = est.estimate(separated_pair(self.img_ref, self.rig, 10, 10.1))
        self.assertEqual(rp.status, 'jump')
        # after max_gap_s the jump check no longer applies
        rp = est.estimate(separated_pair(self.img_ref, self.rig, 10, 11.5))
        self.assertEqual(rp.status, 'ok')


if __name__ == '__main__':
    unittest.main()
