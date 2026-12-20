#!/usr/bin/env python3
"""Unit tests for beetle.stereo.landmark_map (no ROS / Gazebo / bag needed).

A docked rig hovers in front of the synthetic poster wall and drifts a little
between pairs (like the real hover). Every image is rendered from the poster
with the plane homography, so the true pose of every pair is known.
"""
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'script'))
sys.path.insert(0, str(HERE))
from test_features import H, POSTER, W, WALL_Z, docked_rig                 # noqa: E402
from beetle.stereo.frame_sync import StereoPair                            # noqa: E402
from beetle.stereo.landmark_map import LandmarkMap, StereoMapper           # noqa: E402
from beetle.stereo.rig import inv, make_transform, transform_error         # noqa: E402


def render(img_ref, K, T_map_cam, depth=WALL_Z):
    """View of the plane z = depth (map frame) whose map-camera image is img_ref."""
    T = inv(T_map_cam)                         # X_cam = R X_map + t
    n = np.array([0.0, 0.0, 1.0])
    Hm = K @ (T[:3, :3] + np.outer(T[:3, 3], n) / depth) @ np.linalg.inv(K)
    return cv2.warpPerspective(img_ref, Hm, (W, H))


def drift(k):
    """True T_map_c1 of pair k: a few mm / tenths of a degree per pair."""
    return make_transform((0.008 * k, -0.004 * k, 0.006 * k),
                          np.deg2rad((0.2 * k, 0.3 * k, -0.15 * k)))


def make_pairs(n, rig, img_ref):
    pairs = []
    for k in range(n):
        T1 = drift(k)
        T2 = T1 @ rig.T_c1_c2
        pairs.append(StereoPair(index=k, t1=100.0 + k / 30.0, t2=100.0 + k / 30.0,
                                image1=render(img_ref, rig.cam1.K, T1),
                                image2=render(img_ref, rig.cam2.K, T2),
                                cam1=rig.cam1, cam2=rig.cam2))
    return pairs


class LandmarkMapIOTest(unittest.TestCase):

    def test_roundtrip_and_filter(self):
        rng = np.random.default_rng(0)
        lm = LandmarkMap(rng.normal(size=(5, 3)), rng.random((5, 128)).astype(np.float32),
                         np.full(5, 0.01), np.array([1, 3, 5, 2, 3]),
                         rng.integers(0, 255, (5, 3)).astype(np.uint8),
                         {'leader': 'beetle1', 'T_c1_c2': np.eye(4), 'T_w_map': None})
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / 'map.npz')
            lm.save(path)
            back = LandmarkMap.load(path)
        np.testing.assert_array_equal(back.X, lm.X)
        np.testing.assert_array_equal(back.desc, lm.desc)
        np.testing.assert_array_equal(back.n_obs, lm.n_obs)
        np.testing.assert_array_equal(back.meta['T_c1_c2'], np.eye(4))
        self.assertIsNone(back.meta['T_w_map'])
        self.assertEqual(len(lm.filtered(3)), 3)

    def test_transformed(self):
        lm = LandmarkMap.empty()
        lm.append(np.array([[0.0, 0.0, 1.0]]), np.zeros((1, 128)), [0.01], [[0, 0, 0]])
        T = make_transform((1.0, 0.0, 0.0))
        np.testing.assert_allclose(lm.transformed(T).X, [[1.0, 0.0, 1.0]])
        np.testing.assert_allclose(lm.X, [[0.0, 0.0, 1.0]])     # original untouched


@unittest.skipUnless(POSTER.exists(), 'poster texture not found')
class MapperTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.rig = docked_rig()
        img_ref = cv2.resize(cv2.imread(str(POSTER)), (W, H), interpolation=cv2.INTER_AREA)
        cls.pairs = make_pairs(6, cls.rig, img_ref)
        cls.mapper = StereoMapper(cls.rig)
        cls.infos = [cls.mapper.add_pair(p) for p in cls.pairs]

    def test_status(self):
        self.assertEqual([i['status'] for i in self.infos], ['init'] + ['ok'] * 5)
        for i in self.infos[1:]:
            self.assertGreater(i['n_pnp_inliers'], 200)
            self.assertGreater(i['n_fused'], 200)

    def test_leader_pose(self):
        for k, (_, _, T) in enumerate(self.mapper.poses):
            dt, dr = transform_error(T, drift(k))
            self.assertLess(dt, 0.003, 'pair %d translation %.4f m' % (k, dt))
            self.assertLess(dr, 0.1, 'pair %d rotation %.3f deg' % (k, dr))

    def test_landmarks_on_wall(self):
        lm = self.mapper.result(min_obs=3)
        self.assertGreater(len(lm), 300)
        err = lm.X[:, 2] - WALL_Z
        self.assertLess(abs(np.median(err)), 0.002)
        self.assertLess(np.percentile(np.abs(err), 95), 0.006)
        # fusing several observations must not make things worse than one pair
        one = self.mapper.map.select(self.mapper.map.n_obs == 1)
        if len(one) > 20:
            self.assertLessEqual(np.percentile(np.abs(err), 50),
                                 np.percentile(np.abs(one.X[:, 2] - WALL_Z), 50) + 1e-3)
        self.assertEqual(lm.meta['n_pairs'], 6)
        self.assertTrue(np.all(lm.sigma < 0.02))

    def test_frozen_localization(self):
        # update=False: map unchanged, pose still estimated (used after saving)
        n = len(self.mapper.map)
        rig = self.rig
        img_ref = cv2.resize(cv2.imread(str(POSTER)), (W, H), interpolation=cv2.INTER_AREA)
        T_true = drift(8)
        pair = StereoPair(index=99, t1=0.0, t2=0.0,
                          image1=render(img_ref, rig.cam1.K, T_true),
                          image2=render(img_ref, rig.cam2.K, T_true @ rig.T_c1_c2),
                          cam1=rig.cam1, cam2=rig.cam2)
        info = self.mapper.add_pair(pair, update=False)
        self.assertEqual(info['status'], 'ok')
        self.assertEqual(len(self.mapper.map), n)
        dt, dr = transform_error(info['T_map_c1'], T_true)
        self.assertLess(dt, 0.003)
        self.assertLess(dr, 0.1)

    def test_blank_pair_is_lost(self):
        blank = np.zeros((H, W, 3), np.uint8)
        pair = StereoPair(index=100, t1=0.0, t2=0.0, image1=blank, image2=blank,
                          cam1=self.rig.cam1, cam2=self.rig.cam2)
        info = self.mapper.add_pair(pair, update=False)
        self.assertEqual(info['status'], 'lost')


if __name__ == '__main__':
    unittest.main()
