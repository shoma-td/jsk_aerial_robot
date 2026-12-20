#!/usr/bin/env python3
"""Unit tests for beetle.stereo.features (no ROS, no Gazebo, no bag needed).

The end-to-end tests make the second image by warping the poster texture with
the homography of a plane seen from two known camera poses, so the true
correspondence of every pixel is known.
"""
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG / 'script'))
from beetle.stereo.camera_model import CameraModel                  # noqa: E402
from beetle.stereo.features import (StereoMatcher, docked_disparity_range,  # noqa: E402
                                    fundamental_from_essential, is_side_by_side,
                                    match_descriptors, sampson_distance)
from beetle.stereo.rig import StereoRig, inv, make_transform         # noqa: E402

POSTER = PKG / 'models' / 'poster_wall' / 'materials' / 'textures' / 'poster.jpg'
W, H, HFOV = 640, 480, 1.3962634
BASELINE = 0.52
WALL_Z = 1.75                      # wall distance from cam1 [m], as in the Gazebo world


def make_rig(T_c1_c2):
    """Rig whose fc frames are the optical frames, so T_fc1_fc2 = T_c1_c2."""
    cam = CameraModel.from_hfov(W, H, HFOV)
    return StereoRig(cam, cam, np.eye(4), np.eye(4), T_c1_c2)


def docked_rig():
    return make_rig(make_transform((BASELINE, 0.0, 0.0)))


def separated_rig():
    """Follower 0.6 m to the side, 0.25 m higher (y is down), pitched 5 deg, yawed 8 deg."""
    return make_rig(make_transform((0.6, -0.25, 0.05), np.deg2rad((5.0, 8.0, 0.0))))


def project_pair(rig, n=200, seed=0):
    """Random 3D points visible in both cameras -> undistorted pixels q1, q2."""
    rng = np.random.default_rng(seed)
    X1 = np.column_stack([rng.uniform(-1.0, 1.0, 4 * n), rng.uniform(-0.7, 0.7, 4 * n),
                          rng.uniform(1.0, 4.0, 4 * n)])
    X2 = (inv(rig.T_c1_c2) @ np.column_stack([X1, np.ones(len(X1))]).T).T[:, :3]
    uv1, uv2 = rig.cam1.project(X1), rig.cam2.project(X2)
    ok = rig.cam1.in_image(uv1) & rig.cam2.in_image(uv2)
    return uv1[ok][:n], uv2[ok][:n]


def plane_homography(rig, depth):
    """Pixel homography of the plane z = depth (in cam1), uv2_h ~ H uv1_h.

    X_c2 = R X_c1 + t and n^T X_c1 = depth with n = (0, 0, 1)
    =>  X_c2 = (R + t n^T / depth) X_c1.
    """
    n = np.array([0.0, 0.0, 1.0])
    Hn = rig.R + np.outer(rig.t, n) / depth
    return rig.cam2.K @ Hn @ np.linalg.inv(rig.cam1.K)


def apply_h(Hm, uv):
    p = np.column_stack([uv, np.ones(len(uv))]) @ Hm.T
    return p[:, :2] / p[:, 2:]


class SampsonTest(unittest.TestCase):

    def check_true_points_pass(self, rig):
        q1, q2 = project_pair(rig)
        self.assertGreater(len(q1), 100)
        F = fundamental_from_essential(rig.E, rig.cam1, rig.cam2)
        self.assertLess(np.max(sampson_distance(F, q1, q2)), 1e-6)

    def test_docked_true_points(self):
        self.check_true_points_pass(docked_rig())

    def test_separated_true_points(self):
        # height offset + tilt: the epipolar check itself has no docked assumption
        self.check_true_points_pass(separated_rig())

    def test_vertical_offset_docked(self):
        # horizontal epipolar lines: a vertical offset d gives d / sqrt(2)
        rig = docked_rig()
        q1, q2 = project_pair(rig)
        F = fundamental_from_essential(rig.E, rig.cam1, rig.cam2)
        d = sampson_distance(F, q1, q2 + [0.0, 2.0])
        np.testing.assert_allclose(d, 2.0 / np.sqrt(2.0), rtol=1e-6)

    def test_horizontal_offset_is_invisible_when_docked(self):
        # sliding along the epipolar line cannot be detected by this check
        rig = docked_rig()
        q1, q2 = project_pair(rig)
        F = fundamental_from_essential(rig.E, rig.cam1, rig.cam2)
        self.assertLess(np.max(sampson_distance(F, q1, q2 + [5.0, 0.0])), 1e-6)

    def test_wrong_pose_is_detected(self):
        # points from the separated pose do not fit the docked E
        q1, q2 = project_pair(separated_rig())
        rig = docked_rig()
        F = fundamental_from_essential(rig.E, rig.cam1, rig.cam2)
        self.assertGreater(np.median(sampson_distance(F, q1, q2)), 5.0)

    def test_empty(self):
        self.assertEqual(sampson_distance(np.eye(3), np.zeros((0, 2)), np.zeros((0, 2))).shape, (0,))


class DisparityTest(unittest.TestCase):

    def test_docked_range(self):
        rig = docked_rig()
        lo, hi = docked_disparity_range(rig, (0.5, 10.0))
        f = rig.cam1.fx
        self.assertAlmostEqual(lo, f * BASELINE / 10.0)
        self.assertAlmostEqual(hi, f * BASELINE / 0.5)
        self.assertAlmostEqual(f * BASELINE / WALL_Z, 113.3, places=0)

    def test_refused_after_separation(self):
        self.assertTrue(is_side_by_side(docked_rig()))
        self.assertFalse(is_side_by_side(separated_rig()))
        with self.assertRaises(ValueError):
            docked_disparity_range(separated_rig(), (0.5, 10.0))


class MatchDescriptorsTest(unittest.TestCase):

    def test_ratio_and_mutual(self):
        e = np.eye(4, dtype=np.float32) * 10.0
        d1 = np.array([e[0], e[1], e[2]], np.float32)
        # d1[0] -> unique close partner d2[0]
        # d1[1] -> d2[1] and d2[2] equally close: ambiguous, rejected by the ratio test
        # d1[2] -> d2[3], far but much closer than anything else: accepted
        d2 = np.array([e[0] + 0.1,
                       e[1] + [0.5, 0, 0, 0], e[1] + [0, 0, 0, 0.5],
                       e[2] + [0, 0, 0, 3.0],
                       ], np.float32)
        i1, i2, _ = match_descriptors(d1, d2, ratio=0.75, mutual=True)
        self.assertEqual(i1.tolist(), [0, 2])
        self.assertEqual(i2.tolist(), [0, 3])

    def test_mutual_rejects_one_sided(self):
        d1 = np.array([[0, 0], [10, 0]], np.float32)
        d2 = np.array([[1, 0], [0.2, 0], [30, 0]], np.float32)
        # d1[1] -> best d2[0] (dist 9) vs d2[1] (9.8): ratio passes at 0.95,
        # but d2[0]'s best is d1[0] -> not mutual
        i1, _, _ = match_descriptors(d1, d2, ratio=0.95, mutual=False)
        self.assertIn(1, i1.tolist())
        i1, _, _ = match_descriptors(d1, d2, ratio=0.95, mutual=True)
        self.assertNotIn(1, i1.tolist())

    def test_empty_and_single(self):
        d = np.ones((3, 128), np.float32)
        self.assertEqual(len(match_descriptors(d, np.zeros((0, 128), np.float32))[0]), 0)
        i1, i2, _ = match_descriptors(d[:1], d[:1] + 1)      # one candidate: no ratio test
        self.assertEqual((i1.tolist(), i2.tolist()), ([0], [0]))


@unittest.skipUnless(POSTER.exists(), 'poster texture not found')
class PosterEndToEndTest(unittest.TestCase):
    """cam1 sees the poster filling the view at z = WALL_Z; cam2 is a warped copy."""

    @classmethod
    def setUpClass(cls):
        cls.img1 = cv2.resize(cv2.imread(str(POSTER)), (W, H), interpolation=cv2.INTER_AREA)
        cls.matcher = StereoMatcher()

    def run_case(self, rig, docked):
        Hm = plane_homography(rig, WALL_Z)
        img2 = cv2.warpPerspective(self.img1, Hm, (W, H), flags=cv2.INTER_LINEAR)
        drange = docked_disparity_range(rig, (0.3, 10.0)) if docked else None
        m = self.matcher.match(self.img1, img2, rig.cam1, rig.cam2, rig.E, drange)
        good = m.inliers()
        # ground truth: every inlier must be the correct pixel
        err = np.linalg.norm(apply_h(Hm, good.uv1) - good.uv2, axis=1)
        return m, good, err

    def test_docked(self):
        rig = docked_rig()
        m, good, err = self.run_case(rig, docked=True)
        self.assertGreater(len(good), 300)
        self.assertLess(np.percentile(err, 99), 2.0)
        self.assertLess(np.median(good.sampson_px), 0.3)
        self.assertAlmostEqual(np.median(good.disparity), rig.cam1.fx * BASELINE / WALL_Z, delta=1.0)
        self.assertLess(np.median(np.abs(good.uv1[:, 1] - good.uv2[:, 1])), 0.3)

    def test_separated_with_known_E(self):
        # tilted epipolar lines; the same code works without the disparity check
        rig = separated_rig()
        m, good, err = self.run_case(rig, docked=False)
        self.assertGreater(len(good), 200)
        self.assertLess(np.percentile(err, 99), 2.0)

    def test_rejects_with_wrong_E(self):
        # the docked E applied to separated images keeps (almost) nothing
        sep, dock = separated_rig(), docked_rig()
        img2 = cv2.warpPerspective(self.img1, plane_homography(sep, WALL_Z), (W, H))
        m = self.matcher.match(self.img1, img2, dock.cam1, dock.cam2, dock.E)
        self.assertLess(np.sum(m.inlier), 0.1 * len(m))

    def test_select_keeps_rows_aligned(self):
        rig = docked_rig()
        m, good, _ = self.run_case(rig, docked=True)
        k = np.flatnonzero(m.inlier)[:5]
        sub = m.select(k)
        np.testing.assert_array_equal(sub.uv1, m.uv1[k])
        np.testing.assert_array_equal(sub.desc2, m.desc2[k])
        self.assertEqual(sub.n_kp, m.n_kp)


if __name__ == '__main__':
    unittest.main()
