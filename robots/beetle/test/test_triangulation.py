#!/usr/bin/env python3
"""Unit tests for beetle.stereo.triangulation and beetle.stereo.ground_truth.

No ROS / Gazebo / bag needed. Helpers (rigs, synthetic poster images) come
from test_features.py.
"""
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'script'))
sys.path.insert(0, str(HERE))
from test_features import (BASELINE, H, POSTER, W, WALL_Z, docked_rig,       # noqa: E402
                           plane_homography, project_pair, separated_rig)
from beetle.stereo.features import StereoMatcher, docked_disparity_range     # noqa: E402
from beetle.stereo.ground_truth import (GroundTruthTrack, plane_distance,    # noqa: E402
                                        robust_stats, true_depth, DEFAULT_GT)
from beetle.stereo.rig import inv, make_transform                            # noqa: E402
from beetle.stereo.triangulation import (correct_matches, triangulate,       # noqa: E402
                                         triangulate_normalized)


class FakeMatches(object):
    """Minimal stand-in for StereoMatches (triangulate only needs xy1 / xy2)."""

    def __init__(self, xy1, xy2):
        self.xy1, self.xy2 = xy1, xy2

    def select(self, mask):
        return FakeMatches(self.xy1[mask], self.xy2[mask])


def true_points(rig, n=200, seed=0):
    """Random visible points: (X in cam1, xy1, xy2)."""
    uv1, uv2 = project_pair(rig, n, seed)
    xy1, xy2 = rig.cam1.undistort_points(uv1), rig.cam2.undistort_points(uv2)
    X = triangulate_normalized(xy1, xy2, rig.R, rig.t)
    return X, xy1, xy2


class TriangulateTest(unittest.TestCase):

    def check_exact(self, rig):
        uv1, uv2 = project_pair(rig)
        xy1, xy2 = rig.cam1.undistort_points(uv1), rig.cam2.undistort_points(uv2)
        tri = triangulate(FakeMatches(xy1, xy2), rig)
        # re-project: X must land on the original pixels
        uv1r = rig.cam1.project(tri.X)
        X2 = tri.X @ rig.R.T + rig.t
        uv2r = rig.cam2.project(X2)
        self.assertLess(np.max(np.abs(uv1r - uv1)), 1e-6)
        self.assertLess(np.max(np.abs(uv2r - uv2)), 1e-6)
        self.assertTrue(np.all(tri.ok))

    def test_exact_docked(self):
        self.check_exact(docked_rig())

    def test_exact_separated(self):
        self.check_exact(separated_rig())

    def test_noise_matches_sigma(self):
        # 0.5 px noise: observed depth error should be of the order of sigma_depth
        rig = docked_rig()
        rng = np.random.default_rng(1)
        Xs, errs, sig = [], [], []
        for seed in range(5):
            X, xy1, xy2 = true_points(rig, 300, seed)
            n1 = rng.normal(0, 0.5, xy1.shape) / rig.cam1.fx
            n2 = rng.normal(0, 0.5, xy2.shape) / rig.cam2.fx
            tri = triangulate(FakeMatches(xy1 + n1, xy2 + n2), rig, {'reproj_px': 10.0})
            errs.append((tri.depth1 - X[:, 2]) / tri.sigma_depth)
            sig.append(tri.sigma_depth)
        z = np.concatenate(errs)
        # sigma_depth is for sigma_px on the disparity; noise in both images gives
        # disparity noise sqrt(2) * 0.5 px, so the normalized std should be ~ sqrt(2)
        self.assertAlmostEqual(np.std(z), np.sqrt(2.0), delta=0.15)

    def test_wall_depth_sigma(self):
        # the number quoted in the plan: ~1.5 cm per pixel of disparity at 1.75 m
        rig = docked_rig()
        xy = np.array([[0.0, 0.0]])
        d = rig.cam1.fx * BASELINE / WALL_Z / rig.cam1.fx
        tri = triangulate(FakeMatches(xy, xy - [d, 0.0]), rig, {'sigma_px': 1.0})
        self.assertAlmostEqual(tri.depth1[0], WALL_Z, places=6)
        self.assertAlmostEqual(tri.sigma_depth[0], WALL_Z ** 2 / (rig.cam1.fx * BASELINE), places=4)
        self.assertAlmostEqual(tri.sigma_depth[0], 0.0154, places=3)

    def test_docked_sigma_everywhere(self):
        # off-axis points too: sigma must equal Z^2 * sigma_px / (f b)
        rig = docked_rig()
        X, xy1, xy2 = true_points(rig, 200)
        tri = triangulate(FakeMatches(xy1, xy2), rig, {'sigma_px': 1.0})
        np.testing.assert_allclose(tri.sigma_depth, X[:, 2] ** 2 / (rig.cam1.fx * BASELINE),
                                   rtol=1e-6)

    def test_checks(self):
        rig = docked_rig()
        xy1 = np.array([[0.0, 0.0],        # good, depth 1.75
                        [0.0, 0.0],        # negative disparity -> behind
                        [0.0, 0.0],        # very far -> tiny parallax / out of range
                        [0.0, 0.0]])       # vertical offset -> reprojection error
        d = BASELINE / WALL_Z
        xy2 = np.array([[-d, 0.0], [+d, 0.0], [-BASELINE / 200.0, 0.0],
                        [-d, 3.0 / rig.cam2.fx]])
        tri = triangulate(FakeMatches(xy1, xy2), rig, {'optimal': False})
        self.assertEqual(tri.ok.tolist(), [True, False, False, False])
        self.assertFalse(tri.ok_cheirality[1])
        self.assertFalse(tri.ok_depth[2])
        self.assertFalse(tri.ok_parallax[2])
        self.assertFalse(tri.ok_reproj[3])
        self.assertEqual(tri.counts()['parallax'], 1)
        self.assertEqual(len(tri.good()), 1)

    def test_optimal_correction_satisfies_epipolar(self):
        rig = separated_rig()
        X, xy1, xy2 = true_points(rig, 100)
        rng = np.random.default_rng(3)
        c1, c2 = correct_matches(rig.E, xy1 + rng.normal(0, 1e-3, xy1.shape),
                                 xy2 + rng.normal(0, 1e-3, xy2.shape))
        h1 = np.column_stack([c1, np.ones(len(c1))])
        h2 = np.column_stack([c2, np.ones(len(c2))])
        self.assertLess(np.max(np.abs(np.sum(h2 * (h1 @ rig.E.T), axis=1))), 1e-9)

    def test_empty(self):
        tri = triangulate(FakeMatches(np.zeros((0, 2)), np.zeros((0, 2))), docked_rig())
        self.assertEqual(len(tri), 0)


def wall_camera(x=0.0, z=1.0):
    """T_w_cam of a side camera at (x, 0.24, z) looking at +y (as on the beetle)."""
    T_w_fc = make_transform((x, 0.0, z - 0.13853))
    T_fc_cam = (make_transform((0.0, 0.24, 0.13853), (0.0, 0.0, np.pi / 2))
                @ make_transform(rpy=(-np.pi / 2, 0.0, -np.pi / 2)))
    return T_w_fc @ T_fc_cam


class GroundTruthTest(unittest.TestCase):

    def test_camera_axes(self):
        T = wall_camera()
        np.testing.assert_allclose(T[:3, 2], [0, 1, 0], atol=1e-12)     # z forward = +y
        np.testing.assert_allclose(T[:3, 0], [1, 0, 0], atol=1e-12)     # x right = +x
        np.testing.assert_allclose(T[:3, 3], [0, 0.24, 1.0], atol=1e-12)

    def test_true_depth_wall_and_ground(self):
        planes = DEFAULT_GT['planes']
        xy = np.array([[0.0, 0.0],          # centre -> wall, 1.75 m
                       [0.2, -0.3],         # up-right, still on the wall
                       [0.0, 0.9],          # steeply down -> ground first
                       [0.0, -2.0]])        # steeply up -> above the 2 m wall: nothing
        depth, label = true_depth(xy, wall_camera(), planes)
        self.assertAlmostEqual(depth[0], 1.75, places=9)
        self.assertAlmostEqual(depth[1], 1.75, places=9)
        self.assertEqual(label[:2].tolist(), [0, 0])
        self.assertEqual(label[2], 1)
        self.assertAlmostEqual(depth[2], 1.0 / 0.9, places=9)
        self.assertEqual(label[3], -1)
        self.assertTrue(np.isnan(depth[3]))

    def test_plane_distance(self):
        Xw = np.array([[0.5, 1.98, 1.0],     # 1 cm in front of the wall
                       [0.0, 1.0, 0.002],    # 2 mm above the ground
                       [5.0, 1.99, 1.0]])    # beside the wall, far above ground -> none
        d, label = plane_distance(Xw, DEFAULT_GT['planes'])
        self.assertAlmostEqual(d[0], 0.01, places=9)
        self.assertEqual(label[0], 0)
        self.assertAlmostEqual(d[1], 0.002, places=9)
        self.assertEqual(label[1], 1)
        self.assertEqual(label[2], 1)        # ground is unbounded: 1 m above it
        self.assertAlmostEqual(d[2], 1.0, places=9)

    def test_track_interpolation(self):
        from scipy.spatial.transform import Rotation
        q0 = Rotation.from_euler('z', 0).as_quat()
        q1 = Rotation.from_euler('z', 10, degrees=True).as_quat()
        tr = GroundTruthTrack([0.0, 0.01, 0.2], [[0, 0, 0], [1, 0, 0], [1, 0, 0]],
                              [q0, q1, q1], max_gap=0.05)
        T = tr.at(0.005)
        self.assertAlmostEqual(T[0, 3], 0.5)
        yaw = Rotation.from_matrix(T[:3, :3]).as_euler('xyz', degrees=True)[2]
        self.assertAlmostEqual(yaw, 5.0, places=6)
        self.assertIsNone(tr.at(0.1))        # inside a 0.19 s gap
        self.assertIsNone(tr.at(-1.0))
        self.assertAlmostEqual(tr.mean_between(0.0, 0.01)[0, 3], 0.5)

    def test_robust_stats(self):
        s = robust_stats([0.0, 1.0, 2.0, np.nan, 100.0])
        self.assertEqual(s['n'], 4)
        self.assertAlmostEqual(s['median'], 1.5)


@unittest.skipUnless(POSTER.exists(), 'poster texture not found')
class PosterTriangulationTest(unittest.TestCase):
    """Full chain on the synthetic poster: match -> triangulate -> compare with true depth."""

    def test_docked_wall_depth(self):
        rig = docked_rig()
        img1 = cv2.resize(cv2.imread(str(POSTER)), (W, H), interpolation=cv2.INTER_AREA)
        img2 = cv2.warpPerspective(img1, plane_homography(rig, WALL_Z), (W, H))
        m = StereoMatcher().match(img1, img2, rig.cam1, rig.cam2, rig.E,
                                  docked_disparity_range(rig, (0.3, 10.0)))
        good = triangulate(m.inliers(), rig).good()
        self.assertGreater(len(good), 300)
        # the synthetic wall is the plane z = WALL_Z in cam1
        err = good.depth1 - WALL_Z
        self.assertLess(abs(np.median(err)), 0.002)
        self.assertLess(np.percentile(np.abs(err), 95), 0.01)
        # and the same via the ground-truth helper with a camera at the origin
        planes = [{'name': 'wall', 'point': [0, 0, WALL_Z], 'normal': [0, 0, -1], 'bounds': {}}]
        depth, label = true_depth(good.matches.xy1, np.eye(4), planes)
        np.testing.assert_allclose(depth, WALL_Z)
        d, _ = plane_distance(good.X, planes)
        self.assertLess(np.percentile(np.abs(d), 95), 0.01)


if __name__ == '__main__':
    unittest.main()
