#!/usr/bin/env python3
"""Unit tests for beetle.stereo.frame_sync (no ROS master, no bag needed)."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'script'))
from beetle.stereo.frame_sync import (StereoPair, decode_image, interval_stats,
                                      match_stamps)


def stream(n, rate=30.0, t0=100.0, jitter=0.0, seed=0):
    rng = np.random.default_rng(seed)
    return t0 + np.arange(n) / rate + rng.uniform(-jitter, jitter, n)


class MatchStampsTest(unittest.TestCase):

    def assert_one_to_one(self, pairs):
        i, j = zip(*pairs) if pairs else ((), ())
        self.assertEqual(len(set(i)), len(i))
        self.assertEqual(len(set(j)), len(j))

    def test_all_frames_paired(self):
        s1 = stream(300, jitter=0.0005, seed=1)
        s2 = stream(300, jitter=0.0005, seed=2)
        pairs = match_stamps(s1, s2, 0.010)
        self.assertEqual(pairs, [(k, k) for k in range(300)])

    def test_dropped_frame_is_not_reused(self):
        s1 = stream(100)
        s2 = np.delete(stream(100), 50)             # camera 2 lost frame 50
        pairs = match_stamps(s1, s2, 0.010)
        self.assertEqual(len(pairs), 99)
        self.assert_one_to_one(pairs)
        self.assertNotIn(50, [i for i, _ in pairs])
        dt = np.array([s2[j] - s1[i] for i, j in pairs])
        self.assertLess(np.max(np.abs(dt)), 1e-9)

    def test_offset_beyond_slop_gives_nothing(self):
        s1 = stream(50)
        self.assertEqual(match_stamps(s1, s1 + 0.015, 0.010), [])

    def test_time_offset_correction(self):
        s1 = stream(50)
        s2_clock = s1 + 0.015                       # camera 2 clock is 15 ms ahead
        self.assertEqual(len(match_stamps(s1, s2_clock - 0.015, 0.010)), 50)

    def test_unsorted_input(self):
        s1 = stream(20)
        perm = np.random.default_rng(3).permutation(20)
        pairs = match_stamps(s1, s1[perm], 0.001)
        self.assertEqual(len(pairs), 20)
        for i, j in pairs:
            self.assertEqual(perm[j], i)

    def test_closest_wins(self):
        # two camera-1 frames compete for one camera-2 frame
        pairs = match_stamps([0.000, 0.004], [0.003], 0.010)
        self.assertEqual(pairs, [(1, 0)])

    def test_empty(self):
        self.assertEqual(match_stamps([], [1.0], 0.01), [])

    def test_interval_stats(self):
        s = np.delete(stream(100), [10, 11, 40])
        period, drops = interval_stats(s)
        self.assertAlmostEqual(period, 1 / 30.0, places=6)
        self.assertEqual(drops, 2)


class DecodeImageTest(unittest.TestCase):

    def setUp(self):
        rng = np.random.default_rng(0)
        self.bgr = rng.integers(0, 256, (6, 5, 3), dtype=np.uint8)

    def raw_msg(self, img, encoding, pad=0):
        h, w = img.shape[:2]
        rows = img.reshape(h, -1)
        rows = np.hstack([rows, np.zeros((h, pad), np.uint8)])
        return SimpleNamespace(encoding=encoding, height=h, width=w,
                               step=rows.shape[1], data=rows.tobytes())

    def test_rgb8_with_row_padding(self):
        rgb = self.bgr[:, :, ::-1].copy()
        out = decode_image(self.raw_msg(rgb, 'rgb8', pad=7))
        np.testing.assert_array_equal(out, self.bgr)

    def test_bgr8_is_writable(self):
        out = decode_image(self.raw_msg(self.bgr, 'bgr8'))
        np.testing.assert_array_equal(out, self.bgr)
        out[0, 0, 0] = 1                            # must not raise (read-only buffer)

    def test_mono8(self):
        gray = self.bgr[:, :, 0].copy()
        out = decode_image(self.raw_msg(gray, 'mono8', pad=3))
        self.assertEqual(out.shape, (6, 5, 3))
        np.testing.assert_array_equal(out[:, :, 1], gray)

    def test_compressed_png_lossless(self):
        ok, buf = cv2.imencode('.png', self.bgr)
        msg = SimpleNamespace(format='bgr8; png compressed bgr8', data=buf.tobytes())
        np.testing.assert_array_equal(decode_image(msg), self.bgr)

    def test_unsupported_encoding(self):
        with self.assertRaises(ValueError):
            decode_image(self.raw_msg(self.bgr, '16UC1'))


class StereoPairTest(unittest.TestCase):

    def test_dt_and_stamp(self):
        p = StereoPair(0, 10.0, 10.0015, None, None, None, None)
        self.assertAlmostEqual(p.dt, 0.0015)
        self.assertEqual(p.stamp, 10.0)


if __name__ == '__main__':
    unittest.main()
