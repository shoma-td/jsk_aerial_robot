#!/usr/bin/env python3
"""Unit tests for beetle.stereo.relative_motion (stage 3). No ROS needed.

The closed-loop test uses a simple kinematic follower (first-order response to
position targets), a static, yawed leader, and a stereo estimate with latency
and noise, so the controller is exercised end to end without Gazebo.
"""
from pathlib import Path
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'script'))
sys.path.insert(0, str(HERE))
from test_relative_pose import CFG                                              # noqa: E402
from beetle.stereo.relative_motion import (RelativeMotionController,           # noqa: E402
                                           compute_command, connector_gap,
                                           target_transform, wrap, yaw_of)
from beetle.stereo.rig import StereoRig, connector_pose, inv, make_transform    # noqa: E402


class TargetTest(unittest.TestCase):

    def test_roundtrip(self):
        for t in ([0.5, 0.0, 0.0, 0.0], [0.3, -0.05, 0.1, 7.0]):
            np.testing.assert_allclose(connector_gap(CFG, target_transform(CFG, t)), t, atol=1e-9)

    def test_docked_is_zero_gap(self):
        rig = StereoRig.from_config(CFG)
        np.testing.assert_allclose(connector_gap(CFG, rig.T_fc1_fc2), 0.0, atol=1e-9)

    def test_direction(self):
        cfg = dict(CFG, direction=-1)
        T = target_transform(cfg, [0.4, 0, 0, 0])
        self.assertAlmostEqual(connector_pose(cfg, T)[0, 3], -0.4)
        self.assertAlmostEqual(connector_gap(cfg, T)[0], 0.4)

    def test_min_gap_refused(self):
        with self.assertRaises(ValueError):
            RelativeMotionController(CFG, [[0.05, 0, 0, 0]])


class CommandTest(unittest.TestCase):

    def test_displacement_in_world(self):
        # leader yawed 30 deg in the world; follower 0.1 m short along the leader x axis
        T_w_l = make_transform((1.0, 2.0, 0.8), (0, 0, np.radians(30)))
        T_target = target_transform(CFG, [0.5, 0, 0, 0])
        T_est = make_transform((-0.1, 0, 0)) @ T_target
        T_w_f = T_w_l @ T_est
        cmd = compute_command(T_est, T_target, T_w_f, max_step_m=1.0)
        expected = (T_w_l @ T_target)[:3, 3]
        np.testing.assert_allclose(cmd.position, expected, atol=1e-12)
        self.assertAlmostEqual(cmd.error_norm, 0.1)
        self.assertFalse(cmd.limited)

    def test_step_limit_and_yaw(self):
        T_target = target_transform(CFG, [0.5, 0, 0, 20.0])
        T_est = target_transform(CFG, [0.9, 0, 0, 0.0])
        T_w_f = make_transform((0, 0, 1.0))
        cmd = compute_command(T_est, T_target, T_w_f, max_step_m=0.1, max_yaw_step_deg=10)
        self.assertAlmostEqual(np.linalg.norm(cmd.position - T_w_f[:3, 3]), 0.1)
        self.assertAlmostEqual(np.degrees(cmd.yaw), 10.0)
        self.assertAlmostEqual(np.degrees(cmd.yaw_error), 20.0)
        self.assertTrue(cmd.limited)


class ClosedLoopTest(unittest.TestCase):
    """Kinematic follower, static leader, delayed and noisy stereo estimate."""

    def run_loop(self, targets, latency=0.2, noise_m=0.001, noise_deg=0.05, dt=0.2,
                 drop_from=None, drop_to=None, seed=0):
        rng = np.random.default_rng(seed)
        T_w_l = make_transform((0.3, -0.2, 0.8), (0, 0, np.radians(15)))
        T_w_f = T_w_l @ target_transform(CFG, [0.75, 0.0, 0.0, 0.0])
        history = []                                   # (t, T_w_f)
        ctrl = RelativeMotionController(CFG, targets, params={'hold_s': 1.0})
        t, log = 100.0, []
        while t < 200.0:
            history.append((t, T_w_f.copy()))
            # estimate captured `latency` ago
            past = [h for h in history if h[0] <= t - latency]
            est, odo = None, None
            if past and not (drop_from is not None and drop_from <= t < drop_to):
                ts, Tf = past[-1]
                T_true = inv(T_w_l) @ Tf
                T_est = T_true @ make_transform(rng.normal(0, noise_m, 3),
                                                np.radians(rng.normal(0, noise_deg, 3)))
                est, odo = (ts, T_est), Tf
            action, payload = ctrl.update(t, est, odo)
            log.append(action)
            if action == 'done':
                break
            self.assertNotEqual(action, 'abort', payload)
            if action == 'move':
                # robot: first-order response towards the commanded pose
                p = T_w_f[:3, 3] + 0.5 * (payload.position - T_w_f[:3, 3])
                yaw = yaw_of(T_w_f[:3, :3])
                yaw += 0.5 * wrap(payload.yaw - yaw)
                T_w_f = make_transform(p, (0, 0, yaw))
            t += dt
        return ctrl, T_w_l, T_w_f, log

    def test_sequence(self):
        targets = [[0.5, 0.0, 0.0, 0.0], [0.3, 0.0, 0.1, 0.0], [0.4, 0.05, 0.0, 5.0]]
        ctrl, T_w_l, T_w_f, log = self.run_loop(targets)
        self.assertTrue(ctrl.done)
        self.assertEqual([r.status for r in ctrl.results], ['reached'] * 3)
        true = connector_gap(CFG, inv(T_w_l) @ T_w_f)
        np.testing.assert_allclose(true[:3], targets[-1][:3], atol=0.01)
        self.assertAlmostEqual(true[3], targets[-1][3], delta=1.0)

    def test_estimate_dropout_holds(self):
        ctrl, _, _, log = self.run_loop([[0.5, 0.0, 0.0, 0.0]], drop_from=101.0, drop_to=104.0)
        self.assertIn('hold', log)
        self.assertEqual(ctrl.results[0].status, 'reached')

    def test_abort_when_too_close(self):
        ctrl = RelativeMotionController(CFG, [[0.5, 0, 0, 0]])
        T_close = target_transform(CFG, [0.03, 0, 0, 0])
        action, _ = ctrl.update(10.0, (10.0, T_close), np.eye(4))
        self.assertEqual(action, 'abort')

    def test_stale_estimate(self):
        ctrl = RelativeMotionController(CFG, [[0.5, 0, 0, 0]])
        T = target_transform(CFG, [0.6, 0, 0, 0])
        action, reason = ctrl.update(10.0, (8.0, T), np.eye(4))
        self.assertEqual(action, 'hold')


if __name__ == '__main__':
    unittest.main()
