#!/usr/bin/env python3
"""Evaluate a stereo docking run (stage 4) in a bag against ground truth.

    rosrun beetle stereo_docking_check.py BAG [--start S] [--end E] [--plot]

Needs /stereo_relative_pose/connector_pose (record it with extra_topics) and
/<robot>/ground_truth. Reports, binned by the true connector gap, the error of
the estimate the docking controller used (estimate stamp vs GT at that stamp),
the time the approach took, and the final docked connector pose.
Ground truth is used for evaluation only.
"""
import argparse
from pathlib import Path
import sys

import numpy as np
import rosbag
import rospy
import yaml

PKG = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PKG / 'script'))
from beetle.stereo.ground_truth import gt_config, read_ground_truth   # noqa: E402
from beetle.stereo.relative_motion import connector_gap               # noqa: E402
from beetle.stereo.rig import inv                                     # noqa: E402
from beetle.stereo.ros_utils import pose_msg_to_T                     # noqa: E402

MM = 1e3


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('bag')
    ap.add_argument('--config', default=str(PKG / 'config' / 'StereoCamera.yaml'))
    ap.add_argument('--topic', default='/stereo_relative_pose/connector_pose')
    ap.add_argument('--start', type=float, help='seconds from bag start')
    ap.add_argument('--end', type=float)
    ap.add_argument('--plot', action='store_true')
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)['stereo']
    robots = (cfg.get('leader', 'beetle1'), cfg.get('follower', 'beetle2'))
    direction = float(cfg.get('direction', 1))
    gtc = gt_config(cfg)
    bag = rosbag.Bag(args.bag)
    t0 = bag.get_start_time()
    st = rospy.Time.from_sec(t0 + args.start) if args.start is not None else None
    en = rospy.Time.from_sec(t0 + args.end) if args.end is not None else None
    tracks = [read_ground_truth(bag, gtc['odom_topic'].format(robot=r), st, en, gtc['max_gap'])
              for r in robots]

    rows = []        # stamp, est [gap xyz yaw], true [...]
    for _, msg, _ in bag.read_messages(topics=[args.topic], start_time=st, end_time=en):
        s = msg.header.stamp.to_sec()
        T1, T2 = tracks[0].at(s), tracks[1].at(s)
        if T1 is None or T2 is None:
            continue
        L = pose_msg_to_T(msg.pose)
        est = np.array([L[0, 3] * direction, L[1, 3], L[2, 3],
                        np.degrees(np.arctan2(L[1, 0], L[0, 0]))])
        rows.append((s, est, connector_gap(cfg, inv(T1) @ T2)))
    if not rows:
        print('no %s with ground truth in the window' % args.topic)
        return 1
    t = np.array([r[0] for r in rows])
    est = np.array([r[1] for r in rows])
    tru = np.array([r[2] for r in rows])
    err = np.linalg.norm(est[:, :3] - tru[:, :3], axis=1)

    print('estimates: %d over %.1f s' % (len(t), t[-1] - t[0]))
    print('\nestimate error by true connector gap:')
    for lo, hi in ((0.3, 9.0), (0.15, 0.3), (0.05, 0.15), (0.02, 0.05), (-1.0, 0.02)):
        sel = (tru[:, 0] >= lo) & (tru[:, 0] < hi)
        if np.any(sel):
            d = est[sel] - tru[sel]
            print('  %5.2f-%-5.2f m: n %4d  |e| median %5.1f mm  max %5.1f mm   bias x %+5.1f y %+5.1f '
                  'z %+5.1f mm  yaw %+.2f deg'
                  % (lo, min(hi, 9.0), sel.sum(), np.median(err[sel]) * MM, err[sel].max() * MM,
                     *(np.median(d[:, :3], axis=0) * MM), np.median(d[:, 3])))

    near = np.flatnonzero(tru[:, 0] < 0.15)
    far = np.flatnonzero(tru[:, 0] < 0.30)
    if len(near) and len(far):
        print('\ngap 0.30 m -> 0.15 m at %.1f s -> %.1f s (bag time)' % (t[far[0]] - t0, t[near[0]] - t0))
    final = tru[-min(20, len(tru)):]
    print('final true connector pose (last %d estimates): gap %+.1f mm  y %+.1f mm  z %+.1f mm  yaw %+.2f deg'
          % (len(final), *(np.median(final[:, :3], axis=0) * MM), np.median(final[:, 3])))

    if args.plot:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(5, 1, sharex=True, figsize=(11, 10))
        for k, lab in enumerate(('gap x [m]', 'y [m]', 'z [m]', 'yaw [deg]')):
            ax[k].plot(t - t0, tru[:, k], '-', label='true (GT)')
            ax[k].plot(t - t0, est[:, k], '.', ms=2, label='estimate')
            ax[k].set_ylabel(lab)
        ax[4].plot(t - t0, err * MM, '.')
        ax[4].set_ylabel('|error| [mm]')
        ax[4].set_xlabel('time [s from bag start]')
        ax[0].legend()
        fig.tight_layout()
        plt.show()
    return 0


if __name__ == '__main__':
    sys.exit(main())
