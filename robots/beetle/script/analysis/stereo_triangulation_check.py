#!/usr/bin/env python3
"""Triangulate docked stereo pairs from a bag and compare with ground truth (stage 1-4).

    rosrun beetle stereo_triangulation_check.py BAG --start S [--count N] [--stride K]
                                                [--gt-pose] [--plot]

For every pair:  match -> triangulate (design docked pose) -> true depth of
each pixel from the Gazebo ground truth pose of the leader and the known
scene planes (poster wall front face, ground).

Also compares the ground-truth docked relative pose T_fc1_fc2 with the design
value in StereoCamera.yaml. With --gt-pose the triangulation uses that ground
truth relative pose instead, which separates "design value is off" from
"triangulation is noisy".

Ground truth is used for evaluation only.
"""
import argparse
from pathlib import Path
import sys

import numpy as np
import yaml

PKG = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PKG / 'script'))
from beetle.stereo.features import StereoMatcher, features_config               # noqa: E402
from beetle.stereo.frame_sync import BagStereoReader, sync_config, topic_for    # noqa: E402
from beetle.stereo.ground_truth import (camera_poses, gt_config, read_ground_truth,  # noqa: E402
                                        relative_fc_pose, robust_stats, true_depth)
from beetle.stereo.rig import StereoRig, transform_error                        # noqa: E402
from beetle.stereo.triangulation import triangulate, triangulation_config       # noqa: E402

MM = 1e3


def fmt(s, scale=MM, unit='mm'):
    return ('n %4d  median %+7.2f %s  robust std %6.2f %s  p95|e| %6.2f %s'
            % (s['n'], s['median'] * scale, unit, s['rstd'] * scale, unit, s['p95_abs'] * scale, unit))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('bag')
    ap.add_argument('--config', default=str(PKG / 'config' / 'StereoCamera.yaml'))
    ap.add_argument('--start', type=float, help='seconds from bag start (docked part)')
    ap.add_argument('--end', type=float, help='seconds from bag start')
    ap.add_argument('--count', type=int, default=10, help='number of pairs')
    ap.add_argument('--stride', type=int, default=3, help='use every k-th pair')
    ap.add_argument('--gt-pose', action='store_true',
                    help='triangulate with the ground-truth relative pose instead of the design value')
    ap.add_argument('--plot', action='store_true', help='depth error vs depth')
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)['stereo']
    robots = (cfg.get('leader', 'beetle1'), cfg.get('follower', 'beetle2'))
    gtc = gt_config(cfg)
    planes = gtc['planes']
    plane_names = [p['name'] for p in planes]

    reader = BagStereoReader(args.bag, robots, sync_config(cfg),
                             start=args.start, end=args.end, stride=args.stride)
    design = StereoRig.from_config(cfg).with_cameras(reader.cam1, reader.cam2)
    tracks = [read_ground_truth(reader.bag, topic_for(gtc['odom_topic'], r), *reader.window,
                                max_gap=gtc['max_gap']) for r in robots]
    matcher = StereoMatcher(features_config(cfg))
    tparams = triangulation_config(cfg)
    print(design)
    print('ground truth: %d / %d poses' % (len(tracks[0]), len(tracks[1])))

    print('\n=== per pair ===')
    print('%6s %8s %6s %6s %6s | %-28s | %-28s | %s'
          % ('index', 't [s]', 'match', 'inlier', 'good', 'wall: n, median err',
             'ground: n, median err', 'docked GT vs design'))
    rows = {'err': [], 'depth': [], 'sigma': [], 'label': []}
    rel_t, rel_r = [], []
    n_done = 0
    for pair in reader:
        T1, T2 = tracks[0].at(pair.t1), tracks[1].at(pair.t1)
        if T1 is None or T2 is None:
            print('%6d %8.3f  no ground truth' % (pair.index, pair.stamp))
            continue
        T_fc_gt = relative_fc_pose(T1, T2)
        dt, dr = transform_error(T_fc_gt, design.T_fc1_fc2)
        rel_t.append(dt)
        rel_r.append(dr)
        rig = design.with_docked_transform(T_fc_gt) if args.gt_pose else design

        m = matcher.match_pair(pair, rig, docked=True)
        good = triangulate(m.inliers(), rig, tparams).good()
        T_w_c1, _ = camera_poses(tracks[0], tracks[1], rig, pair.t1)
        z_true, label = true_depth(good.matches.xy1, T_w_c1, planes)
        err = good.depth1 - z_true
        rows['err'].append(err)
        rows['depth'].append(z_true)
        rows['sigma'].append(good.sigma_depth)
        rows['label'].append(label)

        cells = []
        for k in range(min(2, len(planes))):
            e = err[label == k]
            cells.append('%4d %+8.2f mm' % (len(e), np.median(e) * MM if len(e) else np.nan))
        print('%6d %8.3f %6d %6d %6d | %-28s | %-28s | %.1f mm %.2f deg'
              % (pair.index, pair.stamp, len(m), int(m.inlier.sum()), len(good),
                 cells[0], cells[1] if len(cells) > 1 else '', dt * MM, dr))
        n_done += 1
        if n_done >= args.count:
            break
    reader.close()
    if n_done == 0:
        print('no pair with ground truth')
        return 1

    err, depth, sigma, label = (np.concatenate(rows[k]) for k in ('err', 'depth', 'sigma', 'label'))
    print('\n=== depth error: estimated - true (%d pairs, %s pose) ===' % (
        n_done, 'ground-truth' if args.gt_pose else 'config (StereoCamera.yaml)'))
    for k, name in enumerate(plane_names):
        sel = label == k
        print('%-8s %s' % (name, fmt(robust_stats(err[sel]))))
        if np.any(sel):
            print('%-8s err / sigma_depth: robust std %.2f  (1 = sigma model fits, sigma_px=%.2f)'
                  % ('', robust_stats(err[sel] / sigma[sel])['rstd'], tparams['sigma_px']))
    print('%-8s %d points (ray hits no known plane: other objects or outliers)'
          % ('none', int(np.sum(label < 0))))

    print('\n=== docked relative pose: ground truth vs design (T_fc1_fc2) ===')
    print('translation: mean %.2f mm  max %.2f mm   rotation: mean %.3f deg  max %.3f deg'
          % (np.mean(rel_t) * MM, np.max(rel_t) * MM, np.mean(rel_r), np.max(rel_r)))
    print('(includes the simulated GT noise of ~1 mm / 1 mrad per robot)')

    wall = label == 0
    if np.any(wall):
        zb = np.linspace(np.nanmin(depth[wall]), np.nanmax(depth[wall]) + 1e-9, 6)
        print('\nwall error by true depth:')
        for a, b in zip(zb[:-1], zb[1:]):
            sel = wall & (depth >= a) & (depth < b)
            if np.any(sel):
                s = robust_stats(err[sel])
                print('  %.2f-%.2f m: n %4d  median %+6.2f mm  robust std %5.2f mm  '
                      '(predicted sigma %.2f mm)'
                      % (a, b, s['n'], s['median'] * MM, s['rstd'] * MM,
                         np.median(sigma[sel]) * MM))

    if args.plot:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        for k, name in enumerate(plane_names):
            sel = label == k
            ax[0].scatter(depth[sel], err[sel] * MM, s=2, label=name)
            ax[1].hist(err[sel] * MM, bins=60, alpha=0.6, label=name)
        ax[0].set_xlabel('true depth [m]')
        ax[0].set_ylabel('depth error [mm]')
        ax[1].set_xlabel('depth error [mm]')
        for a in ax:
            a.legend()
        fig.tight_layout()
        plt.show()
    return 0


if __name__ == '__main__':
    sys.exit(main())
