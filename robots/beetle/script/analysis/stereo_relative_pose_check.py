#!/usr/bin/env python3
"""Estimate the relative pose after separation from a bag and compare with ground truth (stage 2).

    # map from a file (stereo_map_from_bag.py / stereo_mapping_node.py)
    rosrun beetle stereo_relative_pose_check.py BAG --map map.npz --start S [--end E]
    # or build the map from the docked part of the same bag first
    rosrun beetle stereo_relative_pose_check.py BAG --map-start S0 --map-end S1 --start S

Per pair: status of each camera (tracked / global / lost), PnP inliers,
estimated vs ground-truth T_fc1_fc2 error, and the connector gap
(snapshot() p[0]). Summary is binned by the true gap. --csv writes every row.
Ground truth is used for evaluation only.
"""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import yaml

PKG = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PKG / 'script'))
from beetle.stereo.features import StereoMatcher, features_config               # noqa: E402
from beetle.stereo.frame_sync import BagStereoReader, sync_config, topic_for    # noqa: E402
from beetle.stereo.ground_truth import gt_config, read_ground_truth, relative_fc_pose  # noqa: E402
from beetle.stereo.landmark_map import LandmarkMap, StereoMapper, map_config    # noqa: E402
from beetle.stereo.relative_pose import RelativePoseEstimator, snapshot_values  # noqa: E402
from beetle.stereo.rig import StereoRig, connector_pose, transform_error        # noqa: E402
from beetle.stereo.triangulation import triangulation_config                   # noqa: E402

MM = 1e3


def build_map(args, cfg, robots):
    reader = BagStereoReader(args.bag, robots, sync_config(cfg), start=args.map_start,
                             end=args.map_end, stride=args.map_stride)
    rig = StereoRig.from_config(cfg).with_cameras(reader.cam1, reader.cam2)
    mapper = StereoMapper(rig, StereoMatcher(features_config(cfg)),
                          triangulation_config(cfg), map_config(cfg))
    for n, pair in enumerate(reader):
        mapper.add_pair(pair, docked=True)
        if n + 1 >= args.map_count:
            break
    reader.close()
    lm = mapper.result()
    print('map: %d landmarks from %d docked pairs (%.1f-%.1f s)'
          % (len(lm), mapper.n_pairs, args.map_start, args.map_end))
    return lm


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('bag')
    ap.add_argument('--config', default=str(PKG / 'config' / 'StereoCamera.yaml'))
    ap.add_argument('--map', help='landmark map (.npz)')
    ap.add_argument('--map-start', type=float, help='build the map from this docked part [s]')
    ap.add_argument('--map-end', type=float)
    ap.add_argument('--map-count', type=int, default=30)
    ap.add_argument('--map-stride', type=int, default=3)
    ap.add_argument('--start', type=float, help='estimation window start [s from bag start]')
    ap.add_argument('--end', type=float)
    ap.add_argument('--stride', type=int, default=1)
    ap.add_argument('--csv', help='write every row to this file')
    ap.add_argument('--plot', action='store_true')
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)['stereo']
    robots = (cfg.get('leader', 'beetle1'), cfg.get('follower', 'beetle2'))
    direction = float(cfg.get('direction', 1))
    if args.map:
        lm = LandmarkMap.load(args.map)
        print('map: %d landmarks from %s' % (len(lm), args.map))
    elif args.map_start is not None and args.map_end is not None:
        lm = build_map(args, cfg, robots)
    else:
        ap.error('give --map or --map-start/--map-end')

    reader = BagStereoReader(args.bag, robots, sync_config(cfg),
                             start=args.start, end=args.end, stride=args.stride)
    rig = StereoRig.from_config(cfg).with_cameras(reader.cam1, reader.cam2)
    est = RelativePoseEstimator(lm, rig, cfg)
    gtc = gt_config(cfg)
    tracks = [read_ground_truth(reader.bag, topic_for(gtc['odom_topic'], r), *reader.window,
                                max_gap=gtc['max_gap']) for r in robots]

    print('\n%6s %8s %8s %-15s %9s %9s %8s %8s %8s %8s'
          % ('index', 't [s]', 'status', 'cam1/cam2', 'inliers', 'gap_true', 'gap_est',
             'err_mm', 'err_deg', 'rms_px'))
    rows = []
    for pair in reader:
        rp = est.estimate(pair)
        T1, T2 = tracks[0].at(pair.t1), tracks[1].at(pair.t1)
        T_gt = relative_fc_pose(T1, T2) if T1 is not None and T2 is not None else None
        gap_true = snapshot_values(connector_pose(cfg, T_gt), direction)[0] if T_gt is not None else None
        row = {'index': pair.index, 't': pair.t1, 'status': rp.status,
               'st1': rp.cam1.status, 'st2': rp.cam2.status,
               'inl1': rp.cam1.n_inliers, 'inl2': rp.cam2.n_inliers,
               'rms2': rp.cam2.reproj_rms_px}
        for k in range(3):
            row['gt_p%d' % k] = gap_true[k] if gap_true is not None else np.nan
        if rp.ok:
            p, _, r = rp.snapshot()
            for k in range(3):
                row['p%d' % k], row['r%d' % k] = p[k], r[k]
        if rp.ok and T_gt is not None:
            row['err_m'], row['err_deg'] = transform_error(rp.T_fc1_fc2, T_gt)
            d = rp.T_fc1_fc2[:3, 3] - T_gt[:3, 3]                 # in the leader fc frame
            for k, ax in enumerate('xyz'):
                row['err_' + ax] = d[k]
        rows.append(row)
        print('%6d %8.3f %8s %-15s %4d/%4d %9s %8s %8s %8s %8.2f'
              % (pair.index, pair.t1, rp.status, '%s/%s' % (rp.cam1.status, rp.cam2.status),
                 rp.cam1.n_inliers, rp.cam2.n_inliers,
                 '%.3f' % row['gt_p0'] if np.isfinite(row['gt_p0']) else '-',
                 '%.3f' % row['p0'] if 'p0' in row else '-',
                 '%.1f' % (row['err_m'] * MM) if 'err_m' in row else '-',
                 '%.2f' % row['err_deg'] if 'err_deg' in row else '-',
                 row['rms2']))
    reader.close()
    if not rows:
        print('no pair')
        return 1

    status = [r['status'] for r in rows]
    print('\n=== status ===')
    print({s: status.count(s) for s in sorted(set(status))})
    ev = [r for r in rows if 'err_m' in r]
    if ev:
        e = np.array([r['err_m'] for r in ev])
        a = np.array([r['err_deg'] for r in ev])
        exyz = np.array([[r['err_x'], r['err_y'], r['err_z']] for r in ev])
        print('\n=== error of T_fc1_fc2 (%d estimates) ===' % len(ev))
        print('translation: median %.1f mm  p95 %.1f mm  max %.1f mm'
              % (np.median(e) * MM, np.percentile(e, 95) * MM, e.max() * MM))
        print('rotation   : median %.2f deg  p95 %.2f deg  max %.2f deg'
              % (np.median(a), np.percentile(a, 95), a.max()))
        print('bias in leader fc frame [mm]: x %+.1f  y %+.1f  z %+.1f'
              % tuple(np.median(exyz, axis=0) * MM))
        gaps = np.array([r['gt_p0'] for r in ev])
        edges = np.unique(np.round(np.linspace(np.nanmin(gaps), np.nanmax(gaps) + 1e-9, 6), 3))
        print('\nby true connector gap:')
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = (gaps >= lo) & (gaps < hi)
            if np.any(sel):
                print('  %.3f-%.3f m: n %4d  median %.1f mm  %.2f deg'
                      % (lo, hi, sel.sum(), np.median(e[sel]) * MM, np.median(a[sel])))

    if args.csv:
        keys = sorted({k for r in rows for k in r})
        with open(args.csv, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print('\nwrote %s' % args.csv)

    if args.plot and ev:
        import matplotlib.pyplot as plt
        t = np.array([r['t'] for r in rows])
        fig, ax = plt.subplots(2, 2, figsize=(13, 7))
        for k, name in enumerate(('gap x', 'y', 'z')):
            ax[0, 0].plot(t, [r['gt_p%d' % k] for r in rows], '-', label='true ' + name)
            ax[0, 0].plot(t, [r.get('p%d' % k, np.nan) for r in rows], '.', ms=3, label='est ' + name)
        ax[0, 0].set_ylabel('connector position [m]')
        ax[0, 0].legend(fontsize=7)
        te = np.array([r['t'] for r in ev])
        ax[0, 1].plot(te, e * MM, '.')
        ax[0, 1].set_ylabel('translation error [mm]')
        ax[1, 0].plot(te, a, '.')
        ax[1, 0].set_ylabel('rotation error [deg]')
        ax[1, 1].plot(gaps, e * MM, '.')
        ax[1, 1].set_xlabel('true gap [m]')
        ax[1, 1].set_ylabel('translation error [mm]')
        fig.tight_layout()
        plt.show()
    return 0


if __name__ == '__main__':
    sys.exit(main())
