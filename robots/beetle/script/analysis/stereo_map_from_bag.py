#!/usr/bin/env python3
"""Build the landmark map from docked pairs in a bag and evaluate it (stage 1-5, offline).

    rosrun beetle stereo_map_from_bag.py BAG --start S [--count 30] [--stride 3]
                                         [--output map.npz]

Same StereoMapper as stereo_mapping_node.py, so a map from a bag and a live
map are interchangeable. Evaluation (ground truth, if present in the bag):
  landmarks : distance of every landmark to the known scene planes, after
              placing the map in the world with the GT pose of the first pair.
  leader    : PnP pose of every pair relative to the first one vs the GT motion
              of the leader camera (preview of what stage 2 relies on).
The GT pose of the map frame is stored in meta['T_w_map'] for later
evaluation only.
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
from beetle.stereo.ground_truth import (gt_config, plane_distance,             # noqa: E402
                                        read_ground_truth, robust_stats)
from beetle.stereo.landmark_map import StereoMapper, map_config                 # noqa: E402
from beetle.stereo.rig import StereoRig, inv, transform_error                   # noqa: E402
from beetle.stereo.triangulation import triangulation_config                   # noqa: E402

MM = 1e3


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('bag')
    ap.add_argument('--config', default=str(PKG / 'config' / 'StereoCamera.yaml'))
    ap.add_argument('--start', type=float, help='seconds from bag start (docked part)')
    ap.add_argument('--end', type=float, help='seconds from bag start')
    ap.add_argument('--count', type=int, default=30, help='pairs to add')
    ap.add_argument('--stride', type=int, default=3, help='use every k-th pair')
    ap.add_argument('--min-obs', type=int, help='override map.min_obs')
    ap.add_argument('--output', help='save the map (.npz)')
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)['stereo']
    robots = (cfg.get('leader', 'beetle1'), cfg.get('follower', 'beetle2'))
    mparams = map_config(cfg)
    if args.min_obs is not None:
        mparams['min_obs'] = args.min_obs

    reader = BagStereoReader(args.bag, robots, sync_config(cfg),
                             start=args.start, end=args.end, stride=args.stride)
    rig = StereoRig.from_config(cfg).with_cameras(reader.cam1, reader.cam2)
    mapper = StereoMapper(rig, StereoMatcher(features_config(cfg)),
                          triangulation_config(cfg), mparams)
    gtc = gt_config(cfg)
    try:
        track1 = read_ground_truth(reader.bag, topic_for(gtc['odom_topic'], robots[0]),
                                   *reader.window, max_gap=gtc['max_gap'])
    except RuntimeError as e:
        print('no ground truth (%s): evaluation skipped' % e)
        track1 = None

    print('=== pairs ===')
    print('%6s %8s %7s %5s %6s %5s %6s %6s %6s'
          % ('index', 't [s]', 'status', 'good', 'mapmt', 'pnp', 'fused', 'added', 'map'))
    n = 0
    for pair in reader:
        info = mapper.add_pair(pair, docked=True)
        print('%6d %8.3f %7s %5d %6d %5d %6d %6d %6d'
              % (pair.index, pair.stamp, info['status'], info['n_good'], info['n_matched_map'],
                 info['n_pnp_inliers'], info['n_fused'], info['n_added'], len(mapper.map)))
        n += 1
        if n >= args.count:
            break
    reader.close()
    if mapper.n_pairs == 0:
        print('no pair accepted')
        return 1

    lm = mapper.result()
    obs = mapper.map.n_obs
    print('\n=== map ===')
    print('landmarks: %d with n_obs >= %d  (%d before filtering)'
          % (len(lm), mparams['min_obs'], len(mapper.map)))
    print('n_obs histogram: %s' % {int(k): int(np.sum(obs == k)) for k in np.unique(obs)})
    if len(lm):
        print('sigma [mm]: median %.2f  p95 %.2f' % (np.median(lm.sigma) * MM,
                                                     np.percentile(lm.sigma, 95) * MM))

    if track1 is not None:
        T_fc_0 = track1.at(mapper.poses[0][1])
        if T_fc_0 is None:
            print('no ground truth at the first pair: evaluation skipped')
        else:
            T_w_map = T_fc_0 @ rig.T_fc1_cam1
            lm.meta['T_w_map'] = T_w_map
            Xw = lm.X @ T_w_map[:3, :3].T + T_w_map[:3, 3]
            d, label = plane_distance(Xw, gtc['planes'])
            print('\n=== landmarks vs scene planes (signed distance, + = camera side) ===')
            for k, pl in enumerate(gtc['planes']):
                s = robust_stats(d[label == k])
                print('%-8s n %4d  median %+6.2f mm  robust std %5.2f mm  p95|d| %6.2f mm'
                      % (pl['name'], s['n'], s['median'] * MM, s['rstd'] * MM, s['p95_abs'] * MM))
            print('%-8s n %4d' % ('none', int(np.sum(label < 0))))

            print('\n=== leader camera motion: PnP vs ground truth (relative to the first pair) ===')
            et, er = [], []
            for _, stamp, T_est in mapper.poses:
                T_fc = track1.at(stamp)
                if T_fc is None:
                    continue
                T_true = inv(T_w_map) @ T_fc @ rig.T_fc1_cam1
                a, b = transform_error(T_est, T_true)
                et.append(a)
                er.append(b)
            print('translation: median %.2f mm  max %.2f mm   rotation: median %.3f deg  max %.3f deg'
                  % (np.median(et) * MM, np.max(et) * MM, np.median(er), np.max(er)))
            moved = [np.linalg.norm((inv(mapper.poses[0][2]) @ T)[:3, 3]) for _, _, T in mapper.poses]
            print('(leader moved up to %.1f mm during mapping; GT noise ~1 mm / 1 mrad)'
                  % (np.max(moved) * MM))

    if args.output:
        lm.save(args.output)
        print('\nsaved %s' % args.output)
    return 0


if __name__ == '__main__':
    sys.exit(main())
