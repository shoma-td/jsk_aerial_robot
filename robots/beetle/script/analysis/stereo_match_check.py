#!/usr/bin/env python3
"""Check feature matching of docked stereo pairs in a bag (stage 1-3).

    rosrun beetle stereo_match_check.py BAG [--start S] [--count N] [--stride K]
                                        [--save matches.png] [--plot]

Uses the docked design pose from StereoCamera.yaml for the epipolar check.
For every analysed pair it prints the survivors of each stage; at the end the
statistics of the inliers:
  sampson   : distance from the epipolar constraint [px]. Noise level.
  epipolar offset : SIGNED distance [px] of ALL candidates (before the
              epipolar check) from the epipolar line predicted by the rig,
              robust median. Non-zero means the rig (design or calibrated
              docked pose) is off: about f * (rotation error [rad]) or
              f * (vertical offset / depth). Computed before the check so that
              it is still visible when a large error rejects almost everything.
  v1 - v2   : raw vertical offset, i.e. the same against an ideal side-by-side
              rig (non-zero also when the rig itself is not side by side).
  disparity : u1 - u2 [px] and the depth it implies, Z = f * baseline / d.
"""
import argparse
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import yaml

PKG = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PKG / 'script'))
from beetle.stereo.features import (StereoMatcher, draw_matches, features_config,  # noqa: E402
                                    fundamental_from_essential)
from beetle.stereo.frame_sync import BagStereoReader, sync_config                # noqa: E402
from beetle.stereo.rig import StereoRig                                          # noqa: E402


def signed_epipolar_px(F, q1, q2):
    """Signed distance of q2 from the epipolar line F q1 (undistorted pixels)."""
    h1 = np.column_stack([q1, np.ones(len(q1))])
    h2 = np.column_stack([q2, np.ones(len(q2))])
    line = h1 @ F.T
    return np.sum(h2 * line, axis=1) / np.hypot(line[:, 0], line[:, 1])


def pct(a, q):
    return float(np.percentile(a, q)) if len(a) else float('nan')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('bag')
    ap.add_argument('--config', default=str(PKG / 'config' / 'StereoCamera.yaml'))
    ap.add_argument('--start', type=float, help='seconds from bag start (choose a docked part)')
    ap.add_argument('--end', type=float, help='seconds from bag start')
    ap.add_argument('--count', type=int, default=1, help='number of pairs to analyse')
    ap.add_argument('--stride', type=int, default=1, help='use every k-th pair')
    ap.add_argument('--epipolar-px', type=float, help='override features.epipolar_px')
    ap.add_argument('--ratio', type=float, help='override features.ratio')
    ap.add_argument('--no-disparity', action='store_true', help='skip the docked disparity check')
    ap.add_argument('--save', metavar='PNG', help='draw the matches of the first analysed pair')
    ap.add_argument('--plot', action='store_true', help='histograms of sampson / v offset / disparity')
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)['stereo']
    params = features_config(cfg)
    if args.epipolar_px is not None:
        params['epipolar_px'] = args.epipolar_px
    if args.ratio is not None:
        params['ratio'] = args.ratio
    robots = (cfg.get('leader', 'beetle1'), cfg.get('follower', 'beetle2'))

    reader = BagStereoReader(args.bag, robots, sync_config(cfg),
                             start=args.start, end=args.end, stride=args.stride)
    rig = StereoRig.from_config(cfg).with_cameras(reader.cam1, reader.cam2)
    matcher = StereoMatcher(params)
    print(rig)
    print('params:', {k: params[k] for k in ('nfeatures', 'ratio', 'mutual',
                                              'epipolar_px', 'depth_range')})
    print('usable pairs in window: %d' % len(reader))

    print('\n=== per pair ===')
    print('%6s %8s %5s %5s %7s %8s %6s %7s' % ('index', 't [s]', 'kp1', 'kp2',
                                             'matched', 'epipolar', 'inlier', 'ms'))
    sampson, dv, disp, epi = [], [], [], []
    F = fundamental_from_essential(rig.E, rig.cam1, rig.cam2)
    n_done = 0
    for pair in reader:
        t0 = time.time()
        m = matcher.match_pair(pair, rig, docked=not args.no_disparity)
        ms = (time.time() - t0) * 1e3
        c = m.counts()
        print('%6d %8.3f %5d %5d %7d %8d %6d %7.0f'
              % (pair.index, pair.stamp, c['kp1'], c['kp2'], c['matched'],
                 c['epipolar'], c['inlier'], ms))
        g = m.inliers()
        cand = m.select(m.ok_disparity)          # before the epipolar check
        q1 = rig.cam1.normalized_to_pixel(cand.xy1)
        q2 = rig.cam2.normalized_to_pixel(cand.xy2)
        sampson.append(g.sampson_px)
        dv.append(q1[:, 1] - q2[:, 1])
        epi.append(signed_epipolar_px(F, q1, q2))
        disp.append(g.disparity)
        if c['inlier'] < 0.5 * c['matched']:
            print('  WARNING: most matches rejected -> check v1 - v2 below (extrinsics?)')
        if n_done == 0 and args.save:
            cv2.imwrite(args.save, draw_matches(pair.image1, pair.image2, m))
            print('  saved %s (green: inlier, red: rejected)' % args.save)
        n_done += 1
        if n_done >= args.count:
            break
    reader.close()
    if n_done == 0:
        print('no pair analysed')
        return 1

    sampson, dv, disp, epi = (np.concatenate(a) for a in (sampson, dv, disp, epi))
    e_med = float(np.median(epi)) if len(epi) else float('nan')
    e_mad = float(1.4826 * np.median(np.abs(epi - e_med))) if len(epi) else float('nan')
    print('\n=== candidates before the epipolar check (%d) ===' % len(epi))
    print('epipolar offset [px]: median %+.3f  robust std %.3f   (rig error; 0 = rig fits)'
          % (e_med, e_mad))
    print('                      (%+.3f px ~ %+.3f deg rotation error of the rig)'
          % (e_med, np.degrees(e_med / rig.cam1.fy)))
    print('v1 - v2 [px]        : median %+.3f   (raw, vs an ideal side-by-side rig)'
          % (np.median(dv) if len(dv) else float('nan')))
    print('\n=== inliers (%d pairs, %d matches) ===' % (n_done, len(sampson)))
    print('sampson [px]   : median %.3f  p95 %.3f  max %.3f'
          % (pct(sampson, 50), pct(sampson, 95), pct(sampson, 100)))
    k = -rig.cam1.fx * rig.t[0]           # Z = k / disparity for the docked rig
    print('disparity [px] : median %.2f  p5 %.2f  p95 %.2f'
          % (pct(disp, 50), pct(disp, 5), pct(disp, 95)))
    print('  -> depth [m]  : median %.3f  (f * baseline / disparity)' % (k / pct(disp, 50)))

    if args.plot:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(14, 4))
        ax[0].hist(sampson, bins=50)
        ax[0].set_xlabel('sampson [px]')
        ax[1].hist(epi, bins=50)
        ax[1].set_xlabel('signed epipolar offset [px] (before epipolar check)')
        ax[2].hist(disp, bins=80)
        ax[2].set_xlabel('disparity u1 - u2 [px]')
        fig.tight_layout()
        plt.show()
    return 0


if __name__ == '__main__':
    sys.exit(main())
