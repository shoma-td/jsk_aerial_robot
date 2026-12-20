#!/usr/bin/env python3
"""Evaluate stage 3 runs in a bag: commanded relative pose vs where the follower really went.

    rosrun beetle stereo_relative_motion_check.py BAG [--plot]

Needs these topics in the bag (stereo_rezord.launch extra_topics):
  /stereo_relative_motion/result   one JSON per finished target (hold window)
  /stereo_relative_motion/status   (only for --plot)
  /<robot>/ground_truth            evaluation only

For every target the TRUE connector pose (ground truth, averaged over the hold
window) is compared with the target. "true error" is what stage 3 achieved;
"est error" is what the controller believed at the end; their difference is
the stereo estimation error during the hold.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import rosbag
import yaml

PKG = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PKG / 'script'))
from beetle.stereo.ground_truth import gt_config, read_ground_truth    # noqa: E402
from beetle.stereo.relative_motion import connector_gap                # noqa: E402
from beetle.stereo.rig import inv                                      # noqa: E402

MM = 1e3


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('bag')
    ap.add_argument('--config', default=str(PKG / 'config' / 'StereoCamera.yaml'))
    ap.add_argument('--ns', default='/stereo_relative_motion')
    ap.add_argument('--plot', action='store_true')
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)['stereo']
    robots = (cfg.get('leader', 'beetle1'), cfg.get('follower', 'beetle2'))
    gtc = gt_config(cfg)
    bag = rosbag.Bag(args.bag)
    results = [json.loads(m.data) for _, m, _ in bag.read_messages(topics=[args.ns + '/result'])]
    if not results:
        print('no %s/result in the bag (add it to extra_topics when recording)' % args.ns)
        return 1
    tracks = [read_ground_truth(bag, gtc['odom_topic'].format(robot=r), max_gap=gtc['max_gap'])
              for r in robots]

    print('%3s %-28s %-8s %6s | %-30s | %8s %8s %8s'
          % ('#', 'target [gap x y z, yaw]', 'status', 'hold', 'true (GT mean over hold)',
             'true_mm', 'true_deg', 'est_mm'))
    errs, yerrs = [], []
    for r in results:
        t0, t1 = r['t_start'], r['t_end']
        T1, T2 = tracks[0].mean_between(t0, t1), tracks[1].mean_between(t0, t1)
        tgt = np.array(r['target'], float)
        if T1 is None or T2 is None:
            print('%3d %-28s %-8s  no ground truth' % (r['index'], tgt.tolist(), r['status']))
            continue
        g = connector_gap(cfg, inv(T1) @ T2)
        e = np.linalg.norm(g[:3] - tgt[:3])
        ye = g[3] - tgt[3]
        if r['status'] == 'reached':
            errs.append(e)
            yerrs.append(abs(ye))
        print('%3d %-28s %-8s %5.1fs | %+.3f %+.3f %+.3f %+5.1f   | %8.1f %8.2f %8.1f'
              % (r['index'], ' '.join('%.2f' % v for v in tgt), r['status'], t1 - t0,
                 g[0], g[1], g[2], g[3], e * MM, ye, r['est_error_m'] * MM))
    if errs:
        print('\nreached %d / %d targets: true position error median %.1f mm  max %.1f mm, '
              'yaw error median %.2f deg  max %.2f deg'
              % (len(errs), len(results), np.median(errs) * MM, np.max(errs) * MM,
                 np.median(yerrs), np.max(yerrs)))

    if args.plot:
        import matplotlib.pyplot as plt
        rows = [(t.to_sec(), json.loads(m.data)) for _, m, t in
                bag.read_messages(topics=[args.ns + '/status'])]
        if not rows:
            print('no status topic for the plot')
            return 0
        t = np.array([x[0] for x in rows])
        fig, ax = plt.subplots(4, 1, sharex=True, figsize=(11, 9))
        labels = ('gap x [m]', 'gap y [m]', 'gap z [m]', 'yaw [deg]')
        for k in range(4):
            tg = [x[1]['target'][k] if x[1].get('target') else np.nan for x in rows]
            es = [x[1]['est_gap'][k] if 'est_gap' in x[1] else np.nan for x in rows]
            tr = []
            for tt in t:
                T1, T2 = tracks[0].at(tt), tracks[1].at(tt)
                tr.append(connector_gap(cfg, inv(T1) @ T2)[k] if T1 is not None and T2 is not None
                          else np.nan)
            ax[k].plot(t, tg, 'k--', label='target')
            ax[k].plot(t, tr, '-', label='true (GT)')
            ax[k].plot(t, es, '.', ms=2, label='estimate')
            ax[k].set_ylabel(labels[k])
        ax[0].legend()
        ax[-1].set_xlabel('time [s] (bag record time)')
        fig.tight_layout()
        plt.show()
    return 0


if __name__ == '__main__':
    sys.exit(main())
