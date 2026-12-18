#!/usr/bin/env python3
"""Check time synchronization of the two side cameras in a bag (stage 1-2).

    rosrun beetle stereo_sync_check.py BAG [--start S] [--end S]
                                       [--save-first out.png] [--plot]

Reports frame counts, drops, pairing result, dt statistics, latency and the
camera_info consistency against the nominal intrinsics in StereoCamera.yaml.
"""
import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
import yaml

PKG = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PKG / 'script'))
from beetle.stereo.camera_model import CameraModel      # noqa: E402
from beetle.stereo.frame_sync import BagStereoReader, sync_config   # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('bag')
    ap.add_argument('--config', default=str(PKG / 'config' / 'StereoCamera.yaml'))
    ap.add_argument('--start', type=float, help='seconds from bag start')
    ap.add_argument('--end', type=float, help='seconds from bag start')
    ap.add_argument('--slop', type=float, help='override sync.slop [s]')
    ap.add_argument('--image-topic', help='override sync.image_topic, e.g. /{robot}/side_cam/image_raw')
    ap.add_argument('--save-first', metavar='PNG', help='save the first usable pair side by side')
    ap.add_argument('--plot', action='store_true', help='show dt / interval histograms')
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)['stereo']
    sync = sync_config(cfg)
    if args.slop is not None:
        sync['slop'] = args.slop
    if args.image_topic:
        sync['image_topic'] = args.image_topic
    robots = (cfg.get('leader', 'beetle1'), cfg.get('follower', 'beetle2'))

    reader = BagStereoReader(args.bag, robots, sync, start=args.start, end=args.end)
    s = reader.stats()
    ms = 1e3

    print('=== frames ===')
    for k in range(2):
        rate = 1.0 / s['period'][k] if s['period'][k] > 0 else float('nan')
        print('  %-45s %6d frames  %.2f Hz  drops %d'
              % (s['topics'][k], s['frames'][k], rate, s['drops'][k]))
    print('=== pairing (slop %.1f ms, time_offset %.1f ms) ==='
          % (sync['slop'] * ms, sync['time_offset'] * ms))
    total = max(min(s['frames']), 1)
    print('  matched %d (%.1f %%), unmatched cam1 %d / cam2 %d'
          % (s['matched'], 100.0 * s['matched'] / total, *s['unmatched']))
    print('  usable (|dt| <= %.1f ms): %d' % (sync['max_dt'] * ms, s['selected']))
    print('=== dt = t2 - t1 ===')
    print('  mean %.3f ms  std %.3f ms  |max| %.3f ms'
          % (s['dt_mean'] * ms, s['dt_std'] * ms, s['dt_absmax'] * ms))
    print('=== latency (record time - capture stamp) ===')
    for k in range(2):
        print('  cam%d mean %.1f ms  max %.1f ms'
              % (k + 1, s['latency_mean'][k] * ms, s['latency_max'][k] * ms))

    print('=== intrinsics ===')
    nom = cfg.get('intrinsics', {}).get('nominal')
    tol = cfg.get('intrinsics', {}).get('tolerance_px', 0.5)
    for k, cam in enumerate((reader.cam1, reader.cam2)):
        line = '  cam%d %r  (camera_info changed %d times)' % (k + 1, cam, s['info_changes'][k])
        if nom:
            ok, d = cam.check_against(
                CameraModel.from_hfov(nom['width'], nom['height'], nom['hfov']), tol)
            line += '  nominal: %s (max diff %.3f px)' % ('OK' if ok else 'NG', d)
        print(line)

    if args.save_first:
        pair = next(iter(reader), None)
        if pair is None:
            print('no usable pair to save')
        else:
            cv2.imwrite(args.save_first, np.hstack([pair.image1, pair.image2]))
            print('saved pair #%d (t1 %.3f, dt %.3f ms) -> %s'
                  % (pair.index, pair.t1, pair.dt * ms, args.save_first))

    if args.plot:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
        ax[0].hist(reader.dt * ms, bins=50)
        ax[0].set_xlabel('dt = t2 - t1 [ms]')
        ax[0].set_ylabel('pairs')
        for k, st in enumerate((reader.stamps1, reader.stamps2)):
            ax[1].hist(np.diff(np.sort(st)) * ms, bins=50, alpha=0.6, label='cam%d' % (k + 1))
        ax[1].set_xlabel('frame interval [ms]')
        ax[1].legend()
        fig.tight_layout()
        plt.show()

    reader.close()


if __name__ == '__main__':
    main()
