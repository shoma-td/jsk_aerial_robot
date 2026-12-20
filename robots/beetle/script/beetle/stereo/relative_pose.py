"""Relative pose of the two cameras after separation, from the landmark map (stage 2).

ROS independent: numpy / OpenCV / SciPy.

Idea
----
Both cameras are localized INDEPENDENTLY against the same landmark map (built
docked in stage 1-5) with PnP:
    T_map_c1 (leader), T_map_c2 (follower)  ->  T_c1_c2 = inv(T_map_c1) @ T_map_c2
The map frame cancels out, so the leader's own drift since mapping does not
matter. Nothing assumes the cameras are side by side any more: height
differences, tilt and yaw are all part of the 6-DoF PnP result.

Tracking
--------
Each camera keeps its previous pose as the prediction. Map points are
projected with it and matched only to keypoints within search_radius_px
("guided matching"): fewer wrong matches and robust to repeated texture.
If there is no prediction, or guided matching yields too few PnP inliers,
the camera falls back to global descriptor matching against the whole map.

Output for docking (stage 3/4)
------------------------------
RelativePose.snapshot() returns (p, p, r) in the same convention as the tag
version of DockingMotion.snapshot(): position of the follower connector in the
leader connector frame (x multiplied by `direction`) and its rpy.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import itertools
from typing import Optional

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .features import FeatureDetector, Features, descriptor_distance, match_descriptors
from .rig import connector_pose, inv, transform_error

DEFAULT_TRACKING = {
    'search_radius_px': 30.0,     # guided matching window around the predicted projection
    'guided_ratio': 0.85,         # ratio test among the keypoints inside the window
    'global_ratio': 0.8,          # ratio test for global matching against the whole map
    'pnp_reproj_px': 2.0,         # RANSAC threshold
    'min_inliers': 20,            # fewer -> camera 'lost'
    'min_guided_inliers': 40,     # fewer after guided matching -> retry globally
    'min_inlier_fraction': 0.5,   # guided inliers < this * previous frame's -> also try
                                  # global matching and keep the result with more inliers
    'max_jump_m': 0.10,           # allowed change of the relative pose between estimates:
    'max_jump_deg': 10.0,         #   max(max_jump, max_speed * dt), else rejected as 'jump'
    'max_speed_mps': 1.0,         #   (dt = time since the last accepted estimate)
    'max_rate_dps': 60.0,
    'max_gap_s': 1.0,             # the jump check only applies within this time gap
}


def tracking_config(cfg):
    """DEFAULT_TRACKING overridden by the optional `tracking:` block of StereoCamera.yaml."""
    params = dict(DEFAULT_TRACKING)
    params.update((cfg or {}).get('tracking') or {})
    return params


def snapshot_values(T_lc_fcon, direction=1.0):
    """(p, q=p, r) like the tag DockingMotion.snapshot(): p[0] *= direction, r = rpy."""
    p = np.asarray(T_lc_fcon, float)[:3, 3].copy()
    p[0] *= direction
    r = Rotation.from_matrix(np.asarray(T_lc_fcon, float)[:3, :3]).as_euler('xyz')
    return p, p.copy(), r


# ----------------------------------------------------------------------
# single camera against the map
# ----------------------------------------------------------------------
@dataclass
class CameraPose:
    T_map_cam: Optional[np.ndarray]    # None if lost
    status: str                        # 'tracked' | 'global' | 'lost'
    n_kp: int = 0
    n_matches: int = 0
    n_inliers: int = 0
    reproj_rms_px: float = float('nan')
    uv: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))      # inlier keypoints
    idx_map: np.ndarray = field(default_factory=lambda: np.zeros(0, int))  # their landmarks

    @property
    def ok(self):
        return self.T_map_cam is not None


class MapLocalizer(object):
    """PnP of one image against a LandmarkMap, with guided matching when a prediction exists."""

    def __init__(self, landmarks, params=None, detector=None):
        self.lm = landmarks
        self.params = dict(DEFAULT_TRACKING)
        self.params.update(params or {})
        self.detector = detector or FeatureDetector()

    def localize(self, image, cam, T_pred=None, prev_inliers=0):
        """image: BGR/gray array or precomputed Features. T_pred: predicted T_map_cam or None.

        prev_inliers: inliers of this camera in the previous frame. A sudden drop
        means the prediction was off (fast motion) and guided matching may have
        locked onto a wrong pose, so global matching is tried as well.
        """
        p = self.params
        f = image if isinstance(image, Features) else self.detector.detect(image)
        if len(f) == 0 or len(self.lm) == 0:
            return CameraPose(None, 'lost', n_kp=len(f))
        tracked = None
        if T_pred is not None:
            ikp, imap = self.guided_matches(f, cam, T_pred)
            tracked = self._solve(f, cam, ikp, imap, T_pred, 'tracked')
            if (tracked.ok and tracked.n_inliers >= p['min_guided_inliers']
                    and tracked.n_inliers >= p['min_inlier_fraction'] * prev_inliers):
                return tracked
        ikp, imap, _ = match_descriptors(f.desc, self.lm.desc, p['global_ratio'], True)
        glob = self._solve(f, cam, ikp, imap, None, 'global')
        if tracked is not None and tracked.ok and tracked.n_inliers >= glob.n_inliers:
            return tracked
        return glob

    def guided_matches(self, f, cam, T_pred):
        """Match each map point projected with T_pred to keypoints within the search radius.

        Returns (keypoint indices, map indices), one-to-one.
        """
        p = self.params
        T_cam_map = inv(T_pred)
        Xc = self.lm.X @ T_cam_map[:3, :3].T + T_cam_map[:3, 3]
        uv = cam.project(Xc)
        vis = np.flatnonzero(cam.in_image(uv, margin=-p['search_radius_px']))
        if len(vis) == 0:
            return np.zeros(0, int), np.zeros(0, int)
        tree = cKDTree(f.uv)
        cands = tree.query_ball_point(uv[vis], p['search_radius_px'])
        # all (map point, keypoint) candidate pairs as flat arrays, vectorized
        # (a Python loop over map points took ~120 ms per image)
        counts = np.fromiter((len(c) for c in cands), int, len(cands))
        if counts.sum() == 0:
            return np.zeros(0, int), np.zeros(0, int)
        group = np.repeat(np.arange(len(vis)), counts)          # index into vis
        kp_all = np.fromiter(itertools.chain.from_iterable(cands), int, counts.sum())
        # per pair, no BLAS: a matrix product here starts OpenBLAS threads that
        # fight with the two camera threads (measured 2x slower overall)
        d = descriptor_distance(f.desc[kp_all], self.lm.desc[vis[group]])
        # per map point: best and second best keypoint
        order = np.lexsort((d, group))
        group_sorted = group[order]
        first = np.flatnonzero(np.r_[True, group_sorted[1:] != group_sorted[:-1]])
        best = order[first]
        has_second = counts[group_sorted[first]] >= 2
        second = order[np.minimum(first + 1, len(order) - 1)]
        ok = ~has_second | (d[best] < p['guided_ratio'] * d[second])
        best = best[ok]
        kp, mp, dist = kp_all[best], vis[group[best]], d[best]
        if len(kp) == 0:
            return np.zeros(0, int), np.zeros(0, int)
        # one keypoint may be the best for several map points: keep the closest descriptor
        order = np.argsort(dist)
        _, first = np.unique(kp[order], return_index=True)
        keep = order[first]
        return kp[keep], mp[keep]

    def _solve(self, f, cam, ikp, imap, T_guess, status):
        p = self.params
        n = len(ikp)
        lost = CameraPose(None, 'lost', n_kp=len(f), n_matches=n)
        if n < max(6, p['min_inliers']):
            return lost
        obj = self.lm.X[imap].reshape(-1, 1, 3)
        xy = cam.undistort_points(f.uv[ikp]).reshape(-1, 1, 2)
        kwargs = {}
        if T_guess is not None:
            T_cg = inv(T_guess)
            kwargs = dict(rvec=cv2.Rodrigues(T_cg[:3, :3])[0].copy(),
                          tvec=T_cg[:3, 3].reshape(3, 1).copy(), useExtrinsicGuess=True)
        ok, rvec, tvec, inl = cv2.solvePnPRansac(
            obj, xy, np.eye(3), None, iterationsCount=200,
            reprojectionError=p['pnp_reproj_px'] / cam.fx, confidence=0.999,
            flags=cv2.SOLVEPNP_ITERATIVE, **kwargs)
        if not ok or inl is None or len(inl) < p['min_inliers']:
            return lost
        inl = inl.ravel()
        rvec, tvec = cv2.solvePnPRefineLM(obj[inl], xy[inl], np.eye(3), None, rvec, tvec)
        T_cam_map = np.eye(4)
        T_cam_map[:3, :3] = cv2.Rodrigues(rvec)[0]
        T_cam_map[:3, 3] = tvec.ravel()
        Xc = self.lm.X[imap[inl]] @ T_cam_map[:3, :3].T + T_cam_map[:3, 3]
        err = np.linalg.norm(cam.project(Xc) - f.uv[ikp[inl]], axis=1)
        return CameraPose(inv(T_cam_map), status, n_kp=len(f), n_matches=n,
                          n_inliers=len(inl), reproj_rms_px=float(np.sqrt(np.nanmean(err ** 2))),
                          uv=f.uv[ikp[inl]], idx_map=imap[inl])


# ----------------------------------------------------------------------
# both cameras
# ----------------------------------------------------------------------
@dataclass
class RelativePose:
    index: int
    stamp: float
    status: str                        # 'ok' | 'lost1' | 'lost2' | 'lost' | 'jump'
    cam1: CameraPose
    cam2: CameraPose
    T_c1_c2: Optional[np.ndarray] = None
    T_fc1_fc2: Optional[np.ndarray] = None
    T_lc_fcon: Optional[np.ndarray] = None    # follower connector in leader connector frame
    direction: float = 1.0

    @property
    def ok(self):
        return self.status == 'ok'

    def snapshot(self):
        """(p, q=p, r) for DockingMotion, or ValueError like the tag version."""
        if not self.ok or self.T_lc_fcon is None:
            raise ValueError('no valid stereo relative pose (%s)' % self.status)
        return snapshot_values(self.T_lc_fcon, self.direction)


class RelativePoseEstimator(object):
    """Per stereo pair: localize both cameras against the map and combine.

        est = RelativePoseEstimator(LandmarkMap.load(path), rig, cfg)
        for pair in pairs:
            rp = est.estimate(pair)
            if rp.ok:
                p, q, r = rp.snapshot()
    """

    def __init__(self, landmarks, rig, cfg=None, tracking_params=None, feature_params=None):
        self.rig = rig
        self.cfg = cfg
        self.direction = float((cfg or {}).get('direction', 1))
        self.params = tracking_config(cfg)
        self.params.update(tracking_params or {})
        fp = dict((cfg or {}).get('features') or {})
        fp.update(feature_params or {})
        # one localizer (own detector) per camera: the two cameras run in parallel
        # threads, and OpenCV releases the GIL during detection and PnP
        self.localizers = [MapLocalizer(landmarks, self.params, FeatureDetector.from_params(fp))
                           for _ in range(2)]
        if len(landmarks) and (self.localizers[0].detector.kind == 'orb') != (
                landmarks.desc.dtype == np.uint8):
            raise ValueError('map descriptors (%s) do not match features.detector=%s: '
                             'rebuild the map with the same detector'
                             % (landmarks.desc.dtype, self.localizers[0].detector.kind))
        self.localizer = self.localizers[0]
        self.pool = ThreadPoolExecutor(max_workers=2)
        self.reset()

    def reset(self):
        """Forget the predictions (next pair uses global matching for both cameras)."""
        self.T_pred = [None, None]
        self.prev_inliers = [0, 0]
        self.last = None            # (stamp, T_c1_c2) of the last accepted estimate

    def estimate(self, pair):
        cam1 = pair.cam1 if pair.cam1 is not None else self.rig.cam1
        cam2 = pair.cam2 if pair.cam2 is not None else self.rig.cam2
        jobs = [self.pool.submit(loc.localize, img, cam, T, n)
                for loc, img, cam, T, n in zip(self.localizers, (pair.image1, pair.image2),
                                               (cam1, cam2), self.T_pred, self.prev_inliers)]
        poses = [job.result() for job in jobs]
        for k, cp in enumerate(poses):
            self.T_pred[k] = cp.T_map_cam          # None when lost -> global next time
            self.prev_inliers[k] = cp.n_inliers
        rp = RelativePose(pair.index, pair.stamp, 'ok', poses[0], poses[1],
                          direction=self.direction)
        if not poses[0].ok or not poses[1].ok:
            rp.status = 'lost' if not (poses[0].ok or poses[1].ok) else (
                'lost1' if not poses[0].ok else 'lost2')
            return rp

        T_c1_c2 = inv(poses[0].T_map_cam) @ poses[1].T_map_cam
        gap = pair.stamp - self.last[0] if self.last is not None else None
        if gap is not None and gap <= self.params['max_gap_s']:
            p = self.params
            dt, dr = transform_error(T_c1_c2, self.last[1])
            if (dt > max(p['max_jump_m'], p['max_speed_mps'] * gap)
                    or dr > max(p['max_jump_deg'], p['max_rate_dps'] * gap)):
                rp.status = 'jump'
                self.T_pred = [None, None]          # re-acquire globally
                self.prev_inliers = [0, 0]
                return rp
        self.last = (pair.stamp, T_c1_c2)
        rp.T_c1_c2 = T_c1_c2
        rp.T_fc1_fc2 = self.rig.fc_from_camera(T_c1_c2)
        if self.cfg is not None:
            rp.T_lc_fcon = connector_pose(self.cfg, rp.T_fc1_fc2)
        return rp
