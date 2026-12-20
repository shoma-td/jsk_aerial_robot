"""Landmark map built from docked stereo pairs (stage 1-5), used by PnP in stage 2.

ROS independent: only numpy / OpenCV.

Map frame
---------
"map" = the leader camera optical frame (cam1) at the FIRST pair added
(keyframe 0). It is fixed to the scene, not to the robot: the leader drifts
while hovering, so every later pair is first localized against the map
(PnP of the leader image) and its points are transformed into the map frame.

Stage 2 will do the same for both cameras and take
    T_c1_c2 = inv(T_map_c1) @ T_map_c2,
which cancels the leader's own drift.

Fusion
------
Each landmark keeps an isotropic 1-sigma `sigma` (from the triangulation depth
sigma). A re-observation consistent with it (distance below a gate) is fused by
inverse-variance weighting and increments n_obs. Landmarks seen fewer than
min_obs times are dropped by result() / filtered().
"""
import json
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .features import StereoMatcher, match_descriptors
from .rig import inv
from .triangulation import DEFAULT_TRIANGULATION, sample_colors, triangulate

DEFAULT_MAP = {
    'min_obs': 3,                 # landmarks seen fewer times are dropped from the result
    'match_ratio': 0.8,           # ratio test for map <-> new pair descriptor matching
    'pnp_reproj_px': 2.0,         # RANSAC threshold of the leader localization
    'pnp_min_inliers': 20,        # fewer -> pair rejected ('lost')
    'fuse_gate_sigma': 3.0,       # fuse if distance < gate_sigma * combined sigma ...
    'fuse_gate_min_m': 0.01,      # ... or < this [m]
}


def map_config(cfg):
    """DEFAULT_MAP overridden by the optional `map:` block of StereoCamera.yaml."""
    params = dict(DEFAULT_MAP)
    params.update((cfg or {}).get('map') or {})
    return params


def _jsonable(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x


@dataclass
class LandmarkMap:
    X: np.ndarray                  # (N, 3) map frame [m]
    desc: np.ndarray               # (N, 128) float32 SIFT or (N, 32) uint8 ORB (leader view)
    sigma: np.ndarray              # (N,) isotropic 1-sigma [m]
    n_obs: np.ndarray              # (N,) number of fused observations
    color: np.ndarray              # (N, 3) uint8 BGR (visualization)
    meta: dict = field(default_factory=dict)

    @classmethod
    def empty(cls):
        return cls(np.zeros((0, 3)), np.zeros((0, 128), np.float32), np.zeros(0),
                   np.zeros(0, int), np.zeros((0, 3), np.uint8))

    def __len__(self):
        return self.X.shape[0]

    def select(self, mask):
        return LandmarkMap(self.X[mask], self.desc[mask], self.sigma[mask],
                           self.n_obs[mask], self.color[mask], dict(self.meta))

    def filtered(self, min_obs):
        return self.select(self.n_obs >= min_obs)

    def append(self, X, desc, sigma, color):
        n = len(X)
        self.X = np.vstack([self.X, X])
        desc = np.asarray(desc)
        if desc.dtype != np.uint8:
            desc = desc.astype(np.float32)
        self.desc = desc.copy() if len(self.desc) == 0 else np.vstack([self.desc, desc])
        self.sigma = np.concatenate([self.sigma, sigma])
        self.n_obs = np.concatenate([self.n_obs, np.ones(n, int)])
        self.color = np.vstack([self.color, np.asarray(color, np.uint8)])

    def transformed(self, T_new_map):
        """Points expressed in another frame (e.g. the current leader camera for rviz)."""
        X = self.X @ T_new_map[:3, :3].T + T_new_map[:3, 3]
        out = self.select(slice(None))
        out.X = X
        return out

    def save(self, path):
        np.savez_compressed(path, X=self.X, desc=self.desc, sigma=self.sigma,
                            n_obs=self.n_obs, color=self.color,
                            meta=np.array(json.dumps(_jsonable(self.meta))))

    @classmethod
    def load(cls, path):
        d = np.load(path, allow_pickle=False)
        meta = json.loads(str(d['meta']))
        for k in ('T_fc1_cam1', 'T_fc2_cam2', 'T_c1_c2', 'T_w_map'):
            if meta.get(k) is not None:
                meta[k] = np.array(meta[k])
        desc = d['desc'] if d['desc'].dtype == np.uint8 else d['desc'].astype(np.float32)
        return cls(d['X'], desc, d['sigma'], d['n_obs'],
                   d['color'], meta)


class StereoMapper(object):
    """Incremental map from docked stereo pairs.

        mapper = StereoMapper(rig, StereoMatcher(features_config(cfg)),
                              triangulation_config(cfg), map_config(cfg))
        for pair in pairs:
            info = mapper.add_pair(pair)
        lm = mapper.result()        # min_obs applied
        lm.save('map.npz')
    """

    def __init__(self, rig, matcher=None, tri_params=None, map_params=None):
        self.rig = rig
        self.matcher = matcher or StereoMatcher()
        self.tri_params = dict(DEFAULT_TRIANGULATION)
        self.tri_params.update(tri_params or {})
        self.params = dict(DEFAULT_MAP)
        self.params.update(map_params or {})
        self.map = LandmarkMap.empty()
        self.poses = []            # [(pair index, stamp, T_map_c1)] of accepted pairs
        self.n_pairs = 0

    # ------------------------------------------------------------------
    def process(self, pair, docked=True):
        """match + triangulate one pair. Returns (rig with intrinsics, good Triangulation)."""
        cam1 = pair.cam1 if pair.cam1 is not None else self.rig.cam1
        cam2 = pair.cam2 if pair.cam2 is not None else self.rig.cam2
        rig = self.rig.with_cameras(cam1, cam2)
        m = self.matcher.match_pair(pair, rig, docked=docked)
        tri = triangulate(m.inliers(), rig, self.tri_params)
        return rig, tri.good()

    def localize(self, xy1, desc1, fx):
        """PnP of leader observations (normalized xy1 + descriptors) against the map.

        Returns (T_map_c1 or None, idx_obs, idx_map, inlier mask over those pairs).
        """
        p = self.params
        empty = (None, np.zeros(0, int), np.zeros(0, int), np.zeros(0, bool))
        if len(self.map) == 0 or len(desc1) == 0:
            return empty
        io, im, _ = match_descriptors(desc1, self.map.desc, p['match_ratio'], True)
        if len(io) < max(6, p['pnp_min_inliers']):
            return empty[:1] + (io, im, np.zeros(len(io), bool))
        ok, rvec, tvec, inl = cv2.solvePnPRansac(
            self.map.X[im].reshape(-1, 1, 3), np.asarray(xy1)[io].reshape(-1, 1, 2),
            np.eye(3), None, iterationsCount=200,
            reprojectionError=p['pnp_reproj_px'] / fx, confidence=0.999,
            flags=cv2.SOLVEPNP_ITERATIVE)
        mask = np.zeros(len(io), bool)
        if not ok or inl is None or len(inl) < p['pnp_min_inliers']:
            return (None, io, im, mask)
        mask[inl.ravel()] = True
        # refine on inliers only
        rvec, tvec = cv2.solvePnPRefineLM(self.map.X[im[mask]].reshape(-1, 1, 3),
                                          np.asarray(xy1)[io[mask]].reshape(-1, 1, 2),
                                          np.eye(3), None, rvec, tvec)
        T_c1_map = np.eye(4)
        T_c1_map[:3, :3] = cv2.Rodrigues(rvec)[0]
        T_c1_map[:3, 3] = tvec.ravel()
        return inv(T_c1_map), io, im, mask

    def add_pair(self, pair, docked=True, update=True):
        """Localize the pair against the map and (if update) fuse / add its points.

        update=False only localizes (frozen map). Returns an info dict; info['status']
        is 'init', 'ok' or 'lost'.
        """
        p = self.params
        rig, good = self.process(pair, docked)
        info = {'index': pair.index, 'stamp': pair.stamp, 'n_good': len(good),
                'n_matched_map': 0, 'n_pnp_inliers': 0, 'n_fused': 0, 'n_added': 0,
                'T_map_c1': None, 'good': good}     # good: Triangulation in cam1 (display)
        gm = good.matches

        if len(self.map) == 0:
            if not update or len(good) < p['pnp_min_inliers']:
                info['status'] = 'lost'
                return info
            T = np.eye(4)
            self.map.append(good.X, gm.desc1, good.sigma_depth,
                            sample_colors(pair.image1, gm.uv1))
            self._accept(pair, T, info, n_added=len(good))
            info['status'] = 'init'
            return info

        T, io, im, inl = self.localize(gm.xy1, gm.desc1, rig.cam1.fx)
        info['n_matched_map'] = len(io)
        info['n_pnp_inliers'] = int(inl.sum())
        if T is None:
            info['status'] = 'lost'
            return info
        info['T_map_c1'] = T
        info['status'] = 'ok'
        if not update:
            return info

        Xn = good.X @ T[:3, :3].T + T[:3, 3]           # new points in the map frame
        # fuse re-observations
        o, mi = io[inl], im[inl]
        s_old, s_new = self.map.sigma[mi], good.sigma_depth[o]
        dist = np.linalg.norm(Xn[o] - self.map.X[mi], axis=1)
        gate = np.maximum(p['fuse_gate_sigma'] * np.hypot(s_old, s_new), p['fuse_gate_min_m'])
        f = dist <= gate
        o, mi, s_old, s_new = o[f], mi[f], s_old[f], s_new[f]
        w_old, w_new = 1.0 / s_old ** 2, 1.0 / s_new ** 2
        self.map.X[mi] = (w_old[:, None] * self.map.X[mi] + w_new[:, None] * Xn[o]) / (w_old + w_new)[:, None]
        self.map.sigma[mi] = 1.0 / np.sqrt(w_old + w_new)
        self.map.n_obs[mi] += 1
        # add points that did not match anything in the map
        new = np.ones(len(good), bool)
        new[io] = False
        self.map.append(Xn[new], gm.desc1[new], good.sigma_depth[new],
                        sample_colors(pair.image1, gm.uv1[new]))
        self._accept(pair, T, info, n_fused=int(f.sum()), n_added=int(new.sum()))
        return info

    def _accept(self, pair, T, info, n_fused=0, n_added=0):
        self.poses.append((pair.index, pair.stamp, T))
        self.n_pairs += 1
        info.update(T_map_c1=T, n_fused=n_fused, n_added=n_added, map_size=len(self.map))

    # ------------------------------------------------------------------
    def result(self, min_obs=None, extra_meta=None):
        """Filtered copy of the map with metadata for stage 2."""
        min_obs = self.params['min_obs'] if min_obs is None else min_obs
        lm = self.map.filtered(min_obs)
        lm.meta = {
            'frame': 'leader camera optical frame at the first accepted pair',
            'leader': self.rig.names[0], 'follower': self.rig.names[1],
            'T_fc1_cam1': self.rig.T_fc1_cam1, 'T_fc2_cam2': self.rig.T_fc2_cam2,
            'T_c1_c2': self.rig.T_c1_c2,
            'first_stamp': self.poses[0][1] if self.poses else None,
            'n_pairs': self.n_pairs, 'min_obs': min_obs,
            'n_before_filter': len(self.map),
            'params': {'map': self.params, 'triangulation': self.tri_params,
                       'features': self.matcher.params},
            'created': time.strftime('%Y-%m-%d %H:%M:%S'),
            'T_w_map': None,       # ground truth, filled by offline evaluation if known
        }
        lm.meta.update(extra_meta or {})
        return lm
