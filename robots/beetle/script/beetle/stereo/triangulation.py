"""Triangulation of stereo matches with per-point quality checks (stage 1-4).

ROS independent: only numpy / OpenCV.

Input is a StereoMatches (features.py) and a StereoRig holding the relative
pose (R, t) with X_c2 = R X_c1 + t. Output points are in the cam1 optical
frame. Nothing assumes the docked pose: any (R, t) with a non-zero baseline
works (docked design value, ground truth, or an estimate).

Checks per point (all must pass for `ok`)
------------------------------------------
cheirality : in front of both cameras
depth      : cam1 depth (z) inside depth_range
reproj     : reprojection error in both images <= reproj_px (undistorted px)
parallax   : angle between the two viewing rays >= min_parallax_deg
             (small angle = depth is poorly constrained)

sigma_depth is the first-order 1-sigma depth uncertainty when the cam2 point
moves by sigma_px ALONG its epipolar line (the only direction that changes the
depth, i.e. sigma_px of disparity noise). It is computed numerically by
re-triangulating with a tiny shift, so it is exact for any (R, t). For the
docked rig it equals Z^2 * sigma_px / (f * baseline).
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

DEFAULT_TRIANGULATION = {
    'optimal': True,              # cv2.correctMatches before DLT (Hartley-Sturm)
    'reproj_px': 1.0,
    'min_parallax_deg': 0.5,
    'depth_range': [0.3, 10.0],   # [m]
    'sigma_px': 0.5,              # assumed image noise for sigma_depth
}


def triangulation_config(cfg):
    """DEFAULT_TRIANGULATION overridden by the optional `triangulation:` block."""
    params = dict(DEFAULT_TRIANGULATION)
    params.update((cfg or {}).get('triangulation') or {})
    return params


def correct_matches(E, xy1, xy2):
    """Move each pair by the minimum amount so that it satisfies x2^T E x1 = 0.

    E plays the role of F for normalized coordinates. Returns corrected copies.
    """
    xy1 = np.asarray(xy1, float).reshape(-1, 2)
    xy2 = np.asarray(xy2, float).reshape(-1, 2)
    if len(xy1) == 0:
        return xy1.copy(), xy2.copy()
    c1, c2 = cv2.correctMatches(np.asarray(E, float), xy1.reshape(1, -1, 2), xy2.reshape(1, -1, 2))
    return c1.reshape(-1, 2), c2.reshape(-1, 2)


def triangulate_normalized(xy1, xy2, R, t):
    """Linear (DLT) triangulation. Returns X (N, 3) in cam1; NaN where degenerate."""
    xy1 = np.asarray(xy1, float).reshape(-1, 2)
    xy2 = np.asarray(xy2, float).reshape(-1, 2)
    if len(xy1) == 0:
        return np.zeros((0, 3))
    P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = np.hstack([np.asarray(R, float), np.asarray(t, float).reshape(3, 1)])
    Xh = cv2.triangulatePoints(P1, P2, xy1.T, xy2.T)       # (4, N)
    w = Xh[3]
    X = np.full((len(xy1), 3), np.nan)
    good = np.abs(w) > 1e-12
    X[good] = (Xh[:3, good] / w[good]).T
    return X


@dataclass
class Triangulation:
    """Triangulated points, row-aligned with `matches`."""
    X: np.ndarray                  # (N, 3) cam1 optical frame [m]
    depth1: np.ndarray             # (N,) z in cam1
    depth2: np.ndarray             # (N,) z in cam2
    reproj_px: np.ndarray          # (N,) max reprojection error of both images
    parallax_deg: np.ndarray       # (N,)
    sigma_depth: np.ndarray        # (N,) [m]
    ok_cheirality: np.ndarray
    ok_depth: np.ndarray
    ok_reproj: np.ndarray
    ok_parallax: np.ndarray
    matches: object = None         # StereoMatches with the same rows
    params: dict = field(default_factory=dict)

    @property
    def ok(self):
        return self.ok_cheirality & self.ok_depth & self.ok_reproj & self.ok_parallax

    def __len__(self):
        return self.X.shape[0]

    def select(self, mask):
        rows = {k: getattr(self, k)[mask] for k in _TRI_FIELDS}
        m = self.matches.select(mask) if self.matches is not None else None
        return Triangulation(matches=m, params=dict(self.params), **rows)

    def good(self):
        return self.select(self.ok)

    def counts(self):
        """Survivors, each check applied on top of the previous ones."""
        c = self.ok_cheirality
        d = c & self.ok_depth
        r = d & self.ok_reproj
        return {'input': len(self), 'cheirality': int(c.sum()), 'depth': int(d.sum()),
                'reproj': int(r.sum()), 'parallax': int((r & self.ok_parallax).sum())}


_TRI_FIELDS = ('X', 'depth1', 'depth2', 'reproj_px', 'parallax_deg', 'sigma_depth',
               'ok_cheirality', 'ok_depth', 'ok_reproj', 'ok_parallax')


def triangulate(matches, rig, params=None):
    """Triangulate StereoMatches with the relative pose held by rig.

    Use matches.inliers() as input if the epipolar / disparity checks should
    also apply. Reprojection errors are measured against the ORIGINAL
    (uncorrected) normalized points, converted to pixels with each camera's fx.
    """
    p = dict(DEFAULT_TRIANGULATION)
    p.update(params or {})
    R, t = rig.R, rig.t
    xy1, xy2 = matches.xy1, matches.xy2
    if p['optimal'] and len(xy1):
        c1, c2 = correct_matches(rig.E, xy1, xy2)
    else:
        c1, c2 = xy1, xy2
    X = triangulate_normalized(c1, c2, R, t)
    X2 = X @ R.T + t                                   # cam2 frame

    with np.errstate(invalid='ignore', divide='ignore'):
        depth1, depth2 = X[:, 2], X2[:, 2]
        e1 = np.linalg.norm(X[:, :2] / depth1[:, None] - xy1, axis=1) * rig.cam1.fx
        e2 = np.linalg.norm(X2[:, :2] / depth2[:, None] - xy2, axis=1) * rig.cam2.fx
        reproj = np.maximum(e1, e2)

        C2 = rig.T_c1_c2[:3, 3]                        # cam2 centre in cam1
        r1, r2 = X, X - C2
        cosang = np.sum(r1 * r2, axis=1) / (np.linalg.norm(r1, axis=1) * np.linalg.norm(r2, axis=1))
        parallax = np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))
        sigma = _depth_sigma(c1, c2, rig, p['sigma_px'])

        finite = np.isfinite(X).all(axis=1)
        ok_ch = finite & (depth1 > 0) & (depth2 > 0)
        zmin, zmax = p['depth_range']
        ok_depth = finite & (depth1 >= zmin) & (depth1 <= zmax)
        ok_reproj = finite & (reproj <= p['reproj_px'])
        ok_par = finite & (parallax >= p['min_parallax_deg'])

    return Triangulation(X=X, depth1=depth1, depth2=depth2, reproj_px=reproj,
                         parallax_deg=parallax, sigma_depth=sigma,
                         ok_cheirality=ok_ch, ok_depth=ok_depth, ok_reproj=ok_reproj,
                         ok_parallax=ok_par, matches=matches, params=p)


def _depth_sigma(c1, c2, rig, sigma_px, step_px=1e-2):
    """|d depth1 / d (shift of the cam2 point along its epipolar line)| * sigma_px."""
    if len(c1) == 0:
        return np.zeros(0)
    h1 = np.column_stack([c1, np.ones(len(c1))])
    line = h1 @ rig.E.T                              # epipolar lines in image 2
    d = np.column_stack([-line[:, 1], line[:, 0]])
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    step = step_px / rig.cam2.fx
    Zp = triangulate_normalized(c1, c2 + step * d, rig.R, rig.t)[:, 2]
    Zm = triangulate_normalized(c1, c2 - step * d, rig.R, rig.t)[:, 2]
    return np.abs(Zp - Zm) / 2.0 * (sigma_px / step_px)        # central difference


def sample_colors(img, uv):
    """BGR color (N, 3) uint8 at pixel positions (nearest pixel, clipped)."""
    uv = np.asarray(uv, float).reshape(-1, 2)
    if len(uv) == 0:
        return np.zeros((0, 3), np.uint8)
    h, w = img.shape[:2]
    u = np.clip(np.round(uv[:, 0]).astype(int), 0, w - 1)
    v = np.clip(np.round(uv[:, 1]).astype(int), 0, h - 1)
    c = img[v, u]
    if c.ndim == 1:
        c = np.repeat(c[:, None], 3, axis=1)
    return c.astype(np.uint8)
