"""Feature detection, descriptor matching and epipolar filtering (stage 1-3).

ROS independent: only numpy / OpenCV.

Pipeline for one stereo pair
----------------------------
    detect (SIFT, each image)
      -> match_descriptors   (Lowe ratio test + mutual check)
      -> epipolar check      (Sampson distance with a GIVEN essential matrix E)
      -> disparity check     (optional, docked side-by-side rig only)

Nothing here assumes the docked pose except the optional disparity check:
the epipolar check works for any relative pose (R, t), e.g. a height offset
or a tilted follower, as long as E is given. When E is unknown (stage 2),
use detect + match_descriptors only and reject outliers with PnP RANSAC.

Units
-----
uv          : distorted pixels, as detected in the image.
xy          : undistorted normalized coordinates (CameraModel.undistort_points).
sampson_px  : Sampson distance in undistorted pixels = first-order estimate of
              the smallest total correction of both points (sqrt(du1^2 + dv1^2
              + du2^2 + dv2^2)) that makes the pair satisfy the epipolar
              constraint. A pure vertical offset d on a horizontal epipolar
              line gives d / sqrt(2).
disparity   : u1 - u2 in undistorted pixels (docked check only).
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

from .rig import rotation_angle_deg

# Note: no RANSAC essential-matrix estimate is offered as a diagnostic. With a
# planar scene (the poster wall) and a nearly pure translation (docked rig) it
# is degenerate: tested on the synthetic poster it was off by 17 deg / 82 deg.

DEFAULT_FEATURES = {
    'detector': 'sift',           # 'sift' (float descriptors) or 'orb' (binary, faster).
                                  # A map only works with the detector it was built with.
    'nfeatures': 2000,            # keep the strongest n keypoints (SIFT: 0 = all)
    'contrast_threshold': 0.04,   # SIFT default. Lower -> more keypoints on weak texture
    'orb_fast_threshold': 20,     # ORB corner threshold (OpenCV default 20)
    'orb_scale_factor': 1.2,      # ORB pyramid scale step
    'orb_levels': 8,              # ORB pyramid levels
    'ratio': 0.75,                # Lowe ratio test (best / second best distance)
    'mutual': True,               # keep only pairs that choose each other
    'epipolar_px': 1.0,           # Sampson distance threshold [px]
    'depth_range': [0.3, 10.0],   # [m] for the docked disparity check; null: off
}


def features_config(cfg):
    """DEFAULT_FEATURES overridden by the optional `features:` block of StereoCamera.yaml."""
    params = dict(DEFAULT_FEATURES)
    params.update((cfg or {}).get('features') or {})
    return params


# ----------------------------------------------------------------------
# detection
# ----------------------------------------------------------------------
@dataclass
class Features:
    """Keypoints of one image. Rows of every array correspond to each other."""
    uv: np.ndarray                 # (N, 2) distorted pixels
    desc: np.ndarray               # (N, 128) float32 SIFT or (N, 32) uint8 ORB descriptors
    size: np.ndarray               # (N,) keypoint diameter [px] (scale)
    angle: np.ndarray              # (N,) orientation [deg]
    response: np.ndarray           # (N,) detector strength

    def __len__(self):
        return self.uv.shape[0]

    @classmethod
    def empty(cls):
        return cls(np.zeros((0, 2)), np.zeros((0, 128), np.float32),
                   np.zeros(0), np.zeros(0), np.zeros(0))


def to_gray(img):
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


class FeatureDetector(object):
    """Thin wrapper around cv2.SIFT / cv2.ORB so that the rest of the code sees arrays only."""

    def __init__(self, nfeatures=2000, contrast_threshold=0.04, kind='sift',
                 orb_fast_threshold=20, orb_scale_factor=1.2, orb_levels=8):
        self.kind = str(kind).lower()
        if self.kind == 'sift':
            self.impl = cv2.SIFT_create(nfeatures=int(nfeatures),
                                        contrastThreshold=float(contrast_threshold))
        elif self.kind == 'orb':
            self.impl = cv2.ORB_create(nfeatures=int(nfeatures) or 2000,
                                       scaleFactor=float(orb_scale_factor),
                                       nlevels=int(orb_levels),
                                       fastThreshold=int(orb_fast_threshold))
        else:
            raise ValueError("features.detector must be 'sift' or 'orb', got %r" % kind)

    @classmethod
    def from_params(cls, params):
        """From a features_config() dict."""
        p = dict(DEFAULT_FEATURES)
        p.update(params or {})
        return cls(p['nfeatures'], p['contrast_threshold'], p['detector'],
                   p['orb_fast_threshold'], p['orb_scale_factor'], p['orb_levels'])

    def detect(self, img, mask=None):
        """img: BGR or gray uint8. mask: uint8, non-zero = search here."""
        kps, desc = self.impl.detectAndCompute(to_gray(img), mask)
        if desc is None or len(kps) == 0:
            return Features.empty()
        return Features(
            uv=np.array([k.pt for k in kps], dtype=float),
            desc=np.asarray(desc, dtype=np.uint8 if self.kind == 'orb' else np.float32),
            size=np.array([k.size for k in kps], dtype=float),
            angle=np.array([k.angle for k in kps], dtype=float),
            response=np.array([k.response for k in kps], dtype=float))


# ----------------------------------------------------------------------
# descriptor matching
# ----------------------------------------------------------------------
_POPCOUNT = np.array([bin(i).count('1') for i in range(256)], np.uint8)


def descriptor_distance(a, b):
    """Row-wise distance of two descriptor arrays of the same shape.

    float (SIFT): Euclidean. uint8 (binary, ORB): Hamming = number of differing bits.
    """
    if a.dtype == np.uint8:
        return _POPCOUNT[np.bitwise_xor(a, b)].sum(axis=1).astype(float)
    diff = a - b
    return np.sqrt(np.einsum('ij,ij->i', diff, diff))


def descriptor_norm(desc):
    return cv2.NORM_HAMMING if desc.dtype == np.uint8 else cv2.NORM_L2


def match_descriptors(desc1, desc2, ratio=0.75, mutual=True):
    """Indices (idx1, idx2) and descriptor distances of accepted matches.

    ratio : keep i only if  d(best) < ratio * d(second best)  among desc2.
    mutual: additionally require that desc1[i] is the best match of desc2[j].
    Result is sorted by idx1.
    """
    empty = (np.zeros(0, int), np.zeros(0, int), np.zeros(0))
    if len(desc1) == 0 or len(desc2) == 0:
        return empty
    bf = cv2.BFMatcher(descriptor_norm(desc1))
    idx1, idx2, dist = [], [], []
    for cand in bf.knnMatch(desc1, desc2, k=2):
        if len(cand) == 0:
            continue
        best = cand[0]
        # with only one candidate in desc2 there is nothing to compare with
        if len(cand) == 2 and not best.distance < ratio * cand[1].distance:
            continue
        idx1.append(best.queryIdx)
        idx2.append(best.trainIdx)
        dist.append(best.distance)
    if not idx1:
        return empty
    idx1, idx2, dist = np.array(idx1), np.array(idx2), np.array(dist)

    if mutual:
        back = bf.match(desc2, desc1)                 # best desc1 for every desc2
        best_of_2 = np.full(len(desc2), -1)
        for m in back:
            best_of_2[m.queryIdx] = m.trainIdx
        keep = best_of_2[idx2] == idx1
        idx1, idx2, dist = idx1[keep], idx2[keep], dist[keep]
    return idx1, idx2, dist


# ----------------------------------------------------------------------
# geometry checks
# ----------------------------------------------------------------------
def fundamental_from_essential(E, cam1, cam2):
    """F for undistorted pixels: uv2_h^T F uv1_h = 0."""
    return np.linalg.inv(cam2.K).T @ np.asarray(E, float) @ np.linalg.inv(cam1.K)


def sampson_distance(F, p1, p2):
    """Sampson distance (N,) of point pairs p1, p2 (N, 2) for x2^T F x1 = 0.

    The unit is that of p1 / p2: pass undistorted pixels with F to get pixels.
    """
    p1 = np.asarray(p1, float).reshape(-1, 2)
    p2 = np.asarray(p2, float).reshape(-1, 2)
    if p1.shape[0] == 0:
        return np.zeros(0)
    x1 = np.hstack([p1, np.ones((len(p1), 1))])
    x2 = np.hstack([p2, np.ones((len(p2), 1))])
    Fx1 = x1 @ F.T                      # rows: F x1  (epipolar line in image 2)
    Ftx2 = x2 @ F                       # rows: F^T x2 (epipolar line in image 1)
    e = np.sum(x2 * Fx1, axis=1)
    denom = Fx1[:, 0] ** 2 + Fx1[:, 1] ** 2 + Ftx2[:, 0] ** 2 + Ftx2[:, 1] ** 2
    return np.abs(e) / np.sqrt(np.maximum(denom, 1e-300))


def is_side_by_side(rig, max_rot_deg=2.0, max_off_axis=0.05):
    """True if R ~ I and t ~ along x, i.e. epipolar lines are ~horizontal."""
    t = rig.t / max(np.linalg.norm(rig.t), 1e-12)
    return (rotation_angle_deg(rig.R) <= max_rot_deg
            and np.hypot(t[1], t[2]) <= max_off_axis)


def docked_disparity_range(rig, depth_range):
    """(d_min, d_max) of u1 - u2 [px] for depths in depth_range [m].

    Only valid for a side-by-side rig (R ~ I, t ~ along x); raises otherwise,
    so it cannot be used by accident after separation.
    For X_c2 = X_c1 + t:  u1 - u2 = -fx * t_x / Z.
    """
    if not is_side_by_side(rig):
        raise ValueError('disparity check needs a side-by-side rig (docked state)')
    zmin, zmax = (float(z) for z in depth_range)
    k = -rig.cam1.fx * rig.t[0]
    lo, hi = sorted((k / zmax, k / zmin))
    return lo, hi


# ----------------------------------------------------------------------
# result
# ----------------------------------------------------------------------
@dataclass
class StereoMatches:
    """All descriptor matches of one pair plus the result of every check.

    Row k is one candidate pair. `inlier` = ok_epipolar & ok_disparity.
    Use .inliers() for the subset that goes to triangulation.
    """
    idx1: np.ndarray               # (M,) index into Features of image 1
    idx2: np.ndarray               # (M,) index into Features of image 2
    uv1: np.ndarray                # (M, 2) distorted pixels
    uv2: np.ndarray
    xy1: np.ndarray                # (M, 2) normalized, undistorted
    xy2: np.ndarray
    desc1: np.ndarray              # (M, 128) descriptors (map building / tracking)
    desc2: np.ndarray
    desc_dist: np.ndarray          # (M,) descriptor distance
    sampson_px: np.ndarray         # (M,) NaN if no E was given
    disparity: np.ndarray          # (M,) u1 - u2, undistorted pixels
    ok_epipolar: np.ndarray        # (M,) bool
    ok_disparity: np.ndarray       # (M,) bool (all True when the check is off)
    n_kp: tuple = (0, 0)           # keypoints in image 1 / 2
    params: dict = field(default_factory=dict)

    @property
    def inlier(self):
        return self.ok_epipolar & self.ok_disparity

    def __len__(self):
        return self.idx1.shape[0]

    def select(self, mask):
        """Copy with only the rows in mask (bool or index array)."""
        rows = {k: getattr(self, k)[mask] for k in _ROW_FIELDS}
        return StereoMatches(n_kp=self.n_kp, params=dict(self.params), **rows)

    def inliers(self):
        return self.select(self.inlier)

    def counts(self):
        """Survivors of each stage (each stage applied on top of the previous one)."""
        return {'kp1': self.n_kp[0], 'kp2': self.n_kp[1],
                'matched': len(self),
                'epipolar': int(np.sum(self.ok_epipolar)),
                'inlier': int(np.sum(self.inlier))}


_ROW_FIELDS = ('idx1', 'idx2', 'uv1', 'uv2', 'xy1', 'xy2', 'desc1', 'desc2',
               'desc_dist', 'sampson_px', 'disparity', 'ok_epipolar', 'ok_disparity')


# ----------------------------------------------------------------------
# pipeline
# ----------------------------------------------------------------------
class StereoMatcher(object):
    """detect -> match -> epipolar (-> disparity) for one stereo pair.

        matcher = StereoMatcher(features_config(cfg))
        m = matcher.match_pair(pair, rig, docked=True)
        good = m.inliers()
    """

    def __init__(self, params=None):
        self.params = dict(DEFAULT_FEATURES)
        self.params.update(params or {})
        self.detector = FeatureDetector.from_params(self.params)

    def match(self, img1, img2, cam1, cam2, E=None, disparity_range=None,
              mask1=None, mask2=None):
        """E: essential matrix with x2^T E x1 = 0 (None: skip the epipolar check).
        disparity_range: (d_min, d_max) of u1 - u2 [px] or None.
        """
        f1 = self.detector.detect(img1, mask1)
        f2 = self.detector.detect(img2, mask2)
        return self.match_features(f1, f2, cam1, cam2, E, disparity_range)

    def match_features(self, f1, f2, cam1, cam2, E=None, disparity_range=None):
        p = self.params
        idx1, idx2, dist = match_descriptors(f1.desc, f2.desc, p['ratio'], p['mutual'])
        uv1, uv2 = f1.uv[idx1], f2.uv[idx2]
        xy1, xy2 = cam1.undistort_points(uv1), cam2.undistort_points(uv2)
        # undistorted pixels: the space where F and disparity are defined
        q1, q2 = cam1.normalized_to_pixel(xy1), cam2.normalized_to_pixel(xy2)
        disparity = q1[:, 0] - q2[:, 0]

        if E is None:
            sampson = np.full(len(idx1), np.nan)
            ok_epi = np.ones(len(idx1), bool)
        else:
            sampson = sampson_distance(fundamental_from_essential(E, cam1, cam2), q1, q2)
            ok_epi = sampson <= p['epipolar_px']

        if disparity_range is None:
            ok_disp = np.ones(len(idx1), bool)
        else:
            lo, hi = disparity_range
            ok_disp = (disparity >= lo) & (disparity <= hi)

        used = dict(p, disparity_range=disparity_range, has_E=E is not None)
        return StereoMatches(idx1=idx1, idx2=idx2, uv1=uv1, uv2=uv2, xy1=xy1, xy2=xy2,
                             desc1=f1.desc[idx1], desc2=f2.desc[idx2], desc_dist=dist,
                             sampson_px=sampson, disparity=disparity,
                             ok_epipolar=ok_epi, ok_disparity=ok_disp,
                             n_kp=(len(f1), len(f2)), params=used)

    def match_pair(self, pair, rig, docked=False, E=None):
        """StereoPair + StereoRig. Intrinsics come from the pair (camera_info) if present.

        E defaults to rig.E, i.e. whatever relative pose the rig holds
        (docked design value, a perturbed one, or a predicted pose).
        docked=True also applies the disparity check (side-by-side rig only).
        """
        cam1 = pair.cam1 if pair.cam1 is not None else rig.cam1
        cam2 = pair.cam2 if pair.cam2 is not None else rig.cam2
        rig = rig.with_cameras(cam1, cam2)
        drange = None
        if docked and self.params.get('depth_range'):
            drange = docked_disparity_range(rig, self.params['depth_range'])
        return self.match(pair.image1, pair.image2, cam1, cam2,
                          rig.E if E is None else E, drange)


# ----------------------------------------------------------------------
# diagnostics
# ----------------------------------------------------------------------
def draw_matches(img1, img2, m, max_lines=400, show_rejected=True, seed=0):
    """Side by side image: inliers green, rejected candidates red."""
    h = max(img1.shape[0], img2.shape[0])

    def pad(img):
        img = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        return cv2.copyMakeBorder(img, 0, h - img.shape[0], 0, 0, cv2.BORDER_CONSTANT)

    canvas = np.hstack([pad(img1), pad(img2)])
    off = np.array([img1.shape[1], 0.0])
    rng = np.random.default_rng(seed)
    groups = [(~m.inlier, (0, 0, 255))] if show_rejected else []
    groups.append((m.inlier, (0, 255, 0)))
    for mask, color in groups:
        rows = np.flatnonzero(mask)
        if len(rows) > max_lines:
            rows = rng.choice(rows, max_lines, replace=False)
        for k in rows:
            a = tuple(int(round(v)) for v in m.uv1[k])
            b = tuple(int(round(v)) for v in m.uv2[k] + off)
            cv2.line(canvas, a, b, color, 1, cv2.LINE_AA)
            cv2.circle(canvas, a, 2, color, -1)
            cv2.circle(canvas, b, 2, color, -1)
    return canvas
