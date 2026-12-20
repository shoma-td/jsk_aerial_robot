"""Ground truth for EVALUATION ONLY (stage 1-4 onwards). Never feed it to the estimator.

ROS independent except read_ground_truth (rosbag, imported lazily).

Sources
-------
/<robot>/ground_truth : nav_msgs/Odometry from aerial_robot_hw_sim = pose of the
                        `fc` link (<baselink name="fc"/>) in the Gazebo world.
                        Note Simulation.yaml adds noise (pos 1 mm, rot 1 mrad).
scene planes          : the known geometry of stereo_poster.world (poster wall
                        front face, ground). Gives the true depth of every
                        pixel whose ray hits one of them.

Chain:  T_w_cam = T_w_fc (ground truth)  @  rig.T_fc_cam (design extrinsics)
"""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .rig import inv

# stereo_poster.world: poster_wall model at (0.5, 2.0, 0), box 4.0 x 0.02 x 2.0,
# link at z = 1.0  ->  front face y = 1.99, x in [-1.5, 2.5], z in [0, 2].
DEFAULT_GT = {
    'odom_topic': '/{robot}/ground_truth',
    'max_gap': 0.05,              # [s] refuse to interpolate over larger gaps
    'planes': [
        {'name': 'wall', 'point': [0.5, 1.99, 1.0], 'normal': [0.0, -1.0, 0.0],
         'bounds': {'x': [-1.5, 2.5], 'z': [0.0, 2.0]}},
        {'name': 'ground', 'point': [0.0, 0.0, 0.0], 'normal': [0.0, 0.0, 1.0],
         'bounds': {}},
    ],
}


def gt_config(cfg):
    """DEFAULT_GT overridden by the optional `ground_truth:` block of StereoCamera.yaml."""
    params = dict(DEFAULT_GT)
    params.update((cfg or {}).get('ground_truth') or {})
    return params


def pose_to_T(position, quat_xyzw):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(quat_xyzw).as_matrix()
    T[:3, 3] = position
    return T


# ----------------------------------------------------------------------
# pose track
# ----------------------------------------------------------------------
class GroundTruthTrack(object):
    """Time series of T_w_fc with interpolation (linear position, slerp rotation)."""

    def __init__(self, stamps, positions, quats_xyzw, max_gap=0.05):
        order = np.argsort(stamps)
        self.t = np.asarray(stamps, float)[order]
        self.p = np.asarray(positions, float).reshape(-1, 3)[order]
        q = np.asarray(quats_xyzw, float).reshape(-1, 4)[order]
        # drop duplicated stamps (Slerp needs strictly increasing times)
        keep = np.concatenate([[True], np.diff(self.t) > 0]) if len(self.t) else np.zeros(0, bool)
        self.t, self.p, q = self.t[keep], self.p[keep], q[keep]
        self.rot = Rotation.from_quat(q) if len(q) else None
        self._slerp = Slerp(self.t, self.rot) if len(self.t) >= 2 else None
        self.max_gap = max_gap

    def __len__(self):
        return len(self.t)

    def at(self, stamp):
        """T_w_fc at `stamp`, or None outside the track or across a gap > max_gap."""
        if self._slerp is None or not (self.t[0] <= stamp <= self.t[-1]):
            return None
        k = int(np.searchsorted(self.t, stamp))
        k0, k1 = max(k - 1, 0), min(k, len(self.t) - 1)
        if self.t[k1] - self.t[k0] > self.max_gap:
            return None
        T = np.eye(4)
        T[:3, :3] = self._slerp([stamp]).as_matrix()[0]
        T[:3, 3] = [np.interp(stamp, self.t, self.p[:, i]) for i in range(3)]
        return T

    def mean_between(self, t0, t1):
        """Average pose over [t0, t1] (reduces the simulated GT noise). None if empty."""
        sel = (self.t >= t0) & (self.t <= t1)
        if not np.any(sel):
            return None
        T = np.eye(4)
        T[:3, :3] = self.rot[np.flatnonzero(sel)].mean().as_matrix()
        T[:3, 3] = self.p[sel].mean(axis=0)
        return T


def read_ground_truth(bag, topic, start_time=None, end_time=None, max_gap=0.05, margin=1.0):
    """GroundTruthTrack from nav_msgs/Odometry messages (header stamps).

    The window (bag record times) is widened by `margin` seconds on both sides:
    images are recorded later than they are captured, so the capture stamps of
    the first images in a window precede the window start.
    """
    import rospy
    if start_time is not None:
        start_time = max(start_time - rospy.Duration(margin), rospy.Time(bag.get_start_time()))
    if end_time is not None:
        end_time = end_time + rospy.Duration(margin)
    ts, ps, qs = [], [], []
    for _, msg, _ in bag.read_messages(topics=[topic], start_time=start_time, end_time=end_time):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        ts.append(msg.header.stamp.to_sec())
        ps.append((p.x, p.y, p.z))
        qs.append((q.x, q.y, q.z, q.w))
    if not ts:
        raise RuntimeError('no ground truth on %s' % topic)
    return GroundTruthTrack(ts, ps, qs, max_gap)


def camera_poses(track1, track2, rig, stamp):
    """(T_w_c1, T_w_c2) at stamp, or (None, None)."""
    T1, T2 = track1.at(stamp), track2.at(stamp)
    if T1 is None or T2 is None:
        return None, None
    return T1 @ rig.T_fc1_cam1, T2 @ rig.T_fc2_cam2


# ----------------------------------------------------------------------
# scene geometry
# ----------------------------------------------------------------------
def _inside(Xw, bounds, tol=1e-6):
    ok = np.ones(len(Xw), bool)
    for axis, key in enumerate('xyz'):
        if key in bounds:
            lo, hi = bounds[key]
            ok &= (Xw[:, axis] >= lo - tol) & (Xw[:, axis] <= hi + tol)
    return ok


def ray_plane(origin, dirs, plane):
    """Ray parameter s (N,) where origin + s * dir hits the bounded plane; NaN if not."""
    n = np.asarray(plane['normal'], float)
    p0 = np.asarray(plane['point'], float)
    with np.errstate(invalid='ignore', divide='ignore'):
        s = ((p0 - origin) @ n) / (dirs @ n)
    s = np.where(np.isfinite(s) & (s > 0), s, np.nan)
    hit = origin + s[:, None] * dirs
    s[~_inside(np.nan_to_num(hit, nan=1e9), plane.get('bounds', {}))] = np.nan
    return s


def true_depth(xy, T_w_cam, planes):
    """True depth z (N,) of the scene along each normalized ray, and plane index (N,) (-1: none).

    With dir_cam = (x, y, 1), the ray parameter equals the depth z in the camera.
    """
    xy = np.asarray(xy, float).reshape(-1, 2)
    d_cam = np.column_stack([xy, np.ones(len(xy))])
    dirs = d_cam @ T_w_cam[:3, :3].T
    origin = T_w_cam[:3, 3]
    S = np.column_stack([ray_plane(origin, dirs, pl) for pl in planes]) if planes else np.zeros((len(xy), 0))
    label = np.full(len(xy), -1)
    depth = np.full(len(xy), np.nan)
    if S.shape[1]:
        anyhit = np.isfinite(S).any(axis=1)
        label[anyhit] = np.nanargmin(S[anyhit], axis=1)
        depth[anyhit] = np.nanmin(S[anyhit], axis=1)
    return depth, label


def plane_distance(Xw, planes, margin=0.05):
    """Signed distance (N,) of world points to the nearest plane, and its index (-1: none).

    Only planes whose bounds (enlarged by margin) contain the projected point count.
    Positive = on the side the normal points to (the camera side for the wall).
    """
    Xw = np.asarray(Xw, float).reshape(-1, 3)
    best = np.full(len(Xw), np.nan)
    label = np.full(len(Xw), -1)
    for i, pl in enumerate(planes):
        n = np.asarray(pl['normal'], float)
        n = n / np.linalg.norm(n)
        d = (Xw - np.asarray(pl['point'], float)) @ n
        foot = Xw - d[:, None] * n
        b = {k: (lo - margin, hi + margin) for k, (lo, hi) in pl.get('bounds', {}).items()}
        ok = _inside(foot, b) & ~(np.abs(d) >= np.abs(np.nan_to_num(best, nan=np.inf)))
        best[ok], label[ok] = d[ok], i
    return best, label


def relative_fc_pose(T_w_fc1, T_w_fc2):
    """Ground truth T_fc1_fc2 (compare with rig.T_fc1_fc2 / docking design)."""
    return inv(T_w_fc1) @ T_w_fc2


def robust_stats(e):
    """median, robust std (1.4826 MAD), p95 of |e|, count; NaNs ignored."""
    e = np.asarray(e, float)
    e = e[np.isfinite(e)]
    if len(e) == 0:
        return {'n': 0, 'median': np.nan, 'rstd': np.nan, 'p95_abs': np.nan}
    med = float(np.median(e))
    return {'n': len(e), 'median': med, 'rstd': float(1.4826 * np.median(np.abs(e - med))),
            'p95_abs': float(np.percentile(np.abs(e), 95))}
