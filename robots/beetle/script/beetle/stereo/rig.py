"""Rigid geometry of the two side cameras (leader = cam1, follower = cam2).

ROS independent: only numpy / SciPy / PyYAML.

Naming convention (used in every stereo module)
-----------------------------------------------
T_a_b : 4x4 pose of frame b expressed in frame a, i.e. X_a = T_a_b @ X_b.
        Same direction as `rosrun tf tf_echo a b`.
(R, t): the map X_c2 = R @ X_c1 + t (= T_c2_c1). Used for projection
        matrices and the essential matrix.

Docked geometry (design values, never TF ground truth):
    T_fc1_fc2 = inv(T_root1_fc1) @ C_leader @ inv(C_follower) @ T_root2_fc2 @ P
    T_c1_c2   = inv(T_fc1_cam1) @ T_fc1_fc2 @ T_fc2_cam2
where C_* are root -> connector transforms (same as DockingConfig) and P is an
optional perturbation expressed in the follower fc frame (sensitivity study).
"""
import copy

import numpy as np
import yaml
from scipy.spatial.transform import Rotation


# ----------------------------------------------------------------------
# SE(3) helpers
# ----------------------------------------------------------------------
def make_transform(xyz=(0.0, 0.0, 0.0), rpy=(0.0, 0.0, 0.0)):
    """URDF style: rpy = rotation about fixed X, then Y, then Z (radians).

    Lower-case 'xyz' in SciPy is extrinsic (fixed axes) and matches URDF;
    upper-case 'XYZ' would be intrinsic and is wrong here.
    """
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler('xyz', rpy).as_matrix()
    T[:3, 3] = xyz
    return T


def from_param(d):
    """{xyz: [...], rpy: [...]} or {xyz: [...], rpy_deg: [...]} -> 4x4."""
    d = d or {}
    xyz = d.get('xyz', [0.0, 0.0, 0.0])
    if 'rpy_deg' in d:
        rpy = np.deg2rad(d['rpy_deg'])
    else:
        rpy = d.get('rpy', [0.0, 0.0, 0.0])
    return make_transform(xyz, rpy)


def inv(T):
    """Inverse of a rigid transform (more stable than np.linalg.inv)."""
    R = T[:3, :3]
    Ti = np.eye(4)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ T[:3, 3]
    return Ti


def skew(t):
    return np.array([[0.0, -t[2], t[1]],
                     [t[2], 0.0, -t[0]],
                     [-t[1], t[0], 0.0]])


def rotation_angle_deg(R):
    """Rotation angle of R in degrees (0 for identity).

    Uses the rotation vector norm: arccos of the trace loses precision for
    small angles, which are exactly the ones we compare.
    """
    return float(np.degrees(Rotation.from_matrix(R).magnitude()))


def transform_error(T_est, T_ref):
    """(translation error [m], rotation error [deg]) between two poses."""
    D = inv(T_ref) @ T_est
    return float(np.linalg.norm(D[:3, 3])), rotation_angle_deg(D[:3, :3])


# ----------------------------------------------------------------------
# config helpers
# ----------------------------------------------------------------------
def _robot_extrinsics(cfg, robot):
    """(T_root_fc, T_fc_cam) for one robot, with per-robot overrides."""
    ext = cfg['extrinsics']
    ov = (ext.get('overrides') or {}).get(robot) or {}

    def get(key):
        return from_param(ov.get(key, ext[key]))

    T_root_fc = get('root_to_fc')
    T_fc_cam = get('fc_to_camera_link') @ get('camera_link_to_optical')
    return T_root_fc, T_fc_cam


def _connectors(cfg):
    """(C_leader, C_follower): root -> connector transforms of both robots."""
    dock = cfg.get('docking') or {}
    direction = float(cfg.get('direction', 1))
    C_l = from_param(dock.get('leader_connector',
                              {'xyz': [direction * 0.26, 0.0, 0.0]}))
    C_f = from_param(dock.get('follower_connector',
                              {'xyz': [-direction * 0.26, 0.0, 0.0]}))
    return C_l, C_f


def _docked_transform(cfg, T_root1_fc1, T_root2_fc2):
    C_l, C_f = _connectors(cfg)
    P = from_param((cfg.get('docking') or {}).get('perturbation'))
    return inv(T_root1_fc1) @ C_l @ inv(C_f) @ T_root2_fc2 @ P


def connector_pose(cfg, T_fc1_fc2):
    """Follower connector in the leader connector frame (T_lc_fcon) from T_fc1_fc2.

    This is the quantity the tag version's DockingMotion.snapshot() works with
    (`lc_fc` there). Identity when the robots are docked exactly as designed:
        T_lc_fcon = inv(C_l) @ T_root1_fc1 @ T_fc1_fc2 @ inv(T_root2_fc2) @ C_f
    """
    names = (cfg.get('leader', 'beetle1'), cfg.get('follower', 'beetle2'))
    T_root1_fc1, _ = _robot_extrinsics(cfg, names[0])
    T_root2_fc2, _ = _robot_extrinsics(cfg, names[1])
    C_l, C_f = _connectors(cfg)
    return inv(C_l) @ T_root1_fc1 @ np.asarray(T_fc1_fc2, float) @ inv(T_root2_fc2) @ C_f


def fc_from_connector(cfg, T_lc_fcon):
    """Inverse of connector_pose: T_fc1_fc2 from the connector relative pose."""
    names = (cfg.get('leader', 'beetle1'), cfg.get('follower', 'beetle2'))
    T_root1_fc1, _ = _robot_extrinsics(cfg, names[0])
    T_root2_fc2, _ = _robot_extrinsics(cfg, names[1])
    C_l, C_f = _connectors(cfg)
    return inv(T_root1_fc1) @ C_l @ np.asarray(T_lc_fcon, float) @ inv(C_f) @ T_root2_fc2


# ----------------------------------------------------------------------
# stereo rig
# ----------------------------------------------------------------------
class StereoRig(object):

    def __init__(self, cam1, cam2, T_fc1_cam1, T_fc2_cam2, T_fc1_fc2,
                 names=('beetle1', 'beetle2')):
        self.cam1 = cam1
        self.cam2 = cam2
        self.names = tuple(names)
        self.T_fc1_cam1 = np.asarray(T_fc1_cam1, dtype=float)
        self.T_fc2_cam2 = np.asarray(T_fc2_cam2, dtype=float)
        self.T_fc1_fc2 = np.asarray(T_fc1_fc2, dtype=float)
        self._update()

    def _update(self):
        self.T_c1_c2 = inv(self.T_fc1_cam1) @ self.T_fc1_fc2 @ self.T_fc2_cam2
        T_c2_c1 = inv(self.T_c1_c2)
        self.R = T_c2_c1[:3, :3]     # X_c2 = R X_c1 + t
        self.t = T_c2_c1[:3, 3]

    # ------------------------------------------------------------------
    # constructors
    # ------------------------------------------------------------------
    @classmethod
    def from_config(cls, cfg, cam1=None, cam2=None):
        """cfg: the dict under the top-level `stereo:` key."""
        names = (cfg.get('leader', 'beetle1'), cfg.get('follower', 'beetle2'))
        T_root1_fc1, T_fc1_cam1 = _robot_extrinsics(cfg, names[0])
        T_root2_fc2, T_fc2_cam2 = _robot_extrinsics(cfg, names[1])
        T_fc1_fc2 = _docked_transform(cfg, T_root1_fc1, T_root2_fc2)
        return cls(cam1, cam2, T_fc1_cam1, T_fc2_cam2, T_fc1_fc2, names)

    @classmethod
    def from_yaml(cls, path, cam1=None, cam2=None):
        with open(path) as f:
            cfg = yaml.safe_load(f)
        return cls.from_config(cfg['stereo'], cam1, cam2)

    def with_cameras(self, cam1, cam2):
        """Copy with intrinsics attached (e.g. after camera_info arrives)."""
        rig = copy.copy(self)
        rig.cam1, rig.cam2 = cam1, cam2
        return rig

    def with_docked_transform(self, T_fc1_fc2):
        rig = copy.copy(self)
        rig.T_fc1_fc2 = np.asarray(T_fc1_fc2, dtype=float)
        rig._update()
        return rig

    def with_perturbation(self, dxyz=(0.0, 0.0, 0.0), drpy_deg=(0.0, 0.0, 0.0)):
        """Docked transform with an extra error expressed in the follower fc frame."""
        P = make_transform(dxyz, np.deg2rad(drpy_deg))
        return self.with_docked_transform(self.T_fc1_fc2 @ P)

    # ------------------------------------------------------------------
    # stereo geometry
    # ------------------------------------------------------------------
    @property
    def baseline(self):
        return float(np.linalg.norm(self.t))

    @property
    def P1_norm(self):
        """3x4 projection for normalized coordinates of cam1: [I | 0]."""
        return np.hstack([np.eye(3), np.zeros((3, 1))])

    @property
    def P2_norm(self):
        """3x4 projection for normalized coordinates of cam2: [R | t]."""
        return np.hstack([self.R, self.t.reshape(3, 1)])

    @property
    def E(self):
        """Essential matrix: xy2_h^T E xy1_h = 0 for normalized homogeneous points."""
        return skew(self.t) @ self.R

    @property
    def F(self):
        """Fundamental matrix in (undistorted) pixels: uv2_h^T F uv1_h = 0."""
        self._require_cameras()
        return np.linalg.inv(self.cam2.K).T @ self.E @ np.linalg.inv(self.cam1.K)

    @property
    def P1(self):
        self._require_cameras()
        return self.cam1.K @ self.P1_norm

    @property
    def P2(self):
        self._require_cameras()
        return self.cam2.K @ self.P2_norm

    def _require_cameras(self):
        if self.cam1 is None or self.cam2 is None:
            raise RuntimeError('StereoRig has no intrinsics; use with_cameras()')

    # ------------------------------------------------------------------
    # camera <-> body conversion (used by stage 2 before DockingMotion)
    # ------------------------------------------------------------------
    def fc_from_camera(self, T_c1_c2):
        """Estimated camera relative pose -> T_fc1_fc2."""
        return self.T_fc1_cam1 @ T_c1_c2 @ inv(self.T_fc2_cam2)

    def camera_from_fc(self, T_fc1_fc2):
        """Body relative pose (e.g. ground truth) -> T_c1_c2."""
        return inv(self.T_fc1_cam1) @ T_fc1_fc2 @ self.T_fc2_cam2

    def __repr__(self):
        np_opts = dict(precision=4, suppress_small=True)
        return ('StereoRig(%s -> %s, baseline=%.4f m)\nT_c1_c2=\n%s'
                % (self.names[0], self.names[1], self.baseline,
                   np.array2string(self.T_c1_c2, **np_opts)))
