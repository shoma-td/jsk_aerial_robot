"""Pinhole camera model shared by stereo mapping (stage 1) and PnP (stage 2).

ROS independent: only numpy / OpenCV / PyYAML.

Conventions
-----------
uv : (N, 2) float pixel coordinates, distorted (as they appear in the image).
     OpenCV convention: the centre of the top-left pixel is (0, 0).
xy : (N, 2) float normalized coordinates (x/z, y/z) in the optical frame,
     undistorted. Everything after feature detection works in xy, so only this
     class has to know about K and D.
X  : (N, 3) float points in the camera optical frame (z forward, x right, y down).
"""
import numpy as np
import cv2
import yaml

SUPPORTED_DISTORTION = ('plumb_bob', 'rational_polynomial')


class CameraModel(object):

    def __init__(self, K, D=None, width=0, height=0, frame_id=''):
        self.K = np.asarray(K, dtype=float).reshape(3, 3)
        if D is None or len(D) == 0:
            D = np.zeros(5)
        self.D = np.asarray(D, dtype=float).ravel()
        self.width = int(width)
        self.height = int(height)
        self.frame_id = frame_id

    # ------------------------------------------------------------------
    # constructors
    # ------------------------------------------------------------------
    @classmethod
    def from_camera_info(cls, msg):
        """sensor_msgs/CameraInfo (duck typed, so a bag message works too)."""
        model = msg.distortion_model or 'plumb_bob'
        if model not in SUPPORTED_DISTORTION:
            raise ValueError('unsupported distortion_model: %s' % model)
        return cls(K=msg.K, D=msg.D, width=msg.width, height=msg.height,
                   frame_id=msg.header.frame_id)

    @classmethod
    def from_yaml(cls, path, frame_id=''):
        """camera_calibration (cameracalibrator.py) output format."""
        with open(path) as f:
            c = yaml.safe_load(f)
        model = c.get('distortion_model', 'plumb_bob')
        if model not in SUPPORTED_DISTORTION:
            raise ValueError('unsupported distortion_model: %s' % model)
        return cls(K=c['camera_matrix']['data'],
                   D=c['distortion_coefficients']['data'],
                   width=c['image_width'], height=c['image_height'],
                   frame_id=frame_id or c.get('camera_name', ''))
    
    # you may change the center of projection (cx, cy) without changing the distortion coefficients
    @classmethod
    def from_hfov(cls, width, height, hfov, frame_id=''):
        """Nominal model with the same formula as gazebo_ros_camera."""
        f = width / (2.0 * np.tan(hfov / 2.0))
        K = [[f, 0.0, (width + 1) / 2.0],
             [0.0, f, (height + 1) / 2.0],
             [0.0, 0.0, 1.0]]
        return cls(K=K, D=None, width=width, height=height, frame_id=frame_id)

    # ------------------------------------------------------------------
    # accessors
    # ------------------------------------------------------------------
    @property
    def fx(self):
        return self.K[0, 0]

    @property
    def fy(self):
        return self.K[1, 1]

    @property
    def cx(self):
        return self.K[0, 2]

    @property
    def cy(self):
        return self.K[1, 2]

    @property
    def has_distortion(self):
        return bool(np.any(self.D != 0.0))

    # ------------------------------------------------------------------
    # geometry
    # ------------------------------------------------------------------
    def undistort_points(self, uv):
        """Distorted pixels uv (N,2) -> undistorted normalized xy (N,2)."""
        uv = np.asarray(uv, dtype=float).reshape(-1, 1, 2)
        if uv.shape[0] == 0:
            return np.zeros((0, 2))
        if not self.has_distortion:
            # exact and cheap: invert K only
            pts = uv.reshape(-1, 2)
            y = (pts[:, 1] - self.cy) / self.fy
            x = (pts[:, 0] - self.cx - self.K[0, 1] * y) / self.fx
            return np.stack([x, y], axis=1)
        # the default cv2.undistortPoints does only 5 iterations, which is not
        # enough near the image border with strong distortion
        criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-10)
        xy = cv2.undistortPointsIter(uv, self.K, self.D, None, None, criteria)
        return xy.reshape(-1, 2)

    def normalized_to_pixel(self, xy):
        """Undistorted normalized xy (N,2) -> undistorted pixels (N,2) (display only)."""
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        u = self.fx * xy[:, 0] + self.K[0, 1] * xy[:, 1] + self.cx
        v = self.fy * xy[:, 1] + self.cy
        return np.stack([u, v], axis=1)

    def project(self, X, min_depth=1e-6):
        """Points X (N,3) in the optical frame -> distorted pixels uv (N,2).

        Points with z <= min_depth are returned as NaN.
        """
        X = np.asarray(X, dtype=float).reshape(-1, 3)
        uv = np.full((X.shape[0], 2), np.nan)
        front = X[:, 2] > min_depth
        if np.any(front):
            p, _ = cv2.projectPoints(X[front].reshape(-1, 1, 3),
                                     np.zeros(3), np.zeros(3), self.K, self.D)
            uv[front] = p.reshape(-1, 2)
        return uv

    def in_image(self, uv, margin=0.0):
        """Mask of pixels inside the image, at least `margin` px from the border."""
        uv = np.asarray(uv, dtype=float).reshape(-1, 2)
        with np.errstate(invalid='ignore'):
            return (np.isfinite(uv).all(axis=1)
                    & (uv[:, 0] >= margin) & (uv[:, 0] <= self.width - 1 - margin)
                    & (uv[:, 1] >= margin) & (uv[:, 1] <= self.height - 1 - margin))

    # ------------------------------------------------------------------
    # consistency checks
    # ------------------------------------------------------------------
    def intrinsics_difference(self, other):
        """Max |difference| of fx, fy, cx, cy in pixels."""
        a = np.array([self.fx, self.fy, self.cx, self.cy])
        b = np.array([other.fx, other.fy, other.cx, other.cy])
        return float(np.max(np.abs(a - b)))

    def check_against(self, other, tol_px=0.5):
        """(ok, diff_px). Also requires the same image size."""
        diff = self.intrinsics_difference(other)
        same_size = (self.width, self.height) == (other.width, other.height)
        return (diff <= tol_px and same_size), diff

    def __repr__(self):
        return ('CameraModel(%s %dx%d fx=%.2f fy=%.2f cx=%.2f cy=%.2f D=%s)'
                % (self.frame_id, self.width, self.height,
                   self.fx, self.fy, self.cx, self.cy, np.round(self.D, 4).tolist()))
