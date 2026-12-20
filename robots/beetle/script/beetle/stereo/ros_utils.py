"""Small ROS message helpers shared by the stereo nodes (needs ROS message packages)."""
import numpy as np
from geometry_msgs.msg import PoseStamped
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import Image, PointCloud2, PointField


def make_cloud(header, X, color=None):
    """PointCloud2 (x, y, z[, rgb]) from (N, 3) points and optional (N, 3) BGR uint8."""
    X = np.asarray(X, np.float32).reshape(-1, 3)
    fields = [PointField('x', 0, PointField.FLOAT32, 1),
              PointField('y', 4, PointField.FLOAT32, 1),
              PointField('z', 8, PointField.FLOAT32, 1)]
    if color is None:
        data, step = X, 12
    else:
        c = np.asarray(color, np.uint32).reshape(-1, 3)
        rgb = (c[:, 2] << 16) | (c[:, 1] << 8) | c[:, 0]          # BGR -> packed RGB
        data = np.zeros(len(X), dtype=[('xyz', np.float32, 3), ('rgb', np.uint32)])
        data['xyz'], data['rgb'] = X, rgb
        fields.append(PointField('rgb', 12, PointField.FLOAT32, 1))
        step = 16
    return PointCloud2(header=header, height=1, width=len(X), fields=fields,
                       is_bigendian=False, point_step=step, row_step=step * len(X),
                       data=data.tobytes(), is_dense=True)


def make_image(header, img):
    """sensor_msgs/Image (bgr8) without cv_bridge."""
    return Image(header=header, height=img.shape[0], width=img.shape[1], encoding='bgr8',
                 is_bigendian=0, step=img.shape[1] * 3, data=img.tobytes())


def make_pose(header, T):
    msg = PoseStamped(header=header)
    msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = (float(v) for v in T[:3, 3])
    q = Rotation.from_matrix(T[:3, :3]).as_quat()
    (msg.pose.orientation.x, msg.pose.orientation.y,
     msg.pose.orientation.z, msg.pose.orientation.w) = (float(v) for v in q)
    return msg


def pose_msg_to_T(pose):
    """geometry_msgs/Pose -> 4x4."""
    T = np.eye(4)
    q = pose.orientation
    T[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    T[:3, 3] = [pose.position.x, pose.position.y, pose.position.z]
    return T
