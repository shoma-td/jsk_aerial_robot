"""ROS adapter for prealignment and position/attitude docking navigation.

Connector frames use parallel axes at mating, with X along the insertion axis.
The defaults are nominal root offsets; calibrated offsets can be supplied in YAML.
"""
import math
import threading
import numpy as np
import rospy
import tf
from aerial_robot_msgs.msg import FlightNav
from std_msgs.msg import Empty, UInt8

from beetle.docking_guidance import DockingConfig, DockingGuidance
from beetle.docking_reference import ReferenceConfig, FixedDockingReference

#for apriltag
from apriltag_ros.msg import AprilTagDetectionArray

def transform_matrix(translation, quaternion):
    matrix = tf.transformations.quaternion_matrix(quaternion)
    matrix[:3, 3] = translation
    return matrix

def pose_to_matrix(pose):
    p, q = pose.position, pose.orientation
    return transform_matrix([p.x, p.y, p.z], [q.x, q.y, q.z, q.w])


def connector_matrix(xyz, rpy):
    matrix = tf.transformations.euler_matrix(*rpy)
    matrix[:3, 3] = xyz
    if not np.all(np.isfinite(matrix)):
        raise ValueError('Invalid connector transform')
    return matrix


class DockingMotion:
    HOVER = 5

    def __init__(self, leader, follower, attach_dir=1):
        self.leader, self.follower = leader, follower
        self.direction = float(attach_dir)
        if self.direction not in (-1.0, 1.0):
            raise ValueError('attach_dir must be +1 or -1')
        defaults = DockingConfig()
        parameters = {}
        for name, value in vars(defaults).items():
            if name.endswith('angle_tolerance'):
                parameters[name] = math.radians(rospy.get_param('~docking/'+name+'_deg', math.degrees(value)))
            else:
                parameters[name] = rospy.get_param('~docking/'+name, value)
        self.guidance = DockingGuidance(DockingConfig(**parameters))
        # Test only: treat both aircraft as HOVER regardless of flight_state.
        self.skip_hover_check = rospy.get_param('~skip_hover_check', False)
        if self.skip_hover_check:
            rospy.logwarn('[Docking] HOVER check is DISABLED (test mode). Do not use in flight.')
        #self.world = rospy.get_param('~docking/world_frame', 'world')
        #self.baselink = rospy.get_param('~docking/baselink_frame', 'fc')
        self.leader_connector = connector_matrix(
            rospy.get_param('~docking/leader_connector_xyz', [self.direction*.26, 0, 0]),
            rospy.get_param('~docking/leader_connector_rpy', [0, 0, 0]))
        self.follower_connector = connector_matrix(
            rospy.get_param('~docking/follower_connector_xyz', [-self.direction*.26, 0, 0]),
            rospy.get_param('~docking/follower_connector_rpy', [0, 0, 0]))
        # for apriltag
        def tag_param(name, default):
            return rospy.get_param('~docking/tag/' + name, default)

        self.tag_id = tag_param('id', 0)
        self.max_tag_age = tag_param('max_age', 0.3)          # [s] これより古い検出は使わない
        self.filter_tau = tag_param('filter_tau', 0.15)       # [s] p, r のローパス時定数
        self.track_gain = tag_param('track_gain', 1.0)        # [1/s] (command - p) の補正ゲイン
        self.yaw_gain = tag_param('yaw_gain', 0.5)            # [1/s]
        self.max_speed = tag_param('max_speed', 0.15)         # [m/s] 軸ごとの上限
        self.max_yaw_rate = tag_param('max_yaw_rate', 0.2)    # [rad/s]

        # followerの接合面から見たカメラ光学座標系
        self.fc_cam = connector_matrix(tag_param('camera_xyz', [0.02, 0.0, 0.206]),
                                       tag_param('camera_rpy', [-1.570796, 0.0, 1.570796]))
        # leaderの接合面から見たタグ座標系
        # apriltag_ros のタグ座標系は x=右, y=上, z=タグ面からカメラ側
        self.lc_tag = connector_matrix(tag_param('tag_xyz', [-0.13, 0.0, 0.216]),
                                       tag_param('tag_rpy', [1.570796, 0.0, 1.570796]))
        self.lc_tag_inv = np.linalg.inv(self.lc_tag)
        self.root_fc_rot = self.follower_connector[:3, :3]

        reference_parameters = {}
        for name, value in vars(ReferenceConfig()).items():
            key = '~docking/reference/'+name
            reference_parameters[name] = (math.radians(rospy.get_param(key+'_deg', math.degrees(value)))
                                          if name == 'attitude_rate' else rospy.get_param(key, value))
        self.reference = FixedDockingReference(ReferenceConfig(**reference_parameters),
                                              self.leader_connector, self.follower_connector, self.direction)
        #self.listener = tf.TransformListener()
        self.publisher = rospy.Publisher(follower+'/uav/nav', FlightNav, queue_size=1)
        self.leader_publisher = rospy.Publisher(leader+'/uav/nav', FlightNav, queue_size=1)
        self.flight = {}
        self.command_lock = threading.RLock()
        self.started = False
        self.aborted = False
        self.holding = False
        #self.last_pose = None
        self.last_phase = None

        # for apriltag
        self.tag_lock = threading.Lock()
        self.cam_tag = None          # カメラ光学座標系から見たタグ（4x4）
        self.tag_time = None
        self.filtered = None         # (時刻, p, r) のフィルタ状態
        self.fc_lc_rot = np.eye(3)   # 直近の測定での、follower接合面から見たleader接合面の回転
        
        self.rate = rospy.Rate(40)
        self.subscribers = [rospy.Subscriber(robot+'/flight_state', UInt8, self.flight_cb, robot)
                            for robot in (leader, follower)]
        self.subscribers.append(rospy.Subscriber('/emergency_assembly_interuption', Empty, self.abort))
        self.subscribers.append(rospy.Subscriber('/tag_detections', AprilTagDetectionArray, self.tag_cb, queue_size=1))

    def tag_cb(self, msg):
        for detection in msg.detections:
            if self.tag_id not in detection.id:
                continue
            matrix = pose_to_matrix(detection.pose.pose.pose)
            if not np.all(np.isfinite(matrix)):
                return
            with self.tag_lock:
                self.cam_tag = matrix
                self.tag_time = rospy.Time.now()
            return

    def flight_cb(self, msg, robot):
        self.flight[robot] = msg.data

    def ready(self):
        good = self.skip_hover_check or all(self.flight.get(robot) == self.HOVER
                                            for robot in (self.leader, self.follower))
        if self.started and not good:
            self.abort(reason='left HOVER')
        elif not good and not self.aborted:
            rospy.logwarn_throttle(1, '[Docking] waiting for HOVER (5): flight_state %s=%s, %s=%s' %
                                   (self.leader, self.flight.get(self.leader),
                                    self.follower, self.flight.get(self.follower)))
        return good and not self.aborted

    def abort(self, _msg=None, reason='operator interruption'):
        with self.command_lock:
            if not self.aborted:
                rospy.logwarn('[Docking] aborted: %s', reason)
                self.aborted = True
                self.hold()

    def hold(self):
        """Remove the previous inward waypoint; do not send a far-away escape target."""
        #if self.holding or self.last_pose is None:
        if self.holding:
            return
        self.holding = True
        self.publish_velocity(np.zeros(3), 0.0, holding=True)

    def snapshot(self):
        with self.tag_lock:
            cam_tag, tag_time = self.cam_tag, self.tag_time
        if cam_tag is None or (rospy.Time.now() - tag_time).to_sec() > self.max_tag_age:
            self.filtered = None
            raise ValueError('no fresh tag detection')
        t = tag_time.to_sec()

        if self.filtered is not None and self.filtered[0] == t:
            _, p, r = self.filtered
            return p.copy(), p.copy(), r.copy()

        fc_lc = self.fc_cam @ cam_tag @ self.lc_tag_inv
        lc_fc = np.linalg.inv(fc_lc)
        if not np.all(np.isfinite(lc_fc)):
            self.filtered = None
            raise ValueError('non-finite tag pose')

        p = lc_fc[:3, 3].copy()
        p[0] *= self.direction
        r = np.array(tf.transformations.euler_from_matrix(lc_fc))

        if self.filtered is not None:
            t0, p0, r0 = self.filtered
            dt = t - t0
            if dt > 0:
                alpha = dt / (self.filter_tau + dt)
                p = p0 + alpha * (p - p0)
                angle_delta = (r - r0 + np.pi) % (2.0 * np.pi) - np.pi
                r = r0 + alpha * angle_delta
        self.filtered = (t, p.copy(), r.copy())
        self.fc_lc_rot = fc_lc[:3, :3].copy()
        return p.copy(), p.copy(), r.copy()


    # def snapshot(self):
    #     # Use one common TF timestamp without comparing it to the ground PC clock.
    #     frames = [self.leader+'/root', self.follower+'/root']
    #     stamp = min(self.listener.getLatestCommonTime(self.world, frame) for frame in frames)
    #     world_leader, world_follower = [transform_matrix(*self.listener.lookupTransform(self.world, frame, stamp))
    #                                     for frame in frames]
    #     baselinks = [transform_matrix(*self.listener.lookupTransform(
    #         robot+'/root', robot+'/'+self.baselink, stamp)) for robot in (self.leader, self.follower)]
    #     roots = (world_leader, world_follower)
    #     if not all(np.all(np.isfinite(matrix)) for matrix in (*roots, *baselinks)):
    #         raise ValueError('non-finite docking TF')
    #     self.last_pose = world_follower @ baselinks[1]
    #     if self.reference.frame is None:
    #         self.reference.capture(roots, baselinks)
    #         rospy.loginfo('[Docking] frozen interface reference xyz=%s yaw=%.1f deg',
    #                       self.reference.frame[:3, 3].tolist(),
    #                       math.degrees(tf.transformations.euler_from_matrix(self.reference.frame)[2]))
    #     position, trajectory, angles = self.reference.feedback(roots)
    #     return position, trajectory, angles, baselinks

    # def publish_pose(self, pose, velocity, holding=False):
    #     rpy = tf.transformations.euler_from_matrix(pose)
    #     msg = FlightNav()
    #     msg.header.stamp = rospy.Time.now()
    #     msg.control_frame = FlightNav.WORLD_FRAME
    #     msg.target = FlightNav.BASELINK
    #     # POS_VEL also explicitly exits waypoint velocity navigation and sets v=0 on hold.
    #     msg.pos_xy_nav_mode = msg.pos_z_nav_mode = FlightNav.POS_VEL_MODE
    #     msg.roll_nav_mode = msg.pitch_nav_mode = msg.yaw_nav_mode = FlightNav.POS_MODE
    #     msg.target_pos_x, msg.target_pos_y, msg.target_pos_z = pose[:3, 3]
    #     msg.target_vel_x, msg.target_vel_y, msg.target_vel_z = velocity
    #     msg.target_roll, msg.target_pitch, msg.target_yaw = rpy
    #     with self.command_lock:
    #         if not self.aborted or holding:
    #             self.publisher.publish(msg)

    # def publish_leader_attitude(self, root_baselink):
    #     msg = FlightNav()
    #     msg.header.stamp = rospy.Time.now()
    #     msg.control_frame = FlightNav.WORLD_FRAME
    #     msg.target = FlightNav.BASELINK
    #     # Preserve the leader's existing position target; only set attitude.
    #     msg.pos_xy_nav_mode = msg.pos_z_nav_mode = FlightNav.NO_NAVIGATION
    #     msg.roll_nav_mode = msg.pitch_nav_mode = msg.yaw_nav_mode = FlightNav.POS_MODE
    #     msg.target_roll, msg.target_pitch, msg.target_yaw = tf.transformations.euler_from_matrix(
    #         self.reference.leader_attitude(root_baselink))
    #     with self.command_lock:
    #         if not self.aborted:
    #             self.leader_publisher.publish(msg)

    def publish_velocity(self, velocity, yaw_rate, holding=False):
        velocity = np.clip(np.asarray(velocity, dtype=float), -self.max_speed, self.max_speed)
        yaw_rate = float(np.clip(yaw_rate, -self.max_yaw_rate, self.max_yaw_rate))
        if not (np.all(np.isfinite(velocity)) and np.isfinite(yaw_rate)):
            raise ValueError('non-finite velocity command')
        msg = FlightNav()
        msg.header.stamp = rospy.Time.now()
        msg.control_frame = FlightNav.LOCAL_FRAME
        msg.target = FlightNav.COG
        msg.pos_xy_nav_mode = msg.pos_z_nav_mode = FlightNav.VEL_MODE
        msg.target_vel_x, msg.target_vel_y, msg.target_vel_z = velocity
        msg.yaw_nav_mode = FlightNav.VEL_MODE
        msg.target_omega_z = yaw_rate
        with self.command_lock:
            if not self.aborted or holding:
                self.publisher.publish(msg) 

    def tick(self):
        if not self.ready():
            self.guidance.suspend()
            self.filtered = None
            self.rate.sleep()
            return 'aborted' if self.aborted else self.guidance.phase
        self.started = True
        try:
            position, trajectory, angles = self.snapshot()
        except (ValueError, np.linalg.LinAlgError) as exc:
            rospy.logwarn_throttle(1, '[Docking] holding for valid tag: %s' % exc)
            self.hold()
            self.guidance.suspend()
            self.rate.sleep()
            return self.guidance.phase
        if self.aborted:
            return 'aborted'
        now =rospy.Time.now().to_sec()
        phase = self.guidance.update(now, position, angles, trajectory)
        command = self.guidance.command
        v_body, yaw_rate = None, 0.0
        if command is not None:
            v_frame = self.guidance.velocity + self.track_gain * (command - position)
            v_frame[0] *= self.direction
            v_body = self.root_fc_rot @ (self.fc_lc_rot @ v_frame)
            yaw_rate = -self.yaw_gain * angles[2]
            self.publish_velocity(v_body, yaw_rate)
            self.holding = False
        if phase != self.last_phase:
            rospy.loginfo('[Docking] phase=%s gap=%.3f yz=%s relative_rpy_deg=%s', phase, position[0],
                          position[1:].tolist(), np.degrees(angles).tolist())
            self.last_phase = phase
        rospy.loginfo_throttle(.5, '[Docking] phase=%s gap=%.3f yz=%s relative_rpy_deg=%s target_xyz=%s axial_cmd=%.3f correction_locked=%s cmd_vel_body=%s yaw_rate=%.3f' %
                               (phase, position[0], position[1:].tolist(), np.degrees(angles).tolist(),
                                None if command is None else command.tolist(),
                                self.guidance.axial_velocity, self.guidance.correction_locked,
                                None if v_body is None else np.round(np.clip(v_body, -self.max_speed, self.max_speed), 3).tolist(),
                                yaw_rate))
        self.rate.sleep()
        return phase

    # def tick(self):
    #     if not self.ready():
    #         self.guidance.suspend()
    #         self.rate.sleep()
    #         return 'aborted' if self.aborted else self.guidance.phase
    #     self.started = True
    #     try:
    #         position, trajectory, angles, baselinks = self.snapshot()
    #     except (tf.Exception, ValueError, np.linalg.LinAlgError) as exc:
    #         rospy.logwarn_throttle(1, '[Docking] holding for valid TF: %s' % exc)
    #         self.hold()
    #         self.guidance.suspend()
    #         self.reference.suspend()
    #         self.rate.sleep()
    #         return self.guidance.phase
    #     if self.aborted:
    #         return 'aborted'
    #     now = rospy.Time.now().to_sec()
    #     previous = self.guidance.previous_time
    #     dt = 0.0 if previous is None else max(0.0, now-previous)
    #     phase = self.guidance.update(now, position, angles, trajectory)
    #     if self.guidance.command is not None:
    #         self.reference.update(dt)
    #         target_pose = self.reference.follower_pose(self.guidance.command, baselinks[1])
    #         feedforward = self.reference.world_velocity(self.guidance.velocity)
    #         self.publish_leader_attitude(baselinks[0])
    #         self.publish_pose(target_pose, feedforward)
    #         self.holding = False
    #     if phase != self.last_phase:
    #         rospy.loginfo('[Docking] phase=%s gap=%.3f yz=%s relative_rpy_deg=%s', phase, position[0],
    #                       position[1:].tolist(), np.degrees(angles).tolist())
    #         self.last_phase = phase
    #     rospy.loginfo_throttle(.5, '[Docking] phase=%s gap=%.3f yz=%s relative_rpy_deg=%s target_xyz=%s axial_cmd=%.3f target_fc_z=%.3f correction_locked=%s relative_vz=%.3f height_limited=%s' %
    #                            (phase, position[0], position[1:].tolist(), np.degrees(angles).tolist(),
    #                             self.guidance.command.tolist(), self.guidance.axial_velocity,
    #                             target_pose[2, 3], self.guidance.correction_locked,
    #                             self.guidance.height_correction.relative_velocity,
    #                             self.guidance.height_correction.integration_limited))
    #     self.rate.sleep()
    #     return phase
