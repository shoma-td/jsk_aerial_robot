"""Move the follower to a commanded relative pose using the stereo estimate (stage 3).

ROS independent: numpy / SciPy. The ROS node is stereo_relative_motion_node.py.

What is measured by what
------------------------
relative pose follower <-> leader : ONLY the stereo estimate (stage 2),
                                    T_fc1_fc2 at the image capture time.
follower's own pose in its world   : its own odometry (uav/cog/odom), which
                                    every flying robot has. It is used only to
                                    turn "move by d in the leader frame" into a
                                    world-frame position target for FlightNav.
No ground truth is used for control.

Command (position mode, world frame)
------------------------------------
    d_fc1   = p_target - p_est                       (follower fc, in leader fc)
    R_w_fc1 = R_w_f(t_img) @ R_fc1_fc2_est^T         (leader orientation via the estimate)
    target  = p_w_f(t_img) + clip(R_w_fc1 @ d_fc1, max_step_m)
    yaw     = yaw_w_f(t_img) + clip(yaw_target - yaw_est, max_yaw_step_deg)
Using the follower pose at the IMAGE time (not "now") compensates the image
latency for a static leader. Recomputing the target from every new estimate
closes the loop; max_step_m bounds how far a single (possibly wrong) estimate
can send the robot.

Targets
-------
Given like the docking snapshot: follower connector in the leader connector
frame, [gap_x, gap_y, gap_z, yaw_deg], gap_x multiplied by `direction`
(frame 'connector', default), or directly T_fc1_fc2 xyz + yaw (frame 'fc').
"""
from dataclasses import dataclass, field

import numpy as np

from .rig import connector_pose, fc_from_connector, make_transform

DEFAULT_MOTION = {
    'tolerance_m': 0.02,          # position error to count as reached
    'yaw_tolerance_deg': 2.0,
    'hold_s': 3.0,                # stay within tolerance this long -> next target
    'max_step_m': 0.10,           # per command, distance of the target from the follower
    'max_yaw_step_deg': 10.0,
    'estimate_timeout_s': 1.0,    # older estimate -> no new command (last target is kept)
    'target_timeout_s': 40.0,     # give up a target after this long
    'min_gap_m': 0.15,            # connector gap x below this: refused target / abort
    'rate_hz': 5.0,
}


def motion_config(cfg):
    """DEFAULT_MOTION overridden by the optional `motion:` block of StereoCamera.yaml."""
    params = dict(DEFAULT_MOTION)
    params.update((cfg or {}).get('motion') or {})
    return params


def wrap(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def yaw_of(R):
    return float(np.arctan2(R[1, 0], R[0, 0]))


def target_transform(cfg, target, frame='connector'):
    """[x, y, z, yaw_deg] -> T_fc1_fc2 target."""
    x, y, z, yaw_deg = (float(v) for v in target)
    if frame == 'connector':
        direction = float(cfg.get('direction', 1))
        return fc_from_connector(cfg, make_transform((x * direction, y, z),
                                                     (0.0, 0.0, np.radians(yaw_deg))))
    if frame == 'fc':
        return make_transform((x, y, z), (0.0, 0.0, np.radians(yaw_deg)))
    raise ValueError('frame must be connector or fc: %s' % frame)


def connector_gap(cfg, T_fc1_fc2):
    """[gap_x * direction, gap_y, gap_z, yaw_deg] as in the docking snapshot."""
    T = connector_pose(cfg, T_fc1_fc2)
    p = T[:3, 3].copy()
    p[0] *= float(cfg.get('direction', 1))
    return np.array([p[0], p[1], p[2], np.degrees(yaw_of(T[:3, :3]))])


@dataclass
class MotionCommand:
    position: np.ndarray           # world target for FlightNav (follower cog)
    yaw: float                     # world yaw target [rad]
    error_fc1: np.ndarray          # p_target - p_est in the leader fc frame [m]
    yaw_error: float               # relative yaw error [rad]
    limited: bool = False          # step was clipped

    @property
    def error_norm(self):
        return float(np.linalg.norm(self.error_fc1))


def compute_command(T_est, T_target, T_w_follower, max_step_m=0.10, max_yaw_step_deg=10.0):
    """One position command. T_est / T_target: T_fc1_fc2. T_w_follower: own odometry at t_img."""
    d_fc1 = T_target[:3, 3] - T_est[:3, 3]
    R_w_fc1 = T_w_follower[:3, :3] @ T_est[:3, :3].T
    d_w = R_w_fc1 @ d_fc1
    n = np.linalg.norm(d_w)
    limited = n > max_step_m
    if limited:
        d_w = d_w * (max_step_m / n)
    yaw_err = wrap(yaw_of(T_target[:3, :3]) - yaw_of(T_est[:3, :3]))
    step = float(np.clip(yaw_err, -np.radians(max_yaw_step_deg), np.radians(max_yaw_step_deg)))
    return MotionCommand(position=T_w_follower[:3, 3] + d_w,
                         yaw=wrap(yaw_of(T_w_follower[:3, :3]) + step),
                         error_fc1=d_fc1, yaw_error=yaw_err,
                         limited=bool(limited or abs(step) < abs(yaw_err)))


@dataclass
class TargetResult:
    index: int
    target: list                   # as given ([x, y, z, yaw_deg])
    status: str                    # 'reached' | 'timeout'
    t_start: float                 # start of the hold window (image stamps)
    t_end: float
    est_error_m: float             # estimated error at the end
    est_yaw_error_deg: float
    extra: dict = field(default_factory=dict)


class RelativeMotionController(object):
    """Target sequence state machine (no ROS). Call update() at rate_hz.

    update(now, estimate, T_w_follower) with
        estimate     : (stamp, T_fc1_fc2) of the newest stereo estimate, or None
        T_w_follower : follower odometry pose AT estimate stamp, or None
    returns (action, payload):
        ('move', MotionCommand) | ('hold', reason) | ('abort', reason) | ('done', results)
    """

    def __init__(self, cfg, targets, frame='connector', params=None):
        self.cfg = cfg
        self.params = motion_config(cfg)
        self.params.update(params or {})
        self.targets = [list(map(float, t)) for t in targets]
        self.frame = frame
        for t in self.targets:
            gap = t[0] if frame == 'connector' else connector_gap(cfg, target_transform(cfg, t, frame))[0]
            if gap < self.params['min_gap_m']:
                raise ValueError('target %s: connector gap %.3f < min_gap_m %.3f (use stage 4 '
                                 'for docking)' % (t, gap, self.params['min_gap_m']))
        self.T_targets = [target_transform(cfg, t, frame) for t in self.targets]
        self.index = 0
        self.t_target_start = None
        self.reached_since = None
        self.results = []

    @property
    def done(self):
        return self.index >= len(self.targets)

    def current_target(self):
        return None if self.done else self.targets[self.index]

    def _next(self, status, t_start, t_end, cmd):
        self.results.append(TargetResult(
            self.index, self.targets[self.index], status, t_start, t_end,
            cmd.error_norm if cmd else float('nan'),
            float(np.degrees(cmd.yaw_error)) if cmd else float('nan')))
        self.index += 1
        self.t_target_start = None
        self.reached_since = None

    def update(self, now, estimate, T_w_follower):
        p = self.params
        if self.done:
            return 'done', self.results
        if self.t_target_start is None:
            self.t_target_start = now
        if now - self.t_target_start > p['target_timeout_s']:
            self._next('timeout', self.t_target_start, now, None)
            return self.update(now, estimate, T_w_follower)
        if estimate is None or T_w_follower is None:
            self.reached_since = None
            return 'hold', 'no estimate'
        stamp, T_est = estimate
        if now - stamp > p['estimate_timeout_s']:
            self.reached_since = None
            return 'hold', 'estimate %.2f s old' % (now - stamp)
        if connector_gap(self.cfg, T_est)[0] < 0.5 * p['min_gap_m']:
            return 'abort', 'estimated connector gap below %.3f m' % (0.5 * p['min_gap_m'])

        cmd = compute_command(T_est, self.T_targets[self.index], T_w_follower,
                              p['max_step_m'], p['max_yaw_step_deg'])
        inside = (cmd.error_norm < p['tolerance_m']
                  and abs(np.degrees(cmd.yaw_error)) < p['yaw_tolerance_deg'])
        if not inside:
            self.reached_since = None
        elif self.reached_since is None:
            self.reached_since = stamp
        elif stamp - self.reached_since >= p['hold_s']:
            self._next('reached', self.reached_since, stamp, cmd)
            if self.done:
                return 'done', self.results
        return 'move', cmd
