"""Position trajectory and basic arrival tests for prealignment and docking."""
from dataclasses import dataclass
import math
import numpy as np


@dataclass
class DockingConfig:
    prealign_gap: float = 0.15
    position_tolerance: float = 0.02
    prealign_angle_tolerance: float = math.radians(3.0)
    angle_tolerance: float = math.radians(8.6)
    approach_speed: float = 0.1
    near_approach_speed: float = 0.05
    approach_slowdown_distance: float = 0.15
    correction_speed: float = 0.02
    relative_correction_gain: float = 0.5
    y_position_filter_time: float = 0.1
    height_correction_gain: float = 0.2
    height_correction_speed: float = 0.01
    height_velocity_damping: float = 0.4
    height_velocity_filter_time: float = 0.25
    height_tracking_error_limit: float = 0.03
    contact_height_correction_limit: float = 0.01
    contact_lock_gap: float = 0.05
    slowdown_gain: float = 2.0
    insertion_depth: float = 0.05
    final_x_tolerance: float = 0.02
    final_y_tolerance: float = 0.02
    final_z_tolerance: float = 0.015

    def __post_init__(self):
        for name, value in vars(self).items():
            minimum_ok = value >= 0 if name == 'height_velocity_damping' else value > 0
            if not math.isfinite(value) or not minimum_ok:
                raise ValueError('Invalid docking parameter: %s' % name)


def move_towards(current, target, step):
    return current + np.clip(target-current, -step, step)


class RelativePositionCorrection:
    """Turn measured interface errors into bounded waypoint velocities.

    Integrating these velocities keeps position targets continuous and also
    corrects persistent aircraft tracking offsets, without moving the frame.
    """
    def __init__(self, gain):
        self.gain = gain

    def velocity(self, error, speed_limit):
        return np.clip(-self.gain*np.asarray(error), -np.asarray(speed_limit), speed_limit)


class DampedHeightCorrection:
    """Damp relative vertical motion and conditionally integrate the height target.

    Limits constrain additional motion, never drag a held target with feedback.
    The contact budget also bounds correction when contact makes both aircraft
    move together, so the follower's own tracking error may still be small.
    """
    def __init__(self, config):
        self.config = config
        self.contact_anchor = None
        self.reset_velocity()

    def reset_velocity(self):
        self.previous_error = None
        self.relative_velocity = 0.0
        self.integration_limited = False

    def update(self, command, error, actual, dt, contact=False, enabled=True):
        c = self.config
        self.integration_limited = False
        if dt > 0 and self.previous_error is not None:
            measured_velocity = (error-self.previous_error)/dt
            alpha = dt/(c.height_velocity_filter_time+dt)
            self.relative_velocity += alpha*(measured_velocity-self.relative_velocity)
        self.previous_error = error
        if contact and self.contact_anchor is None:
            self.contact_anchor = command
        if dt <= 0 or not enabled:
            return command
        velocity = np.clip(-c.height_correction_gain*error-
                           c.height_velocity_damping*self.relative_velocity,
                           -c.height_correction_speed, c.height_correction_speed)
        step = float(velocity*dt)
        lower = actual-c.height_tracking_error_limit
        upper = actual+c.height_tracking_error_limit
        if self.contact_anchor is not None:
            lower = max(lower, self.contact_anchor-c.contact_height_correction_limit)
            upper = min(upper, self.contact_anchor+c.contact_height_correction_limit)
        # Stop outward integration at a bound; allow motion back toward it.
        # If feedback moves beyond a bound, keep the existing target continuous.
        limited_step = (min(step, max(0.0, upper-command)) if step > 0 else
                        max(step, -max(0.0, command-lower)))
        self.integration_limited = abs(limited_step-step) > 1e-12
        return command+limited_step


class DockingGuidance:
    def __init__(self, config):
        self.config = config
        self.phase = 'prealign'
        self.command = None
        self.previous_time = None
        self.velocity = np.zeros(3)
        self.correction = RelativePositionCorrection(config.relative_correction_gain)
        self.height_correction = DampedHeightCorrection(config)
        self.filtered_y = None
        self.approach_goal_x = None
        self.correction_locked = False

    @property
    def axial_velocity(self):
        return float(self.velocity[0])

    def suspend(self):
        """Resume from the held aircraft position after unavailable TF, in the same phase."""
        self.command = None
        self.previous_time = None
        self.velocity[:] = 0.0
        self.filtered_y = None
        self.height_correction.reset_velocity()

    def axial_speed_limit(self, gap):
        """Reduce approach speed using measured separation, in fixed coordinates."""
        c = self.config
        if self.phase == 'prealign':
            return c.approach_speed
        # Continuous ramp: near speed inside the slowdown distance, rising
        # toward the far speed as the actual interface separation increases.
        return min(c.approach_speed,
                   c.near_approach_speed*max(1.0, gap/c.approach_slowdown_distance))

    def update(self, stamp, position, angles, trajectory_position):
        """Align relative position, then approach along a fixed insertion axis.

        stamp is the local control clock, not a comparison with remote TF time.
        """
        c = self.config
        p, r, q = (np.asarray(value, dtype=float) for value in
                   (position, angles, trajectory_position))
        if not np.all(np.isfinite(np.r_[stamp, p, r, q])):
            raise ValueError('Non-finite docking feedback')
        self.velocity[:] = 0.0
        if self.phase == 'complete':
            return self.phase
        dt = 0.0 if self.previous_time is None else max(0.0, stamp-self.previous_time)
        self.previous_time = stamp
        if self.filtered_y is None:
            self.filtered_y = float(p[1])
        elif dt > 0:
            alpha = dt/(c.y_position_filter_time+dt)
            self.filtered_y += alpha*(float(p[1])-self.filtered_y)
        if self.command is None:
            self.command = q.copy()
        angle_errors = np.abs((r+np.pi) % (2*np.pi)-np.pi)
        old_command = self.command.copy()
        if self.phase == 'prealign':
            error = p-np.array([c.prealign_gap, 0, 0])
            error[1] = self.filtered_y
            velocity = self.correction.velocity(error[:2], [c.approach_speed, c.correction_speed])
            self.command[:2] += velocity*dt
            arrived = (abs(p[0]-c.prealign_gap) < c.position_tolerance and
                       np.all(np.abs(p[1:]) < c.position_tolerance) and
                       np.all(angle_errors < c.prealign_angle_tolerance))
            if arrived:
                # Fix X once using the leader's current interface position,
                # not its potentially displaced position at initial capture.
                self.approach_goal_x = float(q[0]-p[0]-c.insertion_depth)
                self.phase = 'approach'
        else:
            aligned = (abs(p[1]) < c.final_y_tolerance and
                       abs(p[2]) < c.final_z_tolerance and
                       np.all(angle_errors < c.angle_tolerance))
            arrived = -c.insertion_depth <= p[0] < c.final_x_tolerance and aligned
            if arrived:
                self.command = q.copy()
                self.phase = 'complete'
                return self.phase
            if -c.insertion_depth <= p[0] <= c.contact_lock_gap and aligned:
                self.correction_locked = True
            old_x = self.command[0]
            speed = min(self.axial_speed_limit(p[0]),
                        c.slowdown_gain*abs(self.approach_goal_x-old_x))
            self.command[0] = move_towards(old_x, self.approach_goal_x, speed*dt)
            if not self.correction_locked:
                self.command[1] += self.correction.velocity(self.filtered_y, c.correction_speed)*dt
        contact = self.phase == 'approach' and p[0] <= c.contact_lock_gap
        self.command[2] = self.height_correction.update(
            self.command[2], p[2], q[2], dt, contact, enabled=not self.correction_locked)
        if dt > 0:
            self.velocity = (self.command-old_command)/dt
        return self.phase
