"""Student functions for HW6: trajectories and integration in SE(3)."""

import numpy as np

from hw2.kin_func_skeleton import inverse_SE3, renormalize_SE3, se3_to_twist, twist_to_SE3


L1 = 0.57
L2 = 0.25
L3 = 0.20
L4 = 0.10
K = 0.5


def trajectory(t):
    """Return the chair-swing pose defined in the handout.

    Args:
        t: Scalar time in seconds, t >= 0.

    Returns:
        NumPy array with shape (4, 4), representing g_ab(t) in the ride
        frame.
    """
    spin = np.pi + t
    sway = -K * np.sin(t)
    lift = 0.1 * (1 - np.cos(t))
    rz = np.array([[np.cos(spin), -np.sin(spin), 0],
                   [np.sin(spin), np.cos(spin), 0],
                   [0, 0, 1]])
    rx = np.array([[1, 0, 0],
                   [0, np.cos(sway), -np.sin(sway)],
                   [0, np.sin(sway), np.cos(sway)]])
    rotation = rz @ rx
    position = (np.array([0, 0, L1 + lift]) + rz @ np.array([0, -L2, 0])
                - L3 * rotation[:, 2])
    pose = np.eye(4)
    pose[:3, :3] = rotation
    pose[:3, 3] = position
    return pose


def body_velocity(t):
    """Calculate the instantaneous body velocity of the chair swing.

    Args:
        t: Scalar time in seconds, t >= 0.

    Returns:
        NumPy array with shape (4, 4), representing the body velocity
        matrix in se(3). Analytically differentiate the full trajectory
        matrix, including its rotation, and compute the body velocity.

    inverse_SE3 from kin_func_skeleton inverts the pose.
    """
    spin = np.pi + t
    sway = -K * np.sin(t)
    spin_rate = 1.0
    sway_rate = -K * np.cos(t)
    lift_rate = 0.1 * np.sin(t)
    cs, ss = np.cos(spin), np.sin(spin)
    cx, sx = np.cos(sway), np.sin(sway)
    rz = np.array([[cs, -ss, 0], [ss, cs, 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    drz = spin_rate * np.array([[-ss, -cs, 0], [cs, -ss, 0], [0, 0, 0]])
    drx = sway_rate * np.array([[0, 0, 0], [0, -sx, -cx], [0, cx, -sx]])
    drotation = drz @ rx + rz @ drx
    dposition = (np.array([0, 0, lift_rate]) + drz @ np.array([0, -L2, 0])
                 - L3 * drotation[:, 2])
    pose = trajectory(t)
    pose_dot = np.zeros((4, 4))
    pose_dot[:3, :3] = drotation
    pose_dot[:3, 3] = dposition
    return inverse_SE3(pose) @ pose_dot


def euler_step(pose, velocity_hat, dt):
    """Advance an SE(3) pose with body velocity held constant for one step.

    Args:
        pose: NumPy array with shape (4, 4), the current pose.
        velocity_hat: NumPy array with shape (4, 4), a body velocity in se(3).
        dt: Nonnegative scalar timestep in seconds.

    Returns:
        NumPy array with shape (4, 4), the next SE(3) pose. Apply the
        exponential rigid-motion increment on the right of the current
        pose, as in Problem 4.

    se3_to_twist converts the velocity matrix to a vector. twist_to_SE3
    computes the rigid-motion increment over dt. Apply renormalize_SE3
    to the updated pose to correct floating-point drift in its rotation.
    """
    increment = twist_to_SE3(se3_to_twist(velocity_hat), dt)
    return renormalize_SE3(pose @ increment)
