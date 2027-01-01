"""Operational-space impedance realised through the native position servos.

The ADROIT hand does not accept a torque command. Each actuator is an affine
position servo. With the benchmark gains the joint torque is

.. math:: \\tau_i = k_i (u_i - q_i),

where :math:`q_i` is the joint angle, :math:`u_i` is the commanded target and
:math:`k_i > 0` is the position gain. Joint damping is the only rate feedback
inside the actuator. An impedance law written in task space therefore has to be
converted into a target :math:`u` before the plant can execute it.

Task-space spring and damper
----------------------------
Let :math:`p(q) \\in \\mathbb{R}^3` be a fingertip position in the palm frame
and let :math:`p_d` be the desired position. The task error and task velocity
are

.. math:: e = p_d - p, \\qquad v = J(q)\\,\\dot q,

with :math:`J = \\partial p / \\partial q` the fingertip Jacobian of that digit.
A translational impedance asks the contact to behave like a spring and a damper,

.. math:: F = K e - D v,

where :math:`K` and :math:`D` are positive scalars, in N/m and N·s/m. The force
points toward the target and opposes the current pad velocity. The equivalent
joint torque follows from virtual work, :math:`\\tau^\\top \\dot q = F^\\top v`,
so

.. math:: \\tau = J^\\top F.

Because the digit is redundant, a posture term can be added in the null space
of :math:`J`. With :math:`J^{+}` the damped pseudoinverse,

.. math:: \\tau \\leftarrow \\tau + (I - J^{+} J)\\bigl(-k_n (q - q_{\\mathrm{ref}})\\bigr).

Servo inversion
---------------
The position servo produces torque :math:`k_i (u_i - q_i)`. Setting that equal
to the desired joint torque and solving for the target gives

.. math:: u_i = q_i + \\tau_i / k_i.

The target is then clipped to the native actuator range. This is an
approximation: the servo has no commanded damping of its own, and clipping
discards torque the joint cannot request. It is nevertheless the impedance law
the unmodified plant can execute.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .kinematics import damped_pseudoinverse

#: Default task stiffness, in N/m. Sized so a 5 mm error asks for 0.4 N,
#: which is inside the contact forces measured on the retained pen.
DEFAULT_STIFFNESS = 80.0
#: Default task damping, in N·s/m.
DEFAULT_DAMPING = 1.5
#: Null-space posture gain, in N·m/rad.
DEFAULT_POSTURE_GAIN = 0.04


@dataclass(frozen=True)
class ImpedanceCommand:
    """One impedance update for a single digit."""

    targets: np.ndarray
    force_n: np.ndarray
    error_m: float
    saturated: bool


def impedance_targets(
    plant,
    digit: str,
    target_local: np.ndarray,
    *,
    reference: np.ndarray | None = None,
    stiffness: float = DEFAULT_STIFFNESS,
    damping: float = DEFAULT_DAMPING,
    posture_gain: float = DEFAULT_POSTURE_GAIN,
) -> ImpedanceCommand:
    """Return servo targets that realise the task-space impedance."""
    frame = plant.palm_frame()
    position = plant.tip_position(digit, frame)
    error = np.asarray(target_local, dtype=float) - position
    jacobian = plant.tip_jacobian(digit, frame)
    velocity = jacobian @ plant.data.qvel[plant.digit_dofs[digit]]
    force = stiffness * error - damping * velocity
    torque = jacobian.T @ force
    angles = plant.digit_angles(digit)
    if reference is not None and posture_gain > 0.0:
        inverse = damped_pseudoinverse(jacobian)
        null_space = np.eye(jacobian.shape[1]) - inverse @ jacobian
        torque = torque + null_space @ (-posture_gain * (angles - np.asarray(reference)))
    gains = plant.position_gain[plant.digit_actuators[digit]]
    raw = angles + torque / gains
    limits = plant.digit_limits(digit)
    targets = np.clip(raw, limits[:, 0], limits[:, 1])
    return ImpedanceCommand(
        targets=targets,
        force_n=force,
        error_m=float(np.linalg.norm(error)),
        saturated=bool(np.any(targets != raw)),
    )
