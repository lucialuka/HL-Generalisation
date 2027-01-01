"""Resolved-rate inverse kinematics for the ADROIT digits.

The hand is controlled in task space: the controller asks for a fingertip
position and this module returns the joint targets that realise it. Working in
task space is what makes a finger gait expressible, because the gait is defined
by where the pads must be relative to the pen, not by joint angles.

Derivation
----------
Let :math:`q \\in \\mathbb{R}^{n}` be the joint angles of one digit and
:math:`p(q) \\in \\mathbb{R}^{3}` the position of its fingertip pad, both in
the palm frame. Differentiating gives the first-order model

.. math:: \\dot p = J(q)\\,\\dot q, \\qquad J(q) = \\frac{\\partial p}{\\partial q}
          \\in \\mathbb{R}^{3 \\times n}.

:math:`J` is read directly from the engine, which forms it from the same joint
axes and body transforms it uses for dynamics, so the kinematic model and the
simulated plant cannot drift apart.

A digit has more joints than task dimensions, so :math:`J\\dot q = \\dot p` is
underdetermined and the minimum-norm solution is
:math:`\\dot q = J^{\\top}(JJ^{\\top})^{-1}\\dot p`. Near a singular posture
:math:`JJ^{\\top}` becomes ill-conditioned and that inverse produces unbounded
joint rates. Adding a penalty on joint motion gives the damped least-squares
problem

.. math:: \\min_{\\dot q}\\; \\lVert J\\dot q - \\dot p\\rVert^{2}
          + \\lambda^{2}\\lVert \\dot q\\rVert^{2},

whose stationarity condition
:math:`(J^{\\top}J + \\lambda^{2}I)\\dot q = J^{\\top}\\dot p` is solved by

.. math:: \\dot q = J^{\\top}\\big(JJ^{\\top} + \\lambda^{2}I\\big)^{-1}\\dot p .

The damped form is used rather than the pseudoinverse because it is defined
everywhere, and because the damping trades a bounded, predictable task error
for bounded joint rates, which is the correct trade for a contact task.

The redundancy left over after satisfying the task is used for posture. For any
:math:`\\dot q_0`, the correction
:math:`(I - J^{+}J)\\dot q_0` lies in the null space of :math:`J` to first
order and therefore moves the joints without moving the pad. Choosing
:math:`\\dot q_0 = -k_n (q - q_{\\text{ref}})` pulls the digit toward a
reference posture, which keeps successive gait cycles repeatable instead of
letting the redundant joints wander.

Because the servo command is a joint *target* and not a torque, the result is
integrated once, :math:`q_{\\text{target}} = q + \\dot q\\,\\Delta t`, and then
clipped to the actuator limits.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: Damping of the least-squares solve. Sized against the fingertip Jacobians of
#: this hand, whose entries are of order 0.05 m/rad, so lambda is small enough
#: not to dominate away from singularities.
DEFAULT_DAMPING = 0.012
#: Gain of the null-space posture regulator, in 1/s.
DEFAULT_POSTURE_GAIN = 1.6
#: Largest joint step taken in one control tick, in radians. Bounds the command
#: when the task error is large, so the servo never sees a step it cannot track.
DEFAULT_MAX_STEP = 0.06


@dataclass(frozen=True)
class IKResult:
    """Outcome of one resolved-rate update."""

    targets: np.ndarray
    task_error_m: float
    step_norm_rad: float
    saturated: bool


def damped_pseudoinverse(jacobian: np.ndarray, damping: float = DEFAULT_DAMPING) -> np.ndarray:
    """Return :math:`J^{\\top}(JJ^{\\top}+\\lambda^{2}I)^{-1}`.

    The 3x3 system is solved rather than inverted, which is both faster and
    better conditioned.
    """
    rows = jacobian.shape[0]
    gram = jacobian @ jacobian.T + (damping**2) * np.eye(rows)
    return np.linalg.solve(gram, jacobian).T


def resolve(
    plant,
    digit: str,
    target_local: np.ndarray,
    *,
    reference: np.ndarray | None = None,
    damping: float = DEFAULT_DAMPING,
    posture_gain: float = DEFAULT_POSTURE_GAIN,
    max_step: float = DEFAULT_MAX_STEP,
    tick: float | None = None,
) -> IKResult:
    """One resolved-rate step driving a fingertip pad toward ``target_local``.

    ``target_local`` is a pad position in the palm frame. The returned targets
    are absolute actuator commands in radians, already clipped to the native
    limits.
    """
    tick = plant.model.opt.timestep * 5 if tick is None else tick
    frame = plant.palm_frame()
    current = plant.tip_position(digit, frame)
    error = np.asarray(target_local, dtype=float) - current
    jacobian = plant.tip_jacobian(digit, frame)
    inverse = damped_pseudoinverse(jacobian, damping)

    step = inverse @ error
    if reference is not None and posture_gain > 0.0:
        angles = plant.digit_angles(digit)
        null_space = np.eye(jacobian.shape[1]) - inverse @ jacobian
        step = step + null_space @ (-posture_gain * tick * (angles - np.asarray(reference)))

    norm = float(np.linalg.norm(step))
    if norm > max_step:
        step *= max_step / norm

    limits = plant.digit_limits(digit)
    raw = plant.digit_angles(digit) + step
    targets = np.clip(raw, limits[:, 0], limits[:, 1])
    return IKResult(
        targets=targets,
        task_error_m=float(np.linalg.norm(error)),
        step_norm_rad=norm,
        saturated=bool(np.any(targets != raw)),
    )


def reach(
    plant,
    digit: str,
    target_local: np.ndarray,
    *,
    iterations: int = 60,
    tolerance: float = 5e-4,
    **kwargs,
) -> IKResult:
    """Iterate :func:`resolve` on the kinematic model until the pad converges.

    Used offline to build reference postures. It advances the *model* joint
    state directly and never steps physics, so it cannot be used as a
    controller; the closed loop calls :func:`resolve` once per tick instead.
    """
    dofs = plant.digit_qpos[digit]
    result = resolve(plant, digit, target_local, **kwargs)
    for _ in range(iterations):
        if result.task_error_m <= tolerance:
            break
        plant.data.qpos[dofs] = result.targets
        import mujoco

        mujoco.mj_kinematics(plant.model, plant.data)
        mujoco.mj_comPos(plant.model, plant.data)
        result = resolve(plant, digit, target_local, **kwargs)
    return result
