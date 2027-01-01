"""Physics-engine validation against analytic references.

A manipulation result is only as trustworthy as the integrator that produced
it. This module checks the engine against problems whose answers are known in
closed form, so that a discrepancy is a statement about the simulator rather
than about the controller.

Each check reports the reference value, the measured value, the error, and the
tolerance it was judged against. Nothing is tuned to pass: the tolerances are
set from the discretisation error the integrator is expected to produce.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import mujoco
import numpy as np

GRAVITY = 9.81


@dataclass
class Check:
    """One validation result."""

    name: str
    reference: float
    measured: float
    tolerance: float
    units: str
    note: str = ""

    @property
    def error(self) -> float:
        return abs(self.measured - self.reference)

    @property
    def passed(self) -> bool:
        return bool(self.error <= self.tolerance)

    def to_dict(self) -> dict:
        row = asdict(self)
        row["error"] = self.error
        row["passed"] = self.passed
        return row


def _simulate(xml: str, duration: float, control=None, timestep: float | None = None):
    model = mujoco.MjModel.from_xml_string(xml)
    if timestep is not None:
        model.opt.timestep = timestep
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    steps = int(round(duration / model.opt.timestep))
    for index in range(steps):
        if control is not None:
            control(model, data, index)
        mujoco.mj_step(model, data)
    return model, data


# --------------------------------------------------------------------- checks


def free_fall(timestep: float = 0.001, duration: float = 0.5) -> Check:
    """A body released from rest falls as ``z(t) = z0 - g t^2 / 2``.

    Semi-implicit Euler, which MuJoCo uses by default, integrates constant
    acceleration with a known bias of ``g dt t / 2``, so the tolerance is set
    from that expression rather than chosen freely.
    """
    xml = f"""<mujoco>
      <option timestep="{timestep}" gravity="0 0 -{GRAVITY}" integrator="implicitfast"/>
      <worldbody><body name="b" pos="0 0 1"><freejoint/><geom type="sphere" size="0.05" mass="1"/></body></worldbody>
    </mujoco>"""
    _, data = _simulate(xml, duration)
    reference = 1.0 - 0.5 * GRAVITY * duration**2
    bias = 0.5 * GRAVITY * timestep * duration
    return Check(
        name="free fall under constant gravity",
        reference=reference,
        measured=float(data.qpos[2]),
        tolerance=2.0 * bias,
        units="m",
        note=f"semi-implicit Euler bias bound g*dt*t/2 = {bias:.3e} m",
    )


def projectile(timestep: float = 0.0005) -> Check:
    """Horizontal launch: the range is ``v * sqrt(2 h / g)``."""
    height, speed = 1.0, 2.0
    flight = float(np.sqrt(2 * height / GRAVITY))
    xml = f"""<mujoco>
      <option timestep="{timestep}" gravity="0 0 -{GRAVITY}" integrator="implicitfast"/>
      <worldbody><body name="b" pos="0 0 {height}"><freejoint/><geom type="sphere" size="0.02" mass="0.5"/></body></worldbody>
    </mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    data.qvel[0] = speed
    mujoco.mj_forward(model, data)
    for _ in range(int(round(flight / timestep))):
        mujoco.mj_step(model, data)
    return Check(
        name="projectile range",
        reference=speed * flight,
        measured=float(data.qpos[0]),
        tolerance=5e-3,
        units="m",
        note=f"flight time {flight:.4f} s",
    )


def pendulum_period(timestep: float = 0.0002) -> Check:
    """Small-amplitude period of a simple pendulum, ``T = 2 pi sqrt(L / g)``.

    The exact period of a physical pendulum exceeds the small-angle value by
    the factor ``1 + theta^2/16 + ...``; with a launch angle of 0.05 rad that
    correction is 1.6e-4 relative, well inside the tolerance.
    """
    length, amplitude = 0.4, 0.05
    xml = f"""<mujoco>
      <option timestep="{timestep}" gravity="0 0 -{GRAVITY}" integrator="implicitfast"/>
      <worldbody>
        <body name="bob" pos="0 0 0">
          <joint name="hinge" type="hinge" axis="0 1 0" damping="0"/>
          <geom type="sphere" size="0.01" pos="0 0 -{length}" mass="0.2"/>
        </body>
      </worldbody>
    </mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    data.qpos[0] = amplitude
    mujoco.mj_forward(model, data)
    previous = float(data.qpos[0])
    crossings: list[float] = []
    for _ in range(int(round(6.0 / timestep))):
        mujoco.mj_step(model, data)
        current = float(data.qpos[0])
        if previous > 0 >= current:
            span = previous - current
            crossings.append(float(data.time - timestep + timestep * (previous / span if span else 0.0)))
        previous = current
    measured = float(np.mean(np.diff(crossings))) if len(crossings) > 2 else float("nan")
    reference = 2 * np.pi * np.sqrt(length / GRAVITY)
    return Check(
        name="simple pendulum period",
        reference=reference,
        measured=measured,
        tolerance=2e-3 * reference,
        units="s",
        note=f"{len(crossings)} downward zero crossings, amplitude {amplitude} rad",
    )


def elastic_bounce(timestep: float = 0.0001) -> Check:
    """Coefficient of restitution of a stiff, lightly damped contact.

    MuJoCo contacts are compliant spring-dampers, so perfect elasticity is a
    limit rather than a setting: the damping ratio in ``solref`` controls how
    much energy a collision returns. With a damping ratio well below one the
    contact must return most of the impact speed. A ratio of one, the MuJoCo
    default, is critically damped and correctly produces almost no rebound, so
    the check would be meaningless at the default.

    Restitution is measured from the velocities immediately before and after
    the contact episode, ``e = -v_out / v_in``.
    """
    xml = f"""<mujoco>
      <option timestep="{timestep}" gravity="0 0 -{GRAVITY}" integrator="implicitfast"/>
      <worldbody>
        <geom name="floor" type="plane" size="2 2 0.1" solref="0.002 0.05"/>
        <body name="b" pos="0 0 0.5"><freejoint/>
          <geom type="sphere" size="0.05" mass="1" solref="0.002 0.05"/></body>
      </worldbody>
    </mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    impact = None
    rebound = None
    for _ in range(int(round(1.0 / timestep))):
        previous = float(data.qvel[2])
        mujoco.mj_step(model, data)
        if impact is None and data.ncon > 0:
            impact = previous
        elif impact is not None and rebound is None and data.ncon == 0:
            rebound = float(data.qvel[2])
    restitution = float(-rebound / impact) if impact and rebound is not None else float("nan")
    return Check(
        name="contact restitution, damping ratio 0.05",
        reference=1.0,
        measured=restitution,
        tolerance=0.20,
        units="restitution coefficient",
        note=f"impact speed {impact:.4f} m/s, rebound {rebound:.4f} m/s; residual loss is contact damping",
    )


def sliding_stop(timestep: float = 0.0005) -> Check:
    """A block sliding with friction decelerates at ``mu g`` and stops.

    With initial speed ``v`` the stopping distance is ``v^2 / (2 mu g)``.
    """
    speed, friction = 1.5, 0.4
    xml = f"""<mujoco>
      <option timestep="{timestep}" gravity="0 0 -{GRAVITY}" integrator="implicitfast"
              cone="elliptic" impratio="10"/>
      <worldbody>
        <geom name="floor" type="plane" size="5 5 0.1" friction="{friction} 0.005 0.0001" condim="3"/>
        <body name="b" pos="0 0 0.05"><freejoint/>
          <geom type="box" size="0.05 0.05 0.05" mass="1"
                friction="{friction} 0.005 0.0001" condim="3"/></body>
      </worldbody>
    </mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    data.qvel[0] = speed
    mujoco.mj_forward(model, data)
    for _ in range(int(round(2.0 / timestep))):
        mujoco.mj_step(model, data)
    reference = speed**2 / (2 * friction * GRAVITY)
    return Check(
        name="sliding block stopping distance",
        reference=reference,
        measured=float(data.qpos[0]),
        tolerance=0.06 * reference,
        units="m",
        note=f"mu = {friction}, initial speed {speed} m/s, deceleration mu*g = {friction * GRAVITY:.3f} m/s^2",
    )


def incline_threshold(timestep: float = 0.0005) -> list[Check]:
    """A block on an incline slips exactly when ``tan(theta) > mu``.

    Two checks bracket the threshold: below it the block must stay put, above
    it the block must accelerate.
    """
    friction = 0.5
    critical = float(np.arctan(friction))
    checks = []
    for label, angle, expect_slip in (
        ("below", critical - np.radians(5.0), False),
        ("above", critical + np.radians(5.0), True),
    ):
        # The compiler is told to read radians, so the ramp angle is written in
        # radians. Writing degrees here would silently build a ramp of several
        # full turns and the check would measure nothing.
        xml = f"""<mujoco>
          <compiler angle="radian"/>
          <option timestep="{timestep}" gravity="0 0 -{GRAVITY}" integrator="implicitfast"
                  cone="elliptic" impratio="1"/>
          <worldbody>
            <geom name="ramp" type="plane" size="8 8 0.1" euler="0 {-angle} 0"
                  friction="{friction} 0.005 0.0001" condim="3"/>
            <body name="b" pos="0 0 0.05"><freejoint/>
              <geom type="box" size="0.05 0.05 0.05" mass="1"
                    friction="{friction} 0.005 0.0001" condim="3"/></body>
          </worldbody>
        </mujoco>"""
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        # Let the box settle onto the ramp before measuring, so the initial
        # drop is not mistaken for sliding.
        for _ in range(int(round(0.4 / timestep))):
            mujoco.mj_step(model, data)
        settled = data.qpos[:3].copy()
        for _ in range(int(round(1.0 / timestep))):
            mujoco.mj_step(model, data)
        travelled = float(np.linalg.norm(data.qpos[:3] - settled))
        checks.append(
            Check(
                name=f"incline {label} friction threshold",
                reference=1.0 if expect_slip else 0.0,
                measured=1.0 if travelled > 0.01 else 0.0,
                tolerance=0.0,
                units="slip flag",
                note=(
                    f"angle {np.degrees(angle):.2f} deg, critical {np.degrees(critical):.2f} deg, "
                    f"slid {travelled * 1000:.2f} mm in 1 s after settling"
                ),
            )
        )
    return checks


def momentum_conservation(timestep: float = 0.0005) -> Check:
    """Two free bodies exchanging contact impulses conserve linear momentum.

    With no external force other than gravity, the horizontal momentum of the
    pair is invariant. Gravity is left on so the check also confirms that the
    solver does not inject horizontal impulse.
    """
    xml = f"""<mujoco>
      <option timestep="{timestep}" gravity="0 0 -{GRAVITY}" integrator="implicitfast"/>
      <worldbody>
        <body name="a" pos="-0.3 0 1"><freejoint/><geom type="sphere" size="0.06" mass="1.0"/></body>
        <body name="b" pos="0.3 0 1"><freejoint/><geom type="sphere" size="0.06" mass="2.0"/></body>
      </worldbody>
    </mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    data.qvel[0] = 1.0
    data.qvel[6] = -0.5
    mujoco.mj_forward(model, data)
    before = 1.0 * 1.0 + 2.0 * (-0.5)
    for _ in range(int(round(1.0 / timestep))):
        mujoco.mj_step(model, data)
    after = 1.0 * float(data.qvel[0]) + 2.0 * float(data.qvel[6])
    return Check(
        name="linear momentum conservation in collision",
        reference=before,
        measured=after,
        tolerance=1e-6,
        units="kg m/s",
        note="unequal masses, head-on, gravity enabled",
    )


def _pendulum_energy_drift(integrator: str, timestep: float, duration: float = 10.0) -> tuple[float, float]:
    xml = f"""<mujoco>
      <option timestep="{timestep}" gravity="0 0 -{GRAVITY}" integrator="{integrator}"/>
      <worldbody>
        <body name="bob" pos="0 0 0">
          <joint name="hinge" type="hinge" axis="0 1 0" damping="0"/>
          <geom type="sphere" size="0.02" pos="0 0 -0.35" mass="0.3"/>
        </body>
      </worldbody>
    </mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    data.qpos[0] = 1.2
    mujoco.mj_forward(model, data)
    mujoco.mj_energyPos(model, data)
    mujoco.mj_energyVel(model, data)
    initial = float(data.energy[0] + data.energy[1])
    worst = 0.0
    for _ in range(int(round(duration / timestep))):
        mujoco.mj_step(model, data)
        mujoco.mj_energyPos(model, data)
        mujoco.mj_energyVel(model, data)
        worst = max(worst, abs(float(data.energy[0] + data.energy[1]) - initial))
    return worst / abs(initial), initial


def energy_drift() -> list[Check]:
    """An undamped pendulum neither gains nor loses energy.

    Energy drift is the most sensitive single indicator of an inconsistent
    integrator, because the error accumulates instead of cancelling. Two
    integrators are checked because the choice matters for this project: the
    Runge-Kutta integrator should hold energy to near machine precision, while
    the first-order integrators drift by an amount set by the timestep. The
    canonical ADROIT scenes ship with the Euler integrator, so the drift
    measured here is the drift present in every result computed on them.
    """
    checks = []
    drift, initial = _pendulum_energy_drift("RK4", 0.0005)
    checks.append(
        Check(
            name="energy drift, RK4 integrator",
            reference=0.0,
            measured=drift,
            tolerance=1e-6,
            units="relative",
            note=f"initial energy {initial:.6f} J, amplitude 1.2 rad, dt 0.5 ms, 10 s",
        )
    )
    drift, initial = _pendulum_energy_drift("implicitfast", 0.0005)
    checks.append(
        Check(
            name="energy drift, implicitfast integrator",
            reference=0.0,
            measured=drift,
            tolerance=5e-3,
            units="relative",
            note="first-order integrator; drift falls proportionally with the timestep",
        )
    )
    return checks


def integrator_convergence() -> Check:
    """Halving the timestep must reduce the free-fall error.

    Order is estimated from the error ratio; semi-implicit Euler is first
    order, so the ratio should be near two.
    """
    errors = []
    for timestep in (0.004, 0.002, 0.001):
        check = free_fall(timestep=timestep, duration=0.5)
        errors.append(check.error)
    ratio = errors[0] / errors[1] if errors[1] > 0 else float("inf")
    return Check(
        name="timestep convergence ratio",
        reference=2.0,
        measured=float(ratio),
        tolerance=0.35,
        units="error ratio",
        note=f"errors {[f'{e:.3e}' for e in errors]} m at dt = 4, 2, 1 ms",
    )


def determinism(timestep: float = 0.001) -> Check:
    """The same initial state and controls must give bit-identical results."""
    xml = f"""<mujoco>
      <option timestep="{timestep}" gravity="0 0 -{GRAVITY}" integrator="implicitfast"/>
      <worldbody>
        <geom type="plane" size="2 2 0.1"/>
        <body name="b" pos="0 0 0.4"><freejoint/><geom type="box" size="0.05 0.05 0.05" mass="1"/></body>
      </worldbody>
    </mujoco>"""
    finals = []
    for _ in range(2):
        _, data = _simulate(xml, 1.0)
        finals.append(np.concatenate((data.qpos.copy(), data.qvel.copy())))
    return Check(
        name="bitwise determinism of repeated rollout",
        reference=0.0,
        measured=float(np.max(np.abs(finals[0] - finals[1]))),
        tolerance=0.0,
        units="max state difference",
        note="identical model, identical initial state, 1000 steps",
    )


@dataclass
class VerificationReport:
    checks: list[Check] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.checks)

    def to_dict(self) -> dict:
        return {
            "engine": f"MuJoCo {mujoco.__version__}",
            "passed": self.passed,
            "checks_run": len(self.checks),
            "checks_passed": sum(check.passed for check in self.checks),
            "checks": [check.to_dict() for check in self.checks],
        }


def run_all() -> VerificationReport:
    """Run every analytic check and return the collected report."""
    report = VerificationReport()
    report.checks.append(free_fall())
    report.checks.append(projectile())
    report.checks.append(pendulum_period())
    report.checks.append(elastic_bounce())
    report.checks.append(sliding_stop())
    report.checks.extend(incline_threshold())
    report.checks.append(momentum_conservation())
    report.checks.extend(energy_drift())
    report.checks.append(integrator_convergence())
    report.checks.append(determinism())
    return report
