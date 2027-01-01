"""What counts as spinning a pen, and how it is measured.

A loose reading of "the pen rotated" is satisfied by a pen that is flicked into
the air, tumbles once and is caught. That motion is not in-hand manipulation:
the hand does no work on the object while it is airborne, and the behaviour
does not repeat. This module defines a protocol that admits only rotation the
hand is actually producing, and reports the evidence that separates the two.

Definitions
-----------
Let :math:`(\\hat e_1, \\hat e_2, \\hat n)` be the right-handed palm frame of
:class:`~hl_lab.dex.plant.PalmFrame`, with :math:`\\hat n` the palm outward
normal. Let :math:`\\hat a(t)` be the unit vector along the pen, :math:`p(t)`
the pen centre and :math:`p_{\\text{palm}}` the palm origin, all expressed in
that frame.

The *spin phase* is the heading of the pen inside the palm tangent plane,

.. math:: \\theta(t) = \\operatorname{atan2}\\!\\big(\\hat a(t)\\cdot\\hat e_2,\\;
          \\hat a(t)\\cdot\\hat e_1\\big),

and the *planarity* is the length of that projection,

.. math:: \\rho(t) = \\sqrt{(\\hat a\\cdot\\hat e_1)^2 + (\\hat a\\cdot\\hat e_2)^2}
          = \\cos\\beta(t),

where :math:`\\beta` is the tilt of the pen out of the tangent plane. The phase
is only meaningful while :math:`\\rho` is bounded away from zero, because at
:math:`\\rho = 0` the pen points along the spin axis and :math:`\\theta` is
undefined.

Because consecutive samples are one physics step apart, the increment is taken
on the circle,

.. math:: \\Delta\\theta_k = \\operatorname{wrap}(\\theta_k - \\theta_{k-1})
          \\in (-\\pi, \\pi],

so the accumulated phase is independent of branch cuts.

Two summaries of an accumulated phase are reported, and they differ exactly
where the distinction above lives:

.. math:: \\Theta_{\\text{net}} = \\sum_k \\Delta\\theta_k, \\qquad
          \\Theta_{\\text{gross}} = \\sum_k |\\Delta\\theta_k|,

.. math:: \\mu = \\frac{|\\Theta_{\\text{net}}|}{\\Theta_{\\text{gross}}} \\in [0, 1].

:math:`\\mu` is the *directedness*. A pen rocking back and forth accumulates
gross phase with no net phase and scores near zero; a pen turning one way
scores one.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Iterable, Sequence

import numpy as np

TAU = 2.0 * np.pi


@dataclass(frozen=True)
class SpinProtocol:
    """Admissibility thresholds that define an in-hand spin.

    Each threshold rules out one specific way of producing phase that is not
    in-hand rotation. They are deliberately stated as physical quantities so a
    reader can check them against the scene rather than tune them.
    """

    #: Smallest solved normal force counted as a contact, in newtons. Below
    #: this the contact carries no usable wrench and is solver noise.
    minimum_normal_force_n: float = 0.02
    #: Smallest admissible planarity, ``cos`` of the out-of-plane tilt. The
    #: default admits tilts up to 53 degrees.
    minimum_planarity: float = 0.60
    #: Largest admissible distance from the palm origin to the pen centre, in
    #: metres. Rules out a pen that has left the hand.
    retention_radius_m: float = 0.12
    #: Largest admissible speed of the pen centre, in m/s. A spin rotates the
    #: pen about a point fixed in the hand; a throw translates it.
    maximum_centre_speed_m_s: float = 0.40
    #: Largest admissible wrist joint rate, in rad/s. Rules out slewing the
    #: whole hand and calling the induced relative motion a spin.
    maximum_wrist_speed_rad_s: float = 2.0
    #: Longest gap with no hand contact tolerated inside one spin window, in
    #: seconds. A finger-gaiting controller briefly breaks individual
    #: contacts, but never all of them for long.
    maximum_contact_gap_s: float = 0.05
    #: Largest admissible per-step phase increment, in radians. A larger jump
    #: means the projection flipped through the degenerate configuration and
    #: the increment is not a rotation.
    maximum_phase_step_rad: float = float(np.pi / 2)
    #: Net turns required to call a trial a sustained spin.
    sustained_turns: float = 2.0
    #: Directedness required to call a trial a sustained spin.
    sustained_directedness: float = 0.85
    #: Largest airborne fraction tolerated inside a sustained spin window.
    maximum_airborne_fraction: float = 0.10

    def describe(self) -> dict:
        return asdict(self)


@dataclass
class SpinSample:
    """One physics step of evidence."""

    time_s: float
    phase: float
    planarity: float
    tilt_deg: float
    centre: np.ndarray
    centre_speed: float
    palm_distance: float
    spin_rate: float
    digits: tuple[str, ...]
    normal_force: float
    external_contact: bool
    wrist_speed: float


class SpinRecorder:
    """Observer that samples the pen and the contact set every physics step."""

    def __init__(self, plant, protocol: SpinProtocol | None = None) -> None:
        self.plant = plant
        self.protocol = SpinProtocol() if protocol is None else protocol
        self.samples: list[SpinSample] = []

    def __call__(self, plant=None) -> None:
        plant = self.plant if plant is None else plant
        frame = plant.palm_frame()
        pen = plant.pen_state(frame)
        contacts = plant.pen_contacts(minimum_force=0.0)
        threshold = self.protocol.minimum_normal_force_n
        digits, force, external = set(), 0.0, False
        for contact in contacts:
            if contact.normal_force < threshold:
                continue
            if contact.digit == "external":
                external = True
            else:
                digits.add(contact.digit)
                force += contact.normal_force
        self.samples.append(
            SpinSample(
                time_s=plant.time,
                phase=pen.phase,
                planarity=pen.planarity,
                tilt_deg=pen.tilt_deg,
                centre=pen.centre.copy(),
                centre_speed=float(np.linalg.norm(pen.linear_velocity)),
                palm_distance=float(np.linalg.norm(pen.centre)),
                spin_rate=float(pen.angular_velocity[2]),
                digits=tuple(sorted(digits)),
                normal_force=force,
                external_contact=external,
                wrist_speed=plant.wrist_speed(),
            )
        )


@dataclass
class SpinWindow:
    """A maximal interval over which every admissibility test holds."""

    start: int
    end: int
    duration_s: float
    net_turns: float
    gross_turns: float
    directedness: float
    complete_revolutions: int
    mean_rate_rad_s: float
    revolution_times_s: list[float]
    revolution_period_cv: float
    airborne_fraction: float
    contact_fraction: float
    mean_digits_in_contact: float
    centre_drift_mm: float
    maximum_tilt_deg: float

    def to_dict(self) -> dict:
        return asdict(self)


def _wrap(angle: np.ndarray) -> np.ndarray:
    return np.arctan2(np.sin(angle), np.cos(angle))


def _admissible(samples: Sequence[SpinSample], protocol: SpinProtocol, timestep: float) -> np.ndarray:
    """Per-sample admissibility, including the bounded contact-gap rule."""
    count = len(samples)
    planar = np.array([s.planarity >= protocol.minimum_planarity for s in samples])
    retained = np.array([s.palm_distance <= protocol.retention_radius_m for s in samples])
    slow = np.array([s.centre_speed <= protocol.maximum_centre_speed_m_s for s in samples])
    quiet = np.array([s.wrist_speed <= protocol.maximum_wrist_speed_rad_s for s in samples])
    clean = np.array([not s.external_contact for s in samples])
    touching = np.array([bool(s.digits) for s in samples])

    gap_limit = max(1, round(protocol.maximum_contact_gap_s / timestep))
    recent_contact = np.zeros(count, dtype=bool)
    since = gap_limit + 1
    for index in range(count):
        since = 0 if touching[index] else since + 1
        recent_contact[index] = since <= gap_limit
    return planar & retained & slow & quiet & clean & recent_contact


def _revolution_times(cumulative: np.ndarray, times: np.ndarray) -> list[float]:
    """Times at which the accumulated phase first crosses each multiple of 2*pi."""
    if cumulative.size == 0:
        return []
    sign = 1.0 if cumulative[-1] >= 0 else -1.0
    crossings: list[float] = []
    target = TAU
    magnitude = sign * cumulative
    for index in range(1, magnitude.size):
        while magnitude[index] >= target:
            span = magnitude[index] - magnitude[index - 1]
            ratio = 0.0 if span <= 0 else (target - magnitude[index - 1]) / span
            crossings.append(float(times[index - 1] + ratio * (times[index] - times[index - 1])))
            target += TAU
    return crossings


def _summarise(
    samples: Sequence[SpinSample],
    indices: range,
    deltas: np.ndarray,
    timestep: float,
) -> SpinWindow:
    window = [samples[i] for i in indices]
    steps = deltas[indices.start + 1 : indices.stop]
    net = float(np.sum(steps))
    gross = float(np.sum(np.abs(steps)))
    times = np.array([s.time_s for s in window])
    cumulative = np.concatenate(([0.0], np.cumsum(steps)))
    revolutions = _revolution_times(cumulative, times)
    periods = np.diff(revolutions) if len(revolutions) > 1 else np.array([])
    centres = np.stack([s.centre for s in window])
    touching = np.array([bool(s.digits) for s in window])
    duration = float(times[-1] - times[0]) if len(times) > 1 else 0.0
    return SpinWindow(
        start=indices.start,
        end=indices.stop - 1,
        duration_s=duration,
        net_turns=net / TAU,
        gross_turns=gross / TAU,
        directedness=float(abs(net) / gross) if gross > 1e-12 else 0.0,
        complete_revolutions=len(revolutions),
        mean_rate_rad_s=float(net / duration) if duration > 0 else 0.0,
        revolution_times_s=[round(t, 5) for t in revolutions],
        revolution_period_cv=float(np.std(periods) / np.mean(periods)) if periods.size else float("nan"),
        airborne_fraction=float(np.mean(~touching)),
        contact_fraction=float(np.mean(touching)),
        mean_digits_in_contact=float(np.mean([len(s.digits) for s in window])),
        centre_drift_mm=float(1000 * np.linalg.norm(centres - centres.mean(axis=0), axis=1).max()),
        maximum_tilt_deg=float(max(s.tilt_deg for s in window)),
    )


@dataclass
class SpinAudit:
    """The verdict on one trial, with the evidence behind it."""

    verdict: str
    sustained: bool
    net_turns: float
    directedness: float
    complete_revolutions: int
    mean_rate_rad_s: float
    best_window: dict | None
    windows: list[dict]
    total_duration_s: float
    admissible_fraction: float
    contact_fraction: float
    airborne_fraction: float
    maximum_palm_distance_mm: float
    maximum_wrist_speed_rad_s: float
    rejected_phase_steps: int
    protocol: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def audit(
    samples: Sequence[SpinSample],
    timestep: float,
    protocol: SpinProtocol | None = None,
) -> SpinAudit:
    """Score a recorded trial against the spin protocol.

    The phase increments are computed once over the whole trial, then restricted
    to maximal admissible windows. The reported window is the admissible window
    with the largest net phase; ties never matter because the verdict depends on
    thresholds, not on the ranking.
    """
    protocol = SpinProtocol() if protocol is None else protocol
    if len(samples) < 2:
        return SpinAudit(
            verdict="empty",
            sustained=False,
            net_turns=0.0,
            directedness=0.0,
            complete_revolutions=0,
            mean_rate_rad_s=0.0,
            best_window=None,
            windows=[],
            total_duration_s=0.0,
            admissible_fraction=0.0,
            contact_fraction=0.0,
            airborne_fraction=1.0,
            maximum_palm_distance_mm=0.0,
            maximum_wrist_speed_rad_s=0.0,
            rejected_phase_steps=0,
            protocol=protocol.describe(),
        )

    phase = np.array([s.phase for s in samples])
    deltas = np.concatenate(([0.0], _wrap(np.diff(phase))))
    jumped = np.abs(deltas) > protocol.maximum_phase_step_rad
    usable = _admissible(samples, protocol, timestep) & ~jumped

    windows: list[SpinWindow] = []
    index = 0
    while index < len(samples):
        if not usable[index]:
            index += 1
            continue
        start = index
        while index < len(samples) and usable[index]:
            index += 1
        if index - start >= 2:
            windows.append(_summarise(samples, range(start, index), deltas, timestep))

    touching = np.array([bool(s.digits) for s in samples])
    best = max(windows, key=lambda w: abs(w.net_turns), default=None)
    sustained = bool(
        best is not None
        and abs(best.net_turns) >= protocol.sustained_turns
        and best.directedness >= protocol.sustained_directedness
        and best.airborne_fraction <= protocol.maximum_airborne_fraction
    )
    return SpinAudit(
        verdict=classify(best, protocol),
        sustained=sustained,
        net_turns=float(best.net_turns) if best else 0.0,
        directedness=float(best.directedness) if best else 0.0,
        complete_revolutions=int(best.complete_revolutions) if best else 0,
        mean_rate_rad_s=float(best.mean_rate_rad_s) if best else 0.0,
        best_window=best.to_dict() if best else None,
        windows=[w.to_dict() for w in windows],
        total_duration_s=float(samples[-1].time_s - samples[0].time_s),
        admissible_fraction=float(np.mean(usable)),
        contact_fraction=float(np.mean(touching)),
        airborne_fraction=float(np.mean(~touching)),
        maximum_palm_distance_mm=float(1000 * max(s.palm_distance for s in samples)),
        maximum_wrist_speed_rad_s=float(max(s.wrist_speed for s in samples)),
        rejected_phase_steps=int(np.sum(jumped)),
        protocol=protocol.describe(),
    )


def classify(window: SpinWindow | None, protocol: SpinProtocol) -> str:
    """Name the behaviour, so a number is never reported without its kind.

    ``sustained_spin``   repeated, hand-driven, one-way rotation
    ``partial_spin``     hand-driven and one-way, but under the turn budget
    ``ballistic``        most of the rotation happened with no hand contact
    ``oscillation``      phase accumulates both ways and cancels
    ``static``           the pen barely moved
    """
    if window is None or window.gross_turns < 0.05:
        return "static"
    if window.airborne_fraction > protocol.maximum_airborne_fraction:
        return "ballistic"
    if window.directedness < protocol.sustained_directedness:
        return "oscillation"
    if abs(window.net_turns) >= protocol.sustained_turns:
        return "sustained_spin"
    return "partial_spin"


def aggregate(audits: Iterable[SpinAudit]) -> dict:
    """Cohort summary over repeated trials."""
    rows = list(audits)
    if not rows:
        return {"trials": 0}
    turns = np.array([abs(a.net_turns) for a in rows])
    rates = np.array([abs(a.mean_rate_rad_s) for a in rows])
    verdicts: dict[str, int] = {}
    for row in rows:
        verdicts[row.verdict] = verdicts.get(row.verdict, 0) + 1
    return {
        "trials": len(rows),
        "sustained": int(sum(a.sustained for a in rows)),
        "sustained_rate": float(np.mean([a.sustained for a in rows])),
        "net_turns_mean": float(turns.mean()),
        "net_turns_std": float(turns.std(ddof=1)) if len(turns) > 1 else 0.0,
        "net_turns_min": float(turns.min()),
        "net_turns_max": float(turns.max()),
        "spin_rate_mean_rad_s": float(rates.mean()),
        "directedness_mean": float(np.mean([a.directedness for a in rows])),
        "airborne_fraction_mean": float(np.mean([a.airborne_fraction for a in rows])),
        "verdicts": verdicts,
    }
