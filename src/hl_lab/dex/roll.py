"""Shaft rotation of the pen, measured from the clip fixed to the barrel.

End-over-end heading and rotation about the pen's own axis are different
motions. Heading is the direction of the shaft in the palm plane. Shaft
rotation is the angle of a material mark about that shaft. The ADROIT pen
carries such a mark: the clip geom ``cli`` is rigidly attached to the barrel,
so the clip's orientation is a direct readout of roll.

Let :math:`\\hat a` be the unit shaft axis and :math:`\\hat c` a unit vector
fixed in the clip. The radial mark is the part of :math:`\\hat c` perpendicular
to the shaft,

.. math:: \\hat r = \\frac{\\hat c - \\hat a(\\hat a^\\top\\hat c)}
          {\\lVert\\hat c - \\hat a(\\hat a^\\top\\hat c)\\rVert}.

Between two samples the signed roll increment is the angle from the previous
mark to the current one, measured about the current shaft,

.. math:: \\Delta\\psi = \\operatorname{atan2}\\!\\big(
          (\\hat r_{k-1}\\times\\hat r_k)\\cdot\\hat a_k,\\;
          \\hat r_{k-1}\\cdot\\hat r_k\\big).

The accumulated roll :math:`\\Psi = \\sum_k \\Delta\\psi` is reported in turns
by dividing by :math:`2\\pi`. Directedness is :math:`|\\Psi| / \\sum_k|\\Delta\\psi|`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

TAU = 2.0 * np.pi


@dataclass
class RollSample:
    time_s: float
    roll_rad: float
    palm_distance_m: float
    tilt_deg: float
    planarity: float
    contact: bool
    palm_contact: bool
    wrist_speed: float


class RollRecorder:
    """Accumulate clip roll and the retention evidence at every physics step."""

    def __init__(self, plant) -> None:
        self.plant = plant
        self.clip = plant.model.geom("cli").id
        self.roll = 0.0
        self.gross = 0.0
        self._radial: np.ndarray | None = None
        self.samples: list[RollSample] = []

    def __call__(self, plant=None) -> None:
        plant = self.plant if plant is None else plant
        axis = plant.data.site_xpos[plant.pen_top_site] - plant.data.site_xpos[plant.pen_bottom_site]
        axis = axis / np.linalg.norm(axis)
        mark = plant.data.geom_xmat[self.clip].reshape(3, 3)[:, 0]
        radial = mark - axis * np.dot(mark, axis)
        norm = float(np.linalg.norm(radial))
        if norm >= 1e-8:
            radial = radial / norm
            if self._radial is not None:
                delta = float(
                    np.arctan2(
                        np.dot(np.cross(self._radial, radial), axis),
                        np.dot(self._radial, radial),
                    )
                )
                self.roll += delta
                self.gross += abs(delta)
            self._radial = radial
        pen = plant.pen_state()
        contacts = plant.pen_contacts(0.02)
        self.samples.append(
            RollSample(
                time_s=plant.time,
                roll_rad=self.roll,
                palm_distance_m=float(np.linalg.norm(pen.centre)),
                tilt_deg=pen.tilt_deg,
                planarity=pen.planarity,
                contact=bool(contacts),
                palm_contact=any(
                    contact.digit == "palm" or "metacarpal" in contact.body for contact in contacts
                ),
                wrist_speed=plant.wrist_speed(),
            )
        )


@dataclass(frozen=True)
class RollProtocol:
    """Retention limits for a shaft-rotation trial.

    The pen must stay in the hand, stay nearly level, keep a hand contact, and
    keep the wrist quiet. Two net turns is the sustained threshold used for the
    heading audit, applied here to shaft rotation.
    """

    retention_radius_m: float = 0.09
    minimum_planarity: float = 0.70
    maximum_wrist_speed_rad_s: float = 2.0
    maximum_contact_gap_s: float = 0.05
    sustained_turns: float = 2.0

    def describe(self) -> dict:
        return asdict(self)


def audit_roll(samples: list[RollSample], protocol: RollProtocol | None = None) -> dict:
    """Score the longest prefix that stays inside the retention limits."""
    protocol = RollProtocol() if protocol is None else protocol
    if len(samples) < 2:
        return {"verdict": "empty", "sustained": False, "net_turns": 0.0}
    timestep = samples[1].time_s - samples[0].time_s
    gap_limit = max(1, round(protocol.maximum_contact_gap_s / max(timestep, 1e-6)))
    end = 0
    since_contact = 0
    for index, sample in enumerate(samples):
        since_contact = 0 if sample.contact else since_contact + 1
        retained = (
            sample.palm_distance_m <= protocol.retention_radius_m
            and sample.planarity >= protocol.minimum_planarity
            and since_contact <= gap_limit
            and sample.wrist_speed <= protocol.maximum_wrist_speed_rad_s
        )
        if not retained:
            break
        end = index
    window = samples[: end + 1]
    net = window[-1].roll_rad - window[0].roll_rad
    gross = 0.0
    for previous, current in zip(window, window[1:]):
        gross += abs(current.roll_rad - previous.roll_rad)
    turns = net / TAU
    directed = abs(net) / gross if gross > 1e-12 else 0.0
    finished_retained = end == len(samples) - 1
    sustained = abs(turns) >= protocol.sustained_turns and finished_retained
    if not finished_retained and abs(turns) < protocol.sustained_turns:
        verdict = "lost"
    elif abs(turns) >= protocol.sustained_turns and finished_retained:
        verdict = "sustained_roll"
    elif abs(turns) >= protocol.sustained_turns:
        verdict = "lost"
    elif abs(turns) >= 0.25:
        verdict = "partial_roll"
    else:
        verdict = "held"
    return {
        "verdict": verdict,
        "sustained": bool(sustained),
        "net_turns": float(turns),
        "directedness": float(directed),
        "retained_samples": end + 1,
        "retained_duration_s": float(window[-1].time_s - window[0].time_s),
        "contact_fraction": float(np.mean([sample.contact for sample in window])),
        "palm_fraction": float(np.mean([sample.palm_contact for sample in window])),
        "maximum_palm_distance_mm": float(1000 * max(sample.palm_distance_m for sample in window)),
        "maximum_tilt_deg": float(max(sample.tilt_deg for sample in window)),
        "maximum_wrist_speed_rad_s": float(max(sample.wrist_speed for sample in window)),
        "protocol": protocol.describe(),
    }
