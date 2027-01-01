"""The spin audit must separate real rotation from the motions that mimic it."""

import numpy as np
import pytest

from hl_lab.dex.measure import SpinProtocol, SpinSample, audit

TIMESTEP = 0.002


def trace(
    *,
    turns: float,
    duration: float = 2.0,
    wobble: float = 0.0,
    contact: bool = True,
    tilt_deg: float = 0.0,
    centre_speed: float = 0.0,
    wrist_speed: float = 0.0,
    timestep: float = TIMESTEP,
) -> list[SpinSample]:
    """Build a synthetic trial with a known amount of rotation."""
    count = int(round(duration / timestep))
    samples = []
    planarity = float(np.cos(np.radians(tilt_deg)))
    for index in range(count):
        fraction = index / max(count - 1, 1)
        phase = 2 * np.pi * turns * fraction + wobble * np.sin(2 * np.pi * 6 * fraction)
        samples.append(
            SpinSample(
                time_s=index * timestep,
                phase=float(np.arctan2(np.sin(phase), np.cos(phase))),
                planarity=planarity,
                tilt_deg=tilt_deg,
                centre=np.zeros(3),
                centre_speed=centre_speed,
                palm_distance=0.03,
                spin_rate=0.0,
                digits=("index", "thumb") if contact else (),
                normal_force=1.0 if contact else 0.0,
                external_contact=False,
                wrist_speed=wrist_speed,
            )
        )
    return samples


def test_steady_rotation_is_recognised():
    result = audit(trace(turns=3.0), TIMESTEP)
    assert result.verdict == "sustained_spin"
    assert result.sustained
    assert result.net_turns == pytest.approx(3.0, abs=1e-6)
    assert result.directedness == pytest.approx(1.0, abs=1e-9)
    assert result.complete_revolutions == 3


def test_rotation_direction_is_signed():
    assert audit(trace(turns=-2.5), TIMESTEP).net_turns == pytest.approx(-2.5, abs=1e-6)


def test_rocking_back_and_forth_is_not_a_spin():
    result = audit(trace(turns=0.0, wobble=2.0), TIMESTEP)
    assert result.verdict == "oscillation"
    assert not result.sustained
    assert abs(result.net_turns) < 0.05


def test_airborne_rotation_is_rejected():
    result = audit(trace(turns=3.0, contact=False), TIMESTEP)
    assert not result.sustained
    assert result.verdict in {"static", "ballistic"}


def test_tipped_pen_is_not_scored():
    result = audit(trace(turns=3.0, tilt_deg=70.0), TIMESTEP)
    assert not result.sustained
    assert result.admissible_fraction == 0.0


def test_thrown_pen_is_not_scored():
    result = audit(trace(turns=3.0, centre_speed=1.5), TIMESTEP)
    assert not result.sustained


def test_wrist_driven_rotation_is_not_scored():
    result = audit(trace(turns=3.0, wrist_speed=6.0), TIMESTEP)
    assert not result.sustained


def test_short_rotation_is_partial_not_sustained():
    result = audit(trace(turns=1.0), TIMESTEP)
    assert result.verdict == "partial_spin"
    assert not result.sustained


def test_protocol_thresholds_are_reported():
    result = audit(trace(turns=2.5), TIMESTEP, SpinProtocol())
    assert result.protocol["sustained_turns"] == 2.0
    assert "minimum_planarity" in result.protocol
