"""Shaft-roll accounting must follow a known clip rotation."""

import numpy as np

from hl_lab.dex.roll import RollProtocol, RollSample, audit_roll


def _samples(turns: float, count: int = 200, *, lost_at: int | None = None) -> list[RollSample]:
    samples = []
    for index in range(count):
        lost = lost_at is not None and index >= lost_at
        samples.append(
            RollSample(
                time_s=0.002 * index,
                roll_rad=2 * np.pi * turns * index / (count - 1),
                palm_distance_m=0.20 if lost else 0.05,
                tilt_deg=5.0,
                planarity=0.99,
                contact=not lost,
                palm_contact=False,
                wrist_speed=0.1,
            )
        )
    return samples


def test_two_retained_turns_are_sustained():
    result = audit_roll(_samples(2.0), RollProtocol())
    assert result["sustained"]
    assert result["verdict"] == "sustained_roll"
    assert abs(result["net_turns"] - 2.0) < 1e-9
    assert result["directedness"] > 0.99


def test_rotation_after_the_pen_leaves_the_hand_is_not_counted():
    result = audit_roll(_samples(3.0, lost_at=80), RollProtocol())
    assert not result["sustained"]
    assert result["verdict"] == "lost"
    assert abs(result["net_turns"]) < 2.0


def test_a_short_contact_gap_does_not_erase_retained_roll():
    samples = _samples(2.0)
    samples[40].contact = False
    result = audit_roll(samples, RollProtocol())
    assert result["sustained"]
    assert abs(result["net_turns"] - 2.0) < 1e-9
