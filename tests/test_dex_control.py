"""Impedance inversion and the heuristic stall rule."""

import numpy as np

from hl_lab.dex.heuristic import decide
from hl_lab.dex.impedance import impedance_targets
from hl_lab.dex.plant import HandPlant


def test_zero_task_error_holds_the_current_joint_target():
    plant = HandPlant(seed=0)
    plant.reset(0)
    try:
        tip = plant.tip_position("ff")
        command = impedance_targets(plant, "ff", tip, damping=0.0, posture_gain=0.0)
        assert command.error_m < 1e-12
        assert np.allclose(command.force_n, 0.0, atol=1e-9)
        assert np.allclose(command.targets, plant.digit_angles("ff"), atol=1e-9)
    finally:
        plant.close()


def test_heuristic_deepens_unload_only_after_a_stalled_window():
    quiet = decide(roll_turns=-0.4, window=[-0.001] * 20, stroke=0.12, unload=0.20)
    assert quiet.adapted
    assert quiet.unload > 0.20
    moving = decide(roll_turns=-0.4, window=[-0.05] * 20, stroke=0.12, unload=0.20)
    assert not moving.adapted
    finishing = decide(roll_turns=-1.96, window=[-0.001] * 20, stroke=0.12, unload=0.32)
    assert finishing.finishing
    assert finishing.stroke == 0.06
