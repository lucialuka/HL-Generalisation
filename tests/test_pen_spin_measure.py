"""Regression tests for directed turns and verified native contact intervals."""

import unittest
from importlib.util import find_spec

import numpy as np


def trace(turns, hand=None, external=None):
    return [
        {
            "time_s": i * 0.002,
            "pen_axis_in_palm": [np.sin(u * 2 * np.pi), 0.0, np.cos(u * 2 * np.pi)],
            "palm_distance_m": 0.05,
            "hand_contact_digits": ["index", "thumb"] if hand is None or hand[i] else [],
            "other_contact": bool(external is not None and external[i]),
        }
        for i, u in enumerate(turns)
    ]


@unittest.skipUnless(find_spec("gymnasium_robotics"), "ADROIT extra is unavailable")
class PenSpinMeasureTest(unittest.TestCase):
    def test_clockwise_projection_crosses_the_branch_cut_without_losing_turns(self):
        from hl_lab.adroit.spin import rotations

        turns = np.linspace(0.38, -1.87, 1001)
        result = rotations(trace(turns), 0.002)
        self.assertTrue(result["sustained"])
        self.assertAlmostEqual(result["signed_turns"], -2.25)

    def test_back_and_forth_rotation_has_small_net_excursion(self):
        from hl_lab.adroit.spin import rotations

        turns = 0.5 * np.sin(np.linspace(0, 8 * np.pi, 1101))
        result = rotations(trace(turns), 0.002)
        self.assertFalse(result["sustained"])
        self.assertLessEqual(abs(result["signed_turns"]), 1.0 + 1e-10)

    def test_contact_gap_and_support_on_another_body_split_the_interval(self):
        from hl_lab.adroit.spin import rotations

        turns = np.linspace(0, 2.5, 1251)
        hand = np.ones(len(turns), dtype=bool)
        hand[600:652] = False
        external = np.zeros(len(turns), dtype=bool)
        external[625] = True
        for samples in (trace(turns, hand=hand), trace(turns, external=external)):
            with self.subTest(samples=samples[len(samples) // 2]):
                result = rotations(samples, 0.002)
                self.assertFalse(result["sustained"])
                self.assertLess(abs(result["signed_turns"]), 1.5)
