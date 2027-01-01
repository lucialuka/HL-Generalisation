"""Exercise the physics boundary with known development cases."""

import importlib.util
import unittest

import numpy as np

HAS_MUJOCO = importlib.util.find_spec("mujoco") is not None


@unittest.skipUnless(HAS_MUJOCO, "requires the MuJoCo physics extra")
class PhysicsLabTests(unittest.TestCase):
    def test_native_substeps_replay_the_same_commands_and_states(self):
        from hl_lab.physics.lab import run_case

        _, native = run_case("pen", "nominal", 311, "hybrid", capture=True)
        _, separate = run_case("pen", "nominal", 311, "hybrid", capture=True, batch=False)
        np.testing.assert_array_equal(native.qpos, separate.qpos)
        np.testing.assert_array_equal(native.control, separate.control)
        self.assertTrue(native.outcome["success"])
        self.assertGreater(native.outcome["finger_contact_ticks"], 0)

    def test_projected_support_loads_remain_nonnegative(self):
        from hl_lab.physics.acrobat import cop_loads

        feet = np.array([[0.2, 0.1], [0.2, -0.1], [-0.2, 0.1], [-0.2, -0.1]])
        for count in range(1, 5):
            for target in (np.zeros(2), np.array([0.04, 0.01]), np.array([-1.0, 1.0])):
                weights = cop_loads(feet[:count], target)
                self.assertTrue(np.all(weights >= 0))
                self.assertAlmostEqual(float(weights.sum()), 1)

    def test_pen_audit_detects_the_brief_torque_pair_without_changing_state(self):
        from hl_lab.physics.lab import run_case

        settings = {"transfer": "reach", "push": 0.018, "push_rate": 9.8, "brake_lead": 0.018}
        _, sampled = run_case("pen", "compound", 8212, "hybrid", settings, capture=True)
        _, audited = run_case("pen", "compound", 8212, "hybrid", settings, capture=True, audit=True)
        np.testing.assert_array_equal(sampled.qpos, audited.qpos)
        self.assertEqual(sampled.outcome["finger_contact_ticks"], 0)
        self.assertGreater(audited.outcome["loaded_finger_contact_substeps"], 0)
        self.assertTrue(audited.outcome["success"])

    def test_development_acrobat_inverts_and_recovers_on_its_feet(self):
        from hl_lab.physics.lab import run_case

        _, trial = run_case("acrobat", "nominal", 311, "hybrid")
        self.assertTrue(trial.outcome["success"])
        self.assertTrue(trial.outcome["inverted_in_flight"])
        self.assertFalse(trial.outcome["body_strike"])

    def test_recipe_cannot_change_the_physics_model(self):
        from hl_lab.physics.study import Recipe

        for parameters in ({"dt": 0.008}, {"push_rate": 40}, {"push": float("nan")}):
            with self.assertRaises(ValueError):
                Recipe("pen", "hybrid", parameters)
