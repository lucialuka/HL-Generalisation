import unittest

import numpy as np

from hl_lab.recorded_tanks import LocalBalance, Recording, diagnose_cuts
from hl_lab.thermal import (
    LAG,
    PowerRates,
    ThermalArchive,
    ThermalController,
    ThermalRates,
)
from hl_lab.zema import (
    HEALTHY,
    OPTIONS,
    PREFIXES,
    SUPPORTS,
    Cycles,
    _phase_margin,
    evaluate_cycles,
)


class ThermalTests(unittest.TestCase):
    def run_controller(self, injected_delay: int) -> list[tuple[int, int]]:
        rates = ThermalRates(0.13, 0.65, 0.02)
        archive = ThermalArchive(
            rates, ThermalRates(0.13, 0.45, 0.02), PowerRates(2, 0.2), PowerRates(1.3, 0.2)
        )
        controller = ThermalController("centered-power", archive)
        input_history = []
        old_input = 0.0
        temperature = 0.0
        changes = []
        rng = np.random.default_rng(121)
        for step in range(130):
            power = 0.2 + 2.0 * old_input + 0.018 * rng.normal()
            request, changed = controller.act(temperature, power, 2.0, 0.18 * rng.choice([-1, 1]))
            self.assertTrue(0.0 <= request <= 1.0)
            input_history.append(request)
            delay = injected_delay if step >= 56 else 0
            old_input = input_history[step - delay] * (0.65 if step >= 56 else 1.0)
            temperature += rates.bias + rates.gain * old_input - rates.cooling * temperature
            if changed:
                changes.append((step, controller.delay))
        return changes

    def test_centered_power_respects_a_gain_step(self):
        self.assertEqual(self.run_controller(0), [])

    def test_centered_power_selects_the_new_delay(self):
        changes = self.run_controller(LAG)
        self.assertEqual([delay for _, delay in changes], [LAG])
        self.assertGreaterEqual(changes[0][0], 56)
        self.assertLessEqual(changes[0][0], 80)


class LocalBalanceTests(unittest.TestCase):
    def test_middle_tank_cut_isolates_the_outlet_during_a_pump_increase(self):
        height = np.full((80, 3), 0.20)
        inflow = np.zeros((80, 2))
        inflow[30:, 0] = 0.28
        for k in range(30, len(height)):
            height[k, 0] = height[k - 1, 0] + 0.01 * inflow[k, 0]
            height[k, 1] = height[k - 1, 1] - 0.008 * np.sqrt(height[k - 1, 1])
        labels = np.zeros((80, 2), dtype=bool)
        labels[30:, 1] = True
        history = Recording(height, inflow, labels, ((2, 30),))
        archive = np.array([0.0, 0.0, 0.01, 0.0, 0.007, 0.008])
        cuts = (
            LocalBalance(np.array([0.0, 0.01, 0.007]), 0.004, 0.002),
            LocalBalance(np.array([0.0, 0.0, 0.008]), 0.004, 0.002),
        )
        metrics, frames = diagnose_cuts(history, inflow, archive, cuts)
        self.assertEqual([event["selected"] for event in metrics["switches"]], [[2]])
        self.assertLessEqual(metrics["first_selection"][0]["latency_s"], 7)
        changed_labels = Recording(height, inflow, np.zeros_like(labels), ())
        self.assertEqual(diagnose_cuts(changed_labels, inflow, archive, cuts)[1], frames)

    def test_dry_tanks_have_no_observable_outlet_rate(self):
        values = np.zeros((30, 3))
        inputs = np.zeros((30, 2))
        record = Recording(values, inputs, np.zeros((30, 2), dtype=bool), ())
        cuts = (
            LocalBalance(np.array([0.0, 0.01, 0.007]), 0.004, 0.002),
            LocalBalance(np.array([0.0, 0.0, 0.008]), 0.004, 0.002),
        )
        metrics, frames = diagnose_cuts(record, inputs, np.zeros(6), cuts)
        self.assertEqual(metrics["switches"], [])
        self.assertEqual(frames[-1]["cut_rates"], [None, None])


class HydraulicTransferTests(unittest.TestCase):
    def test_phase_margin_profiles_over_alternate_severities(self):
        active = np.flatnonzero(SUPPORTS.sum(axis=1) == 1)
        nearest = active[0]
        same_mask = np.flatnonzero(np.all(SUPPORTS == SUPPORTS[nearest], axis=1))
        errors = np.full((1, len(OPTIONS)), 3.0)
        errors[0, same_mask] = 1.01
        errors[0, nearest] = 1.0
        np.testing.assert_allclose(_phase_margin(errors, np.array([nearest]), np.array([1.0])), [2.0])

    def test_isolated_calibration_recovers_unseen_additive_settings(self):
        repeated = np.repeat(OPTIONS, 3, axis=0)
        values = np.column_stack(
            [(repeated[:, level] - nominal) / 10 for level, nominal in enumerate(HEALTHY)]
        )
        features = np.repeat(values[:, None, :], len(PREFIXES), axis=1)
        cycles = Cycles(features, repeated, np.ones(len(repeated), dtype=bool))
        report, settings = evaluate_cycles(cycles, 1)
        self.assertEqual(report["calibration_settings"], 11)
        self.assertEqual(report["held_out_settings"], 133)
        self.assertEqual(report["methods_by_prefix"][-1]["methods"]["additive"]["exact"], 1.0)
        self.assertEqual(report["phase_then_severity"]["correct_final_settings"], 133)
        self.assertTrue(all(row["phase_committed_s"] == 2 for row in settings))
