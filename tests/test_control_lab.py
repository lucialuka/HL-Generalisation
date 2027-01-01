import json
import unittest
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from hl_lab.agent import Proposal
from hl_lab.bench import Protocol, run_protocol
from hl_lab.bench_study import BenchTrial, report
from hl_lab.control import Controller, Plan
from hl_lab.experiment import simulate
from hl_lab.memory import Archive, Experience
from hl_lab.model import MAX_DELAY, Structure, exchange
from hl_lab.plant import SCENARIOS
from hl_lab.recorded_tanks import Recording, diagnose, diagnose_flow
from hl_lab.shared_supply import allocate, run_network
from hl_lab.supervisor import portfolio


class ControlTests(unittest.TestCase):
    def test_ring_exchange_conserves_total_flow(self):
        y = np.array([0.23, 0.57, 0.41, 0.18, 0.31, 0.42])
        for law in ("linear", "sqrt"):
            for offset in (1, 2):
                self.assertAlmostEqual(float(exchange(y, law, offset).sum()), 0.0)

    def test_envelope_and_latched_interlock(self):
        controller = Controller(Plan.initial("linear", 2))
        preview = np.full((MAX_DELAY + 2, 2), 0.45)
        command = controller.act(np.zeros(2), preview, np.zeros(2))
        self.assertTrue(np.all((0 <= command) & (command <= 0.24)))
        np.testing.assert_array_equal(controller.act(np.array([0.99, 0.25]), preview, np.zeros(2)), [0, 0])
        np.testing.assert_array_equal(controller.act(np.array([0.20, 0.25]), preview, np.zeros(2)), [0, 0])

    def test_activation_is_bumpless(self):
        controller = Controller(Plan.initial("linear", 2))
        preview = np.full((MAX_DELAY + 2, 2), 0.35)
        y, probe = np.full(2, 0.35), np.zeros(2)
        for _ in range(20):
            old = controller.act(y, preview, probe)
        controller.install(Plan(Structure("linear", 5, 1), np.tile([4.2, 3.5, 2.7], (2, 1))))
        np.testing.assert_allclose(controller.act(y, preview, probe), old)

    def test_deterministic_trajectories_and_reversible_shift(self):
        scenario = SCENARIOS["rc-delay-return"]
        first, second = [simulate(scenario, "switch", 1001) for _ in range(2)]
        self.assertEqual(first.events, second.events)
        self.assertEqual(first.metrics["post_mae"], second.metrics["post_mae"])
        self.assertTrue(first.metrics["one_shot"])
        self.assertLess(first.metrics["return_s"], 2.4)
        self.assertEqual(first.metrics["false_switches"], 0)

    def test_unobservable_delay_does_not_trigger_a_switch(self):
        trial = simulate(SCENARIOS["rc-quiet"], "composed", 1001)
        self.assertEqual(trial.metrics["phase_switches"], 0)
        self.assertFalse(trial.metrics["one_shot"])

    def test_activation_latency_does_not_block_the_action_sequence(self):
        scenario = SCENARIOS["rc-composed"]
        fast = simulate(scenario, "composed", 3001).metrics
        delayed = simulate(scenario, "composed", 3001, activation_lag=1).metrics
        self.assertGreaterEqual(delayed["detection_s"], fast["detection_s"] + 1 - 1e-9)
        self.assertEqual(delayed["trip_ticks"], 0)

    def test_compose_unseen_signature(self):
        archive = Archive(
            (
                Experience(Structure("linear", 10), (4.5, 3.6), 0.001, "lag/11"),
                Experience(Structure("linear", offset=1), (4.2, 3.5, 2.8), 0.001, "link/11"),
            )
        )
        combined = Structure("linear", 10, 1)
        self.assertNotIn(combined, portfolio("linear", 6, "episode", archive))
        self.assertIn(combined, portfolio("linear", 6, "composed", archive))
        self.assertAlmostEqual(archive.prior(combined, np.array([4.3, 3.6]), True)[2], 2.8)

    def test_agent_proposal_is_bounded(self):
        proposal = {
            "version": 1,
            "name": "neighbors",
            "law": "linear",
            "extra_delays": [],
            "extra_offsets": [2],
            "rationale": "observed coupling",
        }
        specs = Proposal.parse(proposal).structures
        self.assertIn(Structure("linear", 10, 2), specs)
        with self.assertRaises(ValueError):
            Proposal.parse({**proposal, "extra_delays": [25]})
        with self.assertRaises(ValueError):
            Proposal.parse({**proposal, "code": "arbitrary source"})

    def test_shared_supply_limits_are_reported_with_json_safe_types(self):
        commands, ratio = allocate([np.array([0.5, 0.9]), np.array([0.75])], 1.1)
        self.assertLess(ratio, 1)
        self.assertAlmostEqual(sum(zone.sum() for zone in commands), 1.1)
        output = run_network("composed", 5001, Archive())
        self.assertTrue(json.dumps(output, allow_nan=False))
        self.assertEqual(len(output["zones"]), 3)

    def test_recorded_replay_decisions_do_not_use_leak_labels(self):
        height = np.full((90, 3), 0.2)
        height[50:, 0] -= np.linspace(0, 0.04, 40)
        pump = np.zeros((90, 2))
        labels = np.zeros((90, 2), dtype=bool)
        changed = labels.copy()
        changed[50:, 0] = True
        prior = np.array([0.012, 0.016, 0.004, 0.0048, 0.0106, 0.008])
        _, first = diagnose(Recording(height, pump, labels, ()), prior, 0.004, "composed")
        _, second = diagnose(Recording(height, pump, changed, ((1, 50),)), prior, 0.004, "composed")
        self.assertEqual(first, second)

    def test_pressure_forecast_cannot_use_future_inflow(self):
        recording = Recording(np.full((90, 3), 0.20), np.zeros((90, 2)), np.zeros((90, 2), dtype=bool), ())
        inflow = np.zeros((90, 2))
        changed = inflow.copy()
        changed[51:, 0] = 1
        prior = np.array([0.012, 0.016, 0.004, 0.0048, 0.0106, 0.008])
        _, first = diagnose_flow(recording, inflow, prior)
        _, second = diagnose_flow(recording, changed, prior)
        self.assertEqual(first[50]["predicted_m"], second[50]["predicted_m"])
        self.assertNotEqual(first[51]["predicted_m"], second[51]["predicted_m"])


class EmulatedTransport:
    def __init__(self, deadline_failure=False):
        self.messages = deque()
        self.deadline_failure = deadline_failure
        self.stopped = False

    def write(self, data):
        operation, *fields = data.decode("ascii").split()
        if operation == "HELLO":
            self.messages.append(b"READY 1 20000\n")
        elif operation == "ARM":
            self.messages.extend([b"ARMED\n", b"S 0 0 0 365 370\n"])
        elif operation == "SET":
            step, a, b = map(int, fields)
            age = 20001 if self.deadline_failure else 1150
            self.messages.append(f"A {step} {age} {a} {b}\n".encode("ascii"))
            self.messages.append(f"S {step + 1} {(step + 1) * 20000} 0 370 365\n".encode("ascii"))
        elif operation == "STOP":
            self.stopped = True
            self.messages.append(b"STOPPED\n")

    def readline(self, size):
        return self.messages.popleft() if self.messages else b""


class BenchTests(unittest.TestCase):
    def test_bench_trace_and_independent_report(self):
        transport = EmulatedTransport()
        with TemporaryDirectory() as directory:
            trace = Path(directory) / "fixture.jsonl"
            summary = run_protocol(Protocol(transport), trace, 2, 1001, "nominal", "fixed", Archive())
            self.assertEqual(summary["samples"], 100)
            self.assertEqual(summary["board_command_p99_us"], 1150)
            self.assertEqual(summary["status"], "finished")
            self.assertTrue(transport.stopped)
            trial = BenchTrial.read(trace)
            self.assertEqual(len(trial.frames), 100)
            self.assertTrue(trial.score()["complete"])
            result = report([trace], Path(directory) / "report.json")
            self.assertEqual(result["summary"][0]["completed"], 1)

    def test_a_late_command_stops_and_preserves_failure(self):
        transport = EmulatedTransport(deadline_failure=True)
        with TemporaryDirectory() as directory:
            trace = Path(directory) / "fixture.jsonl"
            summary = run_protocol(Protocol(transport), trace, 2, 1001, "nominal", "fixed", Archive())
            self.assertEqual(summary["status"], "failed")
            self.assertIn("deadline", summary["error"])
            self.assertTrue(transport.stopped)
            persisted = json.loads(trace.read_text().splitlines()[-1])
            self.assertEqual(persisted["status"], "failed")


if __name__ == "__main__":
    unittest.main()
