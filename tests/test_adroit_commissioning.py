"""Guard the canonical dexterity entry point against partial model releases."""

import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory


@unittest.skipUnless(find_spec("gymnasium_robotics"), "ADROIT extra is unavailable")
class AdroitCommissioningTests(unittest.TestCase):
    def test_uses_all_four_named_models_and_requires_the_full_report(self):
        from hl_lab.adroit.model import FINGERS, HAND_JOINTS, TASKS
        from hl_lab.adroit.validate import require_commissioning, validate

        with TemporaryDirectory() as temp:
            path = Path(temp) / "audit.json"
            report = validate(path)
            self.assertTrue(report["passed"])
            self.assertEqual(set(report["tasks"]), set(TASKS))
            self.assertEqual(len(HAND_JOINTS), 24)
            self.assertEqual(len(FINGERS), 5)
            for task in TASKS.values():
                row = report["tasks"][task.label.lower()]
                self.assertTrue(row["assets"]["passed"])
                self.assertTrue(row["topology"]["checks"]["five_articulated_fingertips"])
                self.assertTrue(row["wrapper_parity"]["passed"])
            self.assertTrue(report["tasks"]["pen"]["fingertip_contact_and_refinement"]["passed"])
            require_commissioning(path)
            del report["tasks"]["hammer"]
            path.write_text(json.dumps(report))
            with self.assertRaises(ValueError):
                require_commissioning(path)

    def test_batched_hammer_prediction_matches_the_native_goal_clock(self):
        import numpy as np

        from hl_lab.adroit.hammer import HammerSearch, contact_audit
        from hl_lab.adroit.model import make
        from hl_lab.adroit.planning import Candidate

        with make("hammer") as env:
            base = env.unwrapped
            nail = int(base.model.joint("nail_dir").qposadr[0])
            actions = np.zeros((12, base.model.nu))
            candidate = Candidate(0, 1.0, actions)
            search = HammerSearch(base, 2)
            try:
                for position in (0.0, 0.075, 0.079, 0.080):
                    env.reset(seed=5101)
                    qpos, qvel = base.data.qpos.copy(), base.data.qvel.copy()
                    qpos[nail], qvel[nail] = position, 0.9
                    base.set_state(qpos, qvel)
                    predicted = int(search.predict([candidate])[0, 0])
                    audited = contact_audit(base, actions)["audited_goal_ticks"]
                    measured = sum(int(env.step(action)[-1]["success"]) for action in actions)
                    self.assertEqual(predicted, measured)
                    self.assertEqual(audited, measured)
            finally:
                search.close()
