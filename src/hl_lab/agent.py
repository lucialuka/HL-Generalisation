"""A typed extension contract and a regression gate outside the control process."""

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from .experiment import simulate
from .memory import Archive
from .model import Structure
from .plant import SCENARIOS
from .study import AGENT_SEEDS
from .supervisor import BASE_DELAYS, BASE_OFFSETS

MAX_EXTRA_MODELS = 12


@dataclass(frozen=True)
class Proposal:
    name: str
    law: str
    extra_delays: tuple[int, ...]
    extra_offsets: tuple[int, ...]
    rationale: str

    @property
    def structures(self) -> tuple[Structure, ...]:
        candidates = {
            Structure(self.law, delay, offset)
            for delay in set(BASE_DELAYS + self.extra_delays)
            for offset in set(BASE_OFFSETS + self.extra_offsets)
            if delay not in BASE_DELAYS or offset not in BASE_OFFSETS
        }
        return tuple(sorted(candidates))

    @classmethod
    def parse(cls, data: dict) -> "Proposal":
        keys = {"version", "name", "law", "extra_delays", "extra_offsets", "rationale"}
        if (
            not isinstance(data, dict)
            or data.keys() != keys
            or type(data["version"]) is not int
            or data["version"] != 1
        ):
            raise ValueError("expected version 1 and exactly the documented proposal fields")
        if (
            not isinstance(data["name"], str)
            or not 1 <= len(data["name"]) <= 64
            or not isinstance(data["rationale"], str)
            or not 1 <= len(data["rationale"]) <= 1000
        ):
            raise ValueError("invalid proposal name or rationale")
        for name in ("extra_delays", "extra_offsets"):
            if not isinstance(data[name], list) or len(data[name]) > 3:
                raise ValueError(f"{name} must be a list of at most three integers")
            for value in data[name]:
                Structure(
                    data["law"],
                    delay=value if name == "extra_delays" else 0,
                    offset=value if name == "extra_offsets" else 0,
                )
        proposal = cls(
            data["name"],
            data["law"],
            tuple(data["extra_delays"]),
            tuple(data["extra_offsets"]),
            data["rationale"],
        )
        if not 0 < len(proposal.structures) <= MAX_EXTRA_MODELS:
            raise ValueError(f"proposal must add 1 to {MAX_EXTRA_MODELS} structures")
        return proposal


def write_request(directory: Path, archive: Archive) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    scenario = SCENARIOS["rc-cross-link-dev"]
    telemetry: list[dict] = []
    trial = simulate(scenario, "composed", 210, archive, sink=telemetry.append, record_every=1)
    # Keep evaluator-only regime and injection labels out of the agent context.
    with (directory / "observations.jsonl").open("w") as handle:
        for frame in telemetry:
            frame.pop("truth")
            frame.pop("intervention", None)
            handle.write(json.dumps(frame, allow_nan=False) + "\n")
    failures = [event for event in trial.events if event["event"] != "intervention"]
    (directory / "request.md").write_text(
        "# Controller proposal\n\n"
        "Inspect observations.jsonl. A six-channel RC plant shows persistent residuals under the current models. "
        "Channels use cyclic index order. Test a parsimonious explanation using only these observations. "
        "The held-out test set is reserved for evaluation.\n\n"
        f"Observed controller events: {json.dumps(failures)}\n\n"
        "Observations are 20 ms apart. "
        "Inputs are the bounded commands. Network transfer conserves flow between neighbors "
        "at equal positive and negative relative offsets. Coupling at offset 1 and command delays "
        "of 0, 5 and 10 steps are already available.\n\n"
        "Return one version 1 JSON object with name, law, extra_delays, extra_offsets and rationale. "
        "Use law linear for the RC plant. Lists can have up to three integers each. Delays are "
        "bounded by 24 steps. Offsets are bounded by 4 nodes. Extensions are composed with the "
        "existing mechanisms and judged on regression trials before being usable by the controller.\n"
    )
    (directory / "requested-at.txt").write_text(datetime.now(UTC).isoformat() + "\n")


def _rows(scenario_name: str, archive: Archive, structures: tuple[Structure, ...]) -> list[dict]:
    return [
        simulate(SCENARIOS[scenario_name], "composed", seed, archive, extra=structures).metrics
        for seed in AGENT_SEEDS
    ]


def evaluate(path: Path, output: Path, archive: Archive, request: Path | None = None) -> dict:
    submitted = datetime.now(UTC)
    raw = json.loads(path.read_text())
    candidate = Proposal.parse(raw)
    cases = ("rc-cross-link-dev", "rc-nominal", "rc-drift", "rc-link", "rc-lag", "tank-link")
    results = []
    accepted = True
    for name in cases:
        baseline, proposed = _rows(name, archive, ()), _rows(name, archive, candidate.structures)
        shots_before = sum(row["one_shot"] for row in baseline)
        shots_after = sum(row["one_shot"] for row in proposed)
        delta = float(
            np.mean([after["post_mae"] - before["post_mae"] for before, after in zip(baseline, proposed)])
        )
        false_before = sum(row["false_switches"] for row in baseline)
        false_after = sum(row["false_switches"] for row in proposed)
        safe = all(not row["trip_ticks"] and not row["soft_limit_ticks"] for row in proposed)
        passed = safe and delta <= 0.012 and false_after <= false_before and shots_after >= shots_before
        if name == cases[0]:
            passed &= shots_after >= 4 and shots_after > shots_before
        results.append(
            {
                "scenario": name,
                "n": len(proposed),
                "baseline_one_shot": shots_before,
                "candidate_one_shot": shots_after,
                "delta_post_mae": delta,
                "baseline_false_switches": false_before,
                "candidate_false_switches": false_after,
                "passed": bool(passed),
            }
        )
        accepted &= passed
    receipt = {
        "version": 1,
        "accepted": bool(accepted),
        "proposal": raw,
        "regressions": results,
        "submitted_at": submitted.isoformat(),
        "evaluated_at": datetime.now(UTC).isoformat(),
    }
    if request:
        requested = datetime.fromisoformat((request / "requested-at.txt").read_text().strip())
        receipt["request_to_submission_s"] = (submitted - requested).total_seconds()
        receipt["request_to_verdict_s"] = (datetime.now(UTC) - requested).total_seconds()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    temporary.replace(output)
    return receipt


def load_release(path: Path | None) -> tuple[Structure, ...]:
    if path is None:
        return ()
    data = json.loads(path.read_text())
    if data.get("version") != 1 or data.get("accepted") is not True:
        raise ValueError("portfolio release did not pass its regression gate")
    return Proposal.parse(data["proposal"]).structures
