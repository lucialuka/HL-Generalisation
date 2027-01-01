"""Build a phase-indexed motion library and test its transfer on native ADROIT Pen."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from adroit_spin_feedback import reference_states
from adroit_spin_recovery import (
    RECOVERY_HORIZON,
    Phase,
    Recovery,
    load_actions,
    reset_cases,
)

from hl_lab.adroit.demos import file_sha256
from hl_lab.adroit.model import make
from hl_lab.adroit.spin import (
    SpinTrace,
    held_at_end,
    replay_actions,
    reset_pen,
    rotations,
)
from hl_lab.adroit.validate import require_commissioning, write_report

TRACK, TURN, CATCH = range(3)
MODE = {"track": TRACK, "turn": TURN, "catch": CATCH}
RESET_SCALE = np.array([0.001, 0.001, np.deg2rad(1)])
SHAPE_RANK = 8
PREFIX_TICKS = 8


def successful(row):
    return row["spin"]["signed_turns"] <= -2 and row["hold"]["held"]


def record_motion(env, actions, trial):
    reset_pen(env, trial["seed"], np.asarray(trial["shift"]))
    task = env.unwrapped
    data, model = task.data, task.model
    recorder = SpinTrace(task)
    phase = Phase(model.opt.timestep)
    q = [data.qpos.copy()]
    velocity = [data.qvel.copy()]
    progress = [0.0]
    for action in actions:
        data.ctrl[:] = task.act_mean + task.act_rng * action
        for _ in range(task.frame_skip):
            mujoco.mj_step(model, data)
            recorder.observe()
            phase.observe(recorder.samples[-1])
        q.append(data.qpos.copy())
        velocity.append(data.qvel.copy())
        progress.append(phase.progress)
    spin = rotations(recorder.samples, model.opt.timestep)
    hold = held_at_end(recorder.samples, model.opt.timestep)
    if spin != trial["spin"] or hold != trial["hold"] or data.warning.number.any():
        raise ValueError(
            f"The source motion on seed {trial['seed']} failed exact replay"
        )
    modes = np.full(len(actions), TRACK, dtype=np.int8)
    for transition in trial["switches"]:
        modes[transition["tick"] :] = MODE[transition["mode"]]
    if not trial["switches"]:
        plateau = next(t for t, turns in enumerate(progress) if turns >= 1.03)
        full_turn = next(t for t, turns in enumerate(progress) if turns >= 2)
        modes[plateau:full_turn] = TURN
        modes[full_turn:] = CATCH
    return np.asarray(q), np.asarray(velocity), np.asarray(progress), modes


def build(args):
    require_commissioning(args.audit)
    if args.output.exists():
        raise ValueError("Choose a fresh motion library path")
    sources = {}
    rows = []
    reference_digest = file_sha256(args.reference)
    with make("pen") as env:
        for folder in args.calibration:
            report = json.loads((folder / "report.json").read_bytes())
            if (
                report["cohort"] not in {"development", "library"}
                or report["controller"] != "recovery"
                or report["motion_sha256"] != reference_digest
            ):
                raise ValueError(
                    "The bank accepts recovery runs from the two calibration cohorts"
                )
            for trial in report["results"]:
                seed = trial["seed"]
                if not successful(trial) or seed in sources:
                    continue
                motion = folder / "motions" / f"{seed}.npy"
                digest = file_sha256(motion)
                if trial["motion_sha256"] != digest:
                    raise ValueError(f"The recorded commands changed for seed {seed}")
                commands = load_actions(motion)
                sources[seed] = digest
                rows.append(
                    (
                        commands,
                        *record_motion(env, commands, trial),
                        trial["shift"],
                        seed,
                    )
                )
    if len(rows) < 2:
        raise ValueError(
            "The library requires the reference and at least one perturbed success"
        )
    stacks = zip(*rows, strict=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        np.savez_compressed(
            stream,
            reference_sha256=reference_digest,
            source_sha256=list(sources.values()),
            **{
                name: np.stack(values)
                for name, values in zip(
                    ("actions", "q", "velocity", "progress", "mode", "shifts", "seeds"),
                    stacks,
                    strict=True,
                )
            },
        )
    print(f"Saved {len(rows)} verified clockwise spin-and-catch motions", flush=True)


class MotionBank:
    """Look up native motion fragments by pose, velocity and retained rotation."""

    def __init__(self, path, task, geometry, reference):
        with np.load(path, allow_pickle=False) as contents:
            bank = dict(contents)
        if bank["reference_sha256"].item() != file_sha256(reference):
            raise ValueError(
                "The bank and the tracking reference have different calibration"
            )
        self.shifts, self.actions, self.seeds = (
            bank["shifts"],
            bank["actions"],
            bank["seeds"],
        )
        self.geometry = geometry
        self.joint_scale = task.act_rng * np.sqrt(task.model.nu)
        self.offsets = np.arange(RECOVERY_HORIZON)
        self.rows = {}
        for mode in (TURN, CATCH):
            motion, tick = np.where(bank["mode"] == mode)
            q = bank["q"][motion, tick]
            feature = self.features(
                q, bank["velocity"][motion, tick], bank["progress"][motion, tick]
            )
            self.rows[mode] = (feature, q, motion, tick)

    def features(self, q, velocity, progress):
        axis, center, palm = self.geometry.evaluate(q)
        return np.concatenate(
            (
                axis / 0.42,
                (center - palm) / 0.017,
                velocity[..., self.geometry.position] / 0.22,
                velocity[..., self.geometry.orientation] / 7,
                q[..., :24] / (0.22 * self.joint_scale),
                velocity[..., :24] / (8 * self.joint_scale),
                np.asarray(progress)[..., None] / 0.22,
            ),
            axis=-1,
        )

    def at_reset(self, shift):
        score = np.linalg.norm((self.shifts - shift) / RESET_SCALE, axis=1)
        index = int(np.argmin(score))
        return self.actions[index], int(self.seeds[index])

    def motion_basis(self, mode, knot_ticks):
        _, _, motions, ticks = self.rows[MODE[mode]]
        indices = np.minimum(ticks[:, None] + knot_ticks, self.actions.shape[1] - 1)
        knots = self.actions[motions[:, None], indices]
        increments = (knots - knots[:, :1]).reshape(len(knots), -1)
        _, _, basis = np.linalg.svd(
            increments - increments.mean(axis=0), full_matrices=False
        )
        return basis[:SHAPE_RANK] * np.sqrt(increments.shape[1] / SHAPE_RANK)

    def query(self, task, phase, mode, neighbors):
        feature, poses, motions, ticks = self.rows[MODE[mode]]
        distance = np.linalg.norm(
            feature - self.features(task.data.qpos, task.data.qvel, phase.progress),
            axis=1,
        )
        selected = []
        chosen = {}
        for row in np.argsort(distance, kind="stable"):
            motion, tick = int(motions[row]), int(ticks[row])
            prior = chosen.setdefault(motion, [])
            if len(prior) >= 3 or any(abs(previous - tick) < 7 for previous in prior):
                continue
            selected.append(row)
            prior.append(tick)
            if len(selected) == neighbors:
                break
        ticks = np.minimum(
            ticks[selected, None] + self.offsets, self.actions.shape[1] - 1
        )
        return (
            self.actions[motions[selected, None], ticks],
            poses[selected],
            distance[selected],
        )


class LibraryRecovery(Recovery):
    def __init__(self, task, actions, states, args):
        super().__init__(task, actions, states, [], args.threads, 0, 242)
        self.bank = MotionBank(args.bank, task, self.forecast.geometry, args.reference)
        self.neighbors = args.neighbors
        self.policy = args.policy
        self.bases = (
            {
                mode: self.bank.motion_basis(mode, self.knot_ticks)
                for mode in ("turn", "catch")
            }
            if self.policy == "adaptive"
            else {}
        )

    def rollout_cost(self, forecasts, mode, spin_weight=2.5):
        angle = forecasts["phase"]
        cost = (
            14 * forecasts["radius"][:, -1]
            + forecasts["contact_cost"]
            + forecasts["limits_cost"]
            + 4 * ~forecasts["feasible"]
        )
        if mode == "turn":
            cost += spin_weight * (angle[:, -1] - angle[:, 0])
        else:
            speed = np.linalg.norm(np.diff(forecasts["centre"], axis=1), axis=2)
            angular = np.abs(np.diff(angle, axis=1))
            cost += (
                2.5 * speed[:, -8:].mean(axis=1) + 0.09 * angular[:, -8:].mean(axis=1)
            ) / self.task.dt
        cost[~forecasts["valid"]] = np.inf
        return cost

    def adapt(self, proposals, hold, phase, rng, mode, on_plan):
        width = np.full((4, 24), 0.43)
        centre = hold[self.knot_ticks]
        best = proposals[-2]
        best_score = np.inf
        if on_plan is not None:
            first = proposals[[0, 1, -2, -1]]
            scores = self.rollout_cost(self.forecast.predict(first, phase.gap), mode)
            index = np.argmin(scores)
            if np.isfinite(scores[index]):
                best, best_score = first[index], scores[index]
                on_plan(best)
        for iteration in range(2):
            source = proposals[rng.integers(len(proposals) - 1, size=24)]
            latent = (rng.standard_normal((24, SHAPE_RANK)) @ self.bases[mode]).reshape(
                24, 4, 24
            )
            around_source = source + self.blend @ (0.31 * latent)
            knots = centre + width * rng.standard_normal((36, 4, 24))
            guesses = np.clip(
                np.concatenate((around_source, self.blend @ knots)), -1, 1
            )
            front = proposals if iteration == 0 else best[None]
            candidates = np.concatenate((front, guesses))
            early = self.rollout_cost(
                self.forecast.predict(candidates[:, :PREFIX_TICKS], phase.gap),
                mode,
                4.5,
            )
            ordered = np.argsort(early, kind="stable")
            shortlist = np.unique(
                np.r_[
                    np.arange(min(4, len(front))),
                    ordered[:12],
                    rng.choice(len(candidates), 4, replace=False),
                ]
            )
            kept = candidates[shortlist]
            cost = self.rollout_cost(self.forecast.predict(kept, phase.gap), mode)
            good = np.flatnonzero(np.isfinite(cost))
            if not len(good):
                break
            elite = kept[good[np.argsort(cost[good], kind="stable")[:6]]]
            if cost[good].min() < best_score:
                best, best_score = elite[0], cost[good].min()
                if on_plan is not None:
                    on_plan(best)
            samples = elite[:, self.knot_ticks]
            centre = samples.mean(axis=0)
            width = np.maximum(0.10, 0.88 * samples.std(axis=0))
        return best

    def optimize(self, previous, phase, rng, mode, *, on_plan=None):
        task = self.task
        clips, poses, distance = self.bank.query(task, phase, mode, self.neighbors)
        if self.policy == "lookup":
            return clips[0]
        command = (task.data.ctrl - task.act_mean) / task.act_rng
        hold = np.broadcast_to(np.clip(command, -1, 1), clips.shape[1:])
        correction = np.clip(
            (poses[:4, :24] - task.data.qpos[:24]) / task.act_rng, -0.15, 0.15
        )
        fade = np.linspace(0.35, 0, RECOVERY_HORIZON)
        adaptive = np.clip(clips[:4] + fade[None, :, None] * correction[:, None], -1, 1)
        carry = hold if previous is None else previous
        proposals = np.concatenate((clips, adaptive, carry[None], hold[None]))
        if self.policy == "adaptive":
            return self.adapt(proposals, hold, phase, rng, mode, on_plan)
        forecast = self.forecast.predict(proposals, phase.gap)
        cost = self.rollout_cost(forecast, mode)
        cost[: len(clips) + len(adaptive)] += (
            0.13 * np.r_[distance, distance[: len(adaptive)]]
        )
        return proposals[np.argmin(cost)] if np.isfinite(cost).any() else hold


def test(args):
    require_commissioning(args.audit)
    actions = load_actions(args.reference)
    cases = reset_cases(args.cohort, args.trials, args.offset)
    args.output.mkdir(parents=True, exist_ok=False)
    result = {
        "cohort": args.cohort,
        "controller": args.policy,
        "bank_sha256": file_sha256(args.bank),
        "motion_sha256": file_sha256(args.reference),
        "neighbors": args.neighbors,
        "command_ticks": len(actions),
        "results": [],
    }
    with make("pen") as env:
        controller = LibraryRecovery(
            env.unwrapped, actions, reference_states(env, actions), args
        )
        result["bank_seeds"] = controller.bank.seeds.tolist()
        if set(result["bank_seeds"]).intersection(s for s, _ in cases if s != 8921):
            controller.close()
            raise ValueError("This test includes a source reset from the motion bank")
        best = (-1, -np.inf)
        try:
            for seed, shift in cases:
                if args.policy == "reset":
                    reset_pen(env, seed, shift)
                    before = env.unwrapped.model.opt.timestep
                    commands, donor = controller.bank.at_reset(shift)
                    spin, trace = replay_actions(env, commands)
                    row = {
                        "seed": seed,
                        "shift": shift.tolist(),
                        "spin": spin,
                        "hold": held_at_end(trace, before),
                        "donor_seed": donor,
                        "switches": [],
                        "warnings": spin["numerical_warnings"],
                    }
                else:
                    row, commands, trace = controller.run(
                        env, seed, shift, True, len(actions)
                    )
                result["results"].append(row)
                merit = (successful(row), abs(row["spin"]["signed_turns"]))
                if seed != 8921 and merit > best:
                    best = merit
                    result["saved_case"] = seed
                    np.save(args.output / "actions.npy", commands)
                    write_report(
                        args.output / "trace.json", {"trial": row, "samples": trace}
                    )
                print(
                    f"seed={seed} turns={row['spin']['signed_turns']:.3f} held={row['hold']['held']}",
                    flush=True,
                )
                write_report(args.output / "report.json", result)
        finally:
            controller.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="task", required=True)
    prepare = sub.add_parser("build")
    prepare.add_argument("reference", type=Path)
    prepare.add_argument("output", type=Path)
    prepare.add_argument("calibration", type=Path, nargs="+")
    evaluate = sub.add_parser("test")
    for name in ("reference", "bank", "output"):
        evaluate.add_argument(name, type=Path)
    evaluate.add_argument(
        "--cohort", choices=("matched", "holdout", "confirmation"), default="holdout"
    )
    evaluate.add_argument(
        "--policy",
        choices=("reset", "lookup", "forecast", "adaptive"),
        default="forecast",
    )
    evaluate.add_argument("--trials", type=int, default=20)
    evaluate.add_argument("--offset", type=int, default=0)
    evaluate.add_argument("--threads", type=int, default=5)
    evaluate.add_argument("--neighbors", type=int, default=14)
    for child in (prepare, evaluate):
        child.add_argument(
            "--audit", type=Path, default=Path("runs/adroit/commissioning/report.json")
        )
    args = parser.parse_args()
    if args.task == "build":
        build(args)
    else:
        if min(args.trials, args.threads, args.neighbors) < 1 or args.offset < 0:
            parser.error(
                "Trials, threads, and neighbors must be positive and offset nonnegative"
            )
        test(args)


if __name__ == "__main__":
    main()
