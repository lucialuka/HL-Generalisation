"""Test short-horizon tracking of the native spin and grasp under reset perturbations."""

import argparse
import time
from pathlib import Path

import mujoco
import numpy as np
from adroit_spin_search import PenKinematics
from mujoco.rollout import Rollout

from hl_lab.adroit.demos import file_sha256
from hl_lab.adroit.model import make
from hl_lab.adroit.spin import (
    SpinTrace,
    held_at_end,
    pen_reset_cases,
    reset_pen,
    rotations,
)
from hl_lab.adroit.validate import require_commissioning, write_report


def reference_states(env, actions):
    reset_pen(env, 8921, np.zeros(3))
    task = env.unwrapped
    path = [task.data.qpos.copy()]
    for action in actions:
        task.data.ctrl[:] = task.act_mean + task.act_rng * action
        mujoco.mj_step(task.model, task.data, nstep=task.frame_skip)
        path.append(task.data.qpos.copy())
    return np.asarray(path)


class TrackingSearch:
    """Choose bounded commands by matching a short stretch of the reference state."""

    def __init__(self, task, reference, horizon, candidates, threads):
        self.task = task
        self.model = task.model
        self.geometry = PenKinematics(self.model)
        self.reference = reference
        self.axes, self.positions, _ = self.geometry.evaluate(reference)
        self.pool = Rollout(nthread=threads)
        self.workers = [mujoco.MjData(self.model) for _ in range(threads)]
        self.spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
        self.horizon = horizon
        self.candidates = candidates
        fade = np.linspace(0, 1, horizon)
        self.blend = np.c_[1 - fade, fade]

    def choose(self, commands, previous, tick, rng, *, on_plan=None):
        task, model = self.task, self.model
        cap = len(self.reference) - 1
        ahead = np.minimum(tick + 1 + np.arange(self.horizon), cap)
        hand_error = (
            self.reference[tick, : model.nu] - task.data.qpos[: model.nu]
        ) / task.act_rng
        correction = np.clip(hand_error, -0.18, 0.18)
        initial = np.empty(mujoco.mj_stateSize(model, self.spec))
        mujoco.mj_getState(model, task.data, initial, self.spec)
        center = np.stack((0.34 * correction, 0.17 * correction))
        width = np.full_like(center, 0.10)
        for _ in range(2):
            knots = center + width * rng.standard_normal((self.candidates, 2, model.nu))
            candidates = np.clip(commands + self.blend @ knots, -1, 1)
            proposals = np.concatenate((commands[None], previous[None], candidates))
            controls = np.repeat(
                task.act_mean + proposals * task.act_rng, task.frame_skip, axis=1
            )
            states, _ = self.pool.rollout(
                model,
                self.workers,
                initial,
                controls,
                initial_warmstart=task.data.qacc_warmstart,
            )
            q = states[:, task.frame_skip - 1 :: task.frame_skip, 1 : 1 + model.nq]
            axes, positions, _ = self.geometry.evaluate(q)
            position_error = np.sum(
                ((positions - self.positions[ahead]) / 0.012) ** 2, axis=-1
            )
            direction_error = np.sum(((axes - self.axes[ahead]) / 0.30) ** 2, axis=-1)
            joint_error = np.mean(
                (
                    (q[..., : model.nu] - self.reference[ahead, : model.nu])
                    / task.act_rng
                )
                ** 2,
                axis=-1,
            )
            residual = position_error + direction_error + 0.3 * joint_error
            departure = np.mean((proposals - commands) ** 2, axis=(1, 2))
            cost = residual.mean(axis=1) + 0.4 * residual[:, -1] + 0.4 * departure
            valid = np.isfinite(cost) & np.isclose(
                states[:, -1, 0] - initial[0], self.horizon * task.dt
            )
            if not np.any(valid):
                return commands
            cost[~valid] = np.inf
            elite = proposals[np.argsort(cost)[:8]]
            previous = elite[0]
            if on_plan is not None:
                on_plan(previous)
            offsets = elite[:, [0, -1]] - commands[[0, -1]]
            center = offsets.mean(axis=0)
            width = np.maximum(0.027, 0.7 * offsets.std(axis=0))
        return previous


def run(args):
    require_commissioning(args.audit)
    actions = np.load(args.actions, allow_pickle=False)
    if (
        actions.ndim != 2
        or actions.shape[1] != 24
        or len(actions) < args.lookahead
        or not np.isfinite(actions).all()
        or np.max(np.abs(actions)) > 1
    ):
        raise ValueError(
            "Expected a bounded native command sequence longer than the look-ahead"
        )
    cases = pen_reset_cases(args.trials)
    results = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with make("pen") as env:
        reference = reference_states(env, actions)
        task = env.unwrapped
        planner = TrackingSearch(
            task, reference, args.lookahead, args.candidates, args.threads
        )
        try:
            for seed, shift in cases:
                reset_pen(env, seed, shift)
                recorder = SpinTrace(task)
                rng = np.random.default_rng(seed)
                previous = actions[: args.lookahead]
                delays = []
                for tick in range(0, len(actions), args.execute):
                    indices = np.minimum(
                        tick + np.arange(args.lookahead), len(actions) - 1
                    )
                    nominal = actions[indices]
                    before = time.perf_counter_ns()
                    plan = planner.choose(nominal, previous, tick, rng)
                    delays.append((time.perf_counter_ns() - before) / 1e6)
                    for action in plan[: min(args.execute, len(actions) - tick)]:
                        task.data.ctrl[:] = task.act_mean + task.act_rng * action
                        for _ in range(task.frame_skip):
                            mujoco.mj_step(task.model, task.data)
                            recorder.observe()
                    previous = np.concatenate(
                        (plan[args.execute :], nominal[-args.execute :])
                    )
                dt = task.model.opt.timestep
                rotation = rotations(recorder.samples, dt)
                grasp = held_at_end(recorder.samples, dt)
                row = {
                    "seed": seed,
                    "shift_xy_mm": (shift[:2] * 1000).tolist(),
                    "shift_objrx_deg": float(np.rad2deg(shift[2])),
                    "spin": rotation,
                    "hold": grasp,
                    "decision_median_ms": float(np.median(delays)),
                    "decision_p99_ms": float(np.percentile(delays, 99)),
                    "decisions_past_interval": sum(
                        value > args.execute * task.dt * 1000 for value in delays
                    ),
                    "decisions": len(delays),
                    "warnings": int(task.data.warning.number.sum()),
                }
                results.append(row)
                write_report(
                    args.output,
                    {
                        "scope": "Matched native Pen reset perturbations with bounded reference tracking",
                        "motion_sha256": file_sha256(args.actions),
                        "lookahead_ticks": args.lookahead,
                        "execute_ticks": args.execute,
                        "candidates_per_iteration": args.candidates,
                        "requested_perturbations": args.trials,
                        "results": results,
                    },
                )
                print(
                    f"{len(results)}/{len(cases)} seed={seed} turns={rotation['signed_turns']:.3f} "
                    f"held={grasp['held']} decision_p99={row['decision_p99_ms']:.2f}ms",
                    flush=True,
                )
        finally:
            planner.pool.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--audit", type=Path, default=Path("runs/adroit/commissioning/report.json")
    )
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--lookahead", type=int, default=12)
    parser.add_argument("--execute", type=int, default=4)
    parser.add_argument("--candidates", type=int, default=38)
    parser.add_argument("--threads", type=int, default=5)
    args = parser.parse_args()
    if (
        args.trials < 1
        or not 1 <= args.execute <= args.lookahead
        or args.candidates < 8
        or args.threads < 1
        or args.output.exists()
    ):
        parser.error(
            "Choose a fresh output, positive counts, and a valid command horizon"
        )
    run(args)


if __name__ == "__main__":
    main()
