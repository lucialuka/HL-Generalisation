"""Run the native ADROIT command clock while a worker plans future commands."""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from copy import copy
from pathlib import Path
from queue import Empty, SimpleQueue
from types import SimpleNamespace

import mujoco
import numpy as np
from adroit_spin_feedback import reference_states
from adroit_spin_library import LibraryRecovery, successful
from adroit_spin_recovery import (
    RECOVERY_EXECUTE,
    RECOVERY_HORIZON,
    TRACK_EXECUTE,
    TRACK_HORIZON,
    Phase,
    load_actions,
    reset_cases,
)

from hl_lab.adroit.demos import file_sha256
from hl_lab.adroit.model import make
from hl_lab.adroit.spin import SpinTrace, held_at_end, reset_pen, rotations
from hl_lab.adroit.validate import require_commissioning, write_report


def advance(task, command, trace, phase):
    task.data.ctrl[:] = task.act_mean + task.act_rng * command
    for _ in range(task.frame_skip):
        mujoco.mj_step(task.model, task.data)
        trace.observe()
        phase.observe(trace.samples[-1])


def shadow_task(task):
    return SimpleNamespace(
        model=task.model,
        data=mujoco.MjData(task.model),
        fullpath=task.fullpath,
        dt=task.dt,
        frame_skip=task.frame_skip,
        act_mean=task.act_mean,
        act_rng=task.act_rng,
    )


@contextmanager
def live_view(task):
    from mujoco import viewer

    model = copy(task.model)
    model.geom_group[model.geom_bodyid == model.body("target").id] = 5
    sample = mujoco.MjData(model)
    mujoco.mj_copyData(sample, model, task.data)
    state_type = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(model, state_type))
    with (
        viewer.launch_passive(
            model, sample, show_left_ui=False, show_right_ui=False
        ) as display,
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="pen-view") as graphics,
    ):
        with display.lock():
            display.cam.lookat[:] = [-0.033, -0.238, 0.24]
            display.cam.distance = 0.66
            display.cam.azimuth = 129
            display.cam.elevation = -40
            display.opt.geomgroup[5] = False
        display.sync(state_only=True)
        pending = None

        def draw(seed, mode, turns, orientation):
            model.body_quat[:] = orientation
            mujoco.mj_setState(model, sample, state, state_type)
            display.set_texts(
                (
                    mujoco.mjtFontScale.mjFONTSCALE_150,
                    mujoco.mjtGridPos.mjGRID_TOPLEFT,
                    "Reset\nControl mode\nPeak retained turns\nSimulation time",
                    f"{seed}\n{mode.title()}\n{turns:.2f}\n{sample.time:.2f} s",
                )
            )
            display.sync(state_only=True)

        def show(seed, mode, turns):
            nonlocal pending
            if not display.is_running() or (pending is not None and not pending.done()):
                return
            if pending is not None:
                pending.result()
            mujoco.mj_getState(task.model, task.data, state, state_type)
            pending = graphics.submit(
                draw, seed, mode, turns, task.model.body_quat.copy()
            )

        yield show
        if pending is not None:
            pending.result()


class PacedRun:
    def __init__(self, task, actions, reference, args):
        self.task = task
        self.actions = actions
        self.reference = reference
        self.preview = shadow_task(task)
        self.preview_trace = SpinTrace(self.preview)
        self.controller = LibraryRecovery(self.preview, actions, reference, args)
        self.controller.tracking.candidates = args.track_candidates
        self.interval_ns = round(1e9 * task.dt)
        self.intermediate = not args.final_only
        self.track_lead = args.track_lead
        self.turn_lead = args.turn_lead
        self.worker = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="pen-planner"
        )
        self.worker.submit(lambda: None).result()

    def close(self):
        self.worker.shutdown(wait=True)
        self.controller.close()

    def plan(self, prefix, phase, mode, start, previous, rng, published):
        task = self.preview
        self.preview_trace.samples.clear()
        for command in prefix:
            advance(task, command, self.preview_trace, phase)
        expected = np.r_[task.data.qpos, task.data.qvel]

        def offer(plan, unsafe=False, complete=False):
            plan = plan.copy()
            published.put((time.perf_counter_ns(), plan, expected, unsafe, complete))

        on_plan = offer if self.intermediate else None
        unsafe = False
        if mode == "track":
            indices = np.minimum(
                start + np.arange(TRACK_HORIZON), len(self.actions) - 1
            )
            plan = self.controller.tracking.choose(
                self.actions[indices], previous, start, rng, on_plan=on_plan
            )
            if start >= 104 and phase.peak >= 0.93:
                unsafe = not self.controller.forecast.predict(plan[None], phase.gap)[
                    "feasible"
                ][0]
        else:
            plan = self.controller.optimize(previous, phase, rng, mode, on_plan=on_plan)
        offer(plan, unsafe, complete=True)
        return time.perf_counter_ns()

    def run(self, env, seed, shift, show=None):
        reset_pen(env, seed, shift)
        task = self.task
        self.controller.forecast.reset()
        phase = Phase(task.model.opt.timestep)
        trace = SpinTrace(task)
        rng = np.random.default_rng(seed)
        commands = np.concatenate(
            (
                self.actions.copy(),
                np.repeat(self.actions[-1:], RECOVERY_HORIZON, axis=0),
            )
        )
        known_reference = np.array_equal(task.data.qpos, self.reference[0])
        history, requests, switches, jitter = [], [], [], []
        pending = None
        next_request = 0
        unsafe = False
        mode = "track"
        begin = time.perf_counter_ns() + 20_000_000
        for tick in range(len(self.actions)):
            deadline = begin + tick * self.interval_ns
            slack = deadline - time.perf_counter_ns()
            if slack > 0:
                time.sleep(slack / 1e9)

            if (
                mode == "track"
                and not known_reference
                and tick >= 104
                and phase.peak >= 0.93
            ):
                plateau = (
                    phase.progress >= 0.93 and phase.progress - history[-16] < 0.025
                )
                if unsafe or plateau:
                    mode = "turn"
                    next_request = tick
                    switches.append(
                        {
                            "tick": tick,
                            "mode": mode,
                            "reason": "forecast" if unsafe else "plateau",
                            "turns": phase.progress,
                        }
                    )
            if mode == "turn" and phase.peak >= 2:
                mode = "catch"
                next_request = tick
                switches.append({"tick": tick, "mode": mode, "turns": phase.progress})
            history.append(phase.progress)

            if pending is not None:
                future, request, published = pending
                if tick == request["activate_tick"]:
                    winner = None
                    while True:
                        try:
                            candidate = published.get_nowait()
                        except Empty:
                            break
                        if candidate[0] <= deadline:
                            winner = candidate
                    if winner is None:
                        request["outcome"] = "late"
                    else:
                        ready, plan, expected, predicted_unsafe, complete = winner
                        request["published_ms"] = (
                            ready - request["submitted_ns"]
                        ) / 1e6
                        request["complete_plan"] = complete
                        if request["mode"] != mode:
                            request["outcome"] = "superseded"
                        elif not np.array_equal(
                            expected, np.r_[task.data.qpos, task.data.qvel]
                        ):
                            request["outcome"] = "state_mismatch"
                        else:
                            if mode != "track":
                                commands[tick:] = plan[-1]
                            commands[tick : tick + len(plan)] = plan
                            unsafe = predicted_unsafe
                            request["outcome"] = "applied"
                if tick >= request["activate_tick"] and future.done():
                    request["compute_ms"] = (
                        future.result() - request["submitted_ns"]
                    ) / 1e6
                    pending = None

            period = TRACK_EXECUTE if mode == "track" else RECOVERY_EXECUTE
            lead = self.track_lead if mode == "track" else self.turn_lead
            activation = tick + lead
            if (
                pending is None
                and not known_reference
                and tick >= next_request
                and activation < len(self.actions)
            ):
                submitted = time.perf_counter_ns()
                mujoco.mj_copyData(self.preview.data, task.model, task.data)
                horizon = TRACK_HORIZON if mode == "track" else RECOVERY_HORIZON
                request = {
                    "tick": tick,
                    "activate_tick": activation,
                    "mode": mode,
                    "submitted_ns": submitted,
                    "deadline_ms": (begin + activation * self.interval_ns - submitted)
                    / 1e6,
                }
                published = SimpleQueue()
                future = self.worker.submit(
                    self.plan,
                    commands[tick:activation].copy(),
                    copy(phase),
                    mode,
                    activation,
                    commands[activation : activation + horizon].copy(),
                    rng,
                    published,
                )
                requests.append(request)
                pending = (future, request, published)
                next_request = tick + period
            jitter.append((time.perf_counter_ns() - deadline) / 1e6)
            advance(task, commands[tick], trace, phase)
            if show is not None and tick % 3 == 0:
                show(seed, mode, phase.peak)
            known_reference = known_reference and np.array_equal(
                task.data.qpos, self.reference[tick + 1]
            )
        if pending is not None:
            future, request, _ = pending
            request["compute_ms"] = (future.result() - request["submitted_ns"]) / 1e6
            if "outcome" not in request:
                raise RuntimeError(
                    "The final job missed its scheduled decision boundary"
                )
        for request in requests:
            request.pop("submitted_ns")
            if (
                request["outcome"] == "applied"
                and request["published_ms"] > request["deadline_ms"]
            ):
                raise RuntimeError("A plan was applied after its publication deadline")
        row = {
            "seed": seed,
            "shift": shift.tolist(),
            "spin": rotations(trace.samples, phase.dt),
            "hold": held_at_end(trace.samples, phase.dt),
            "warnings": int(task.data.warning.number.sum()),
            "switches": switches,
            "requests": requests,
            "command_jitter_p99_ms": float(np.percentile(jitter, 99)),
            "command_jitter_max_ms": max(jitter),
            "command_ticks_late_by_period": sum(dt >= 1000 * task.dt for dt in jitter),
        }
        return row, commands[: len(self.actions)], trace.samples


def run(args):
    require_commissioning(args.audit)
    actions = load_actions(args.reference)
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "cohort": args.cohort,
        "controller": args.policy,
        "bank_sha256": file_sha256(args.bank),
        "motion_sha256": file_sha256(args.reference),
        "neighbors": args.neighbors,
        "track_candidates": args.track_candidates,
        "publish_intermediate": not args.final_only,
        "live_view": args.view,
        "track_period_ticks": TRACK_EXECUTE,
        "recovery_period_ticks": RECOVERY_EXECUTE,
        "track_deadline_ticks": args.track_lead,
        "recovery_deadline_ticks": args.turn_lead,
        "command_ticks": len(actions),
        "results": [],
    }
    cases = reset_cases(args.cohort, args.trials, args.offset)
    with make("pen") as env, ExitStack() as stack:
        controller = PacedRun(
            env.unwrapped, actions, reference_states(env, actions), args
        )
        try:
            sources = controller.controller.bank.seeds.tolist()
            if set(sources).intersection(s for s, _ in cases if s != 8921):
                raise ValueError("The paced test contains a library source reset")
            report["bank_seeds"] = sources
            best = (-1, -np.inf)
            show = stack.enter_context(live_view(env.unwrapped)) if args.view else None
            for seed, shift in cases:
                row, commands, trace = controller.run(env, seed, shift, show)
                merit = (successful(row), abs(row["spin"]["signed_turns"]))
                if seed != 8921 and merit > best:
                    best = merit
                    np.save(args.output / "actions.npy", commands)
                    report["saved_motion_sha256"] = file_sha256(
                        args.output / "actions.npy"
                    )
                    write_report(
                        args.output / "trace.json", {"trial": row, "samples": trace}
                    )
                    report["saved_case"] = seed
                report["results"].append(row)
                write_report(args.output / "report.json", report)
                late = sum(r["outcome"] == "late" for r in row["requests"])
                print(
                    f"seed={seed} turns={row['spin']['signed_turns']:.3f} held={row['hold']['held']} late_plans={late} late_commands={row['command_ticks_late_by_period']}",
                    flush=True,
                )
        finally:
            controller.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "bank", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--cohort",
        choices=("matched", "holdout", "confirmation"),
        default="confirmation",
    )
    parser.add_argument(
        "--policy", choices=("lookup", "forecast", "adaptive"), default="forecast"
    )
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--neighbors", type=int, default=14)
    parser.add_argument("--track-candidates", type=int, default=26)
    parser.add_argument("--track-lead", type=int, default=TRACK_EXECUTE)
    parser.add_argument("--turn-lead", type=int, default=RECOVERY_EXECUTE)
    parser.add_argument("--final-only", action="store_true")
    parser.add_argument(
        "--view",
        action="store_true",
        help="show the native simulation and controller state",
    )
    parser.add_argument(
        "--audit", type=Path, default=Path("runs/adroit/commissioning/report.json")
    )
    args = parser.parse_args()
    if (
        min(args.trials, args.threads, args.neighbors, args.track_candidates) < 1
        or args.offset < 0
    ):
        parser.error("All counts must be positive and offset nonnegative")
    if (
        not 1 <= args.track_lead <= TRACK_EXECUTE
        or not 1 <= args.turn_lead <= RECOVERY_EXECUTE
    ):
        parser.error(
            "Plan lead must be between one command tick and its planning period"
        )
    run(args)


if __name__ == "__main__":
    main()
