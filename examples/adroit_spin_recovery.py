"""Forecast solved contacts and switch between Pen tracking, rotation and grasping."""

import argparse
import time
from pathlib import Path

import mujoco
import numpy as np
from adroit_spin_feedback import TrackingSearch, reference_states
from adroit_spin_search import PenKinematics
from mujoco.rollout import Rollout

from hl_lab.adroit.demos import file_sha256
from hl_lab.adroit.model import make
from hl_lab.adroit.spin import (
    SPIN_PROTOCOL,
    SpinTrace,
    held_at_end,
    pen_reset_cases,
    replay_actions,
    reset_pen,
    rotations,
)
from hl_lab.adroit.validate import require_commissioning, write_report

STATE = mujoco.mjtState.mjSTATE_FULLPHYSICS
CONTACT_SLOTS = 8
TRACK_HORIZON = 12
TRACK_EXECUTE = 4
RECOVERY_HORIZON = 30
RECOVERY_EXECUTE = 12
RESET_COHORTS = {
    "development": (40091, 9601),
    "holdout": (120711, 9701),
    "library": (282633, 11001),
    "confirmation": (743013, 11201),
}


def load_actions(path):
    actions = np.load(path, allow_pickle=False)
    if (
        actions.ndim != 2
        or actions.shape[1] != 24
        or len(actions) < RECOVERY_HORIZON
        or not np.isfinite(actions).all()
        or np.abs(actions).max() > 1
    ):
        raise ValueError("Expected a bounded sequence of 24 native Pen commands")
    return actions


def contact_model(task):
    spec = mujoco.MjSpec.from_file(task.fullpath)
    # found and force fields, reduced by maximum force, with a visible overflow count.
    for name, body, kind in (
        ("forecast_pen", "", mujoco.mjtObj.mjOBJ_UNKNOWN),
        ("forecast_hand", "palm", mujoco.mjtObj.mjOBJ_XBODY),
    ):
        spec.add_sensor(
            name=name,
            type=mujoco.mjtSensor.mjSENS_CONTACT,
            objtype=mujoco.mjtObj.mjOBJ_GEOM,
            objname="pen",
            reftype=kind,
            refname=body,
            intprm=[3, 2, CONTACT_SLOTS],
        )
    shadow = spec.compile()
    # The Gym wrapper sets these gains after the XML model is compiled.
    shadow.actuator_gainprm[:] = task.model.actuator_gainprm
    shadow.actuator_biasprm[:] = task.model.actuator_biasprm
    return shadow


class Forecast:
    """Native integration on a copy with readout-only contact sensors."""

    def __init__(self, task, threads):
        self.task = task
        self.model = contact_model(task)
        self.geometry = PenKinematics(task.model)
        self.pool = Rollout(nthread=threads)
        self.workers = [mujoco.MjData(self.model) for _ in range(threads)]
        self.initial = np.empty(mujoco.mj_stateSize(task.model, STATE))
        self.addresses = [
            int(self.model.sensor(name).adr[0])
            for name in ("forecast_pen", "forecast_hand")
        ]

    def reset(self):
        self.model.body_quat[:] = self.task.model.body_quat

    def integrate(self, actions):
        task = self.task
        commands = np.repeat(
            task.act_mean + actions * task.act_rng, task.frame_skip, axis=1
        )
        mujoco.mj_getState(task.model, task.data, self.initial, STATE)
        states, sensors = self.pool.rollout(
            self.model,
            self.workers,
            self.initial,
            commands,
            initial_warmstart=task.data.qacc_warmstart,
        )
        contacts = []
        overflow = np.zeros(states.shape[:2], dtype=bool)
        for address in self.addresses:
            rows = sensors[..., address : address + CONTACT_SLOTS * 4].reshape(
                *states.shape[:2], CONTACT_SLOTS, 4
            )
            contacts.append(
                np.count_nonzero(
                    rows[..., 1] >= SPIN_PROTOCOL["minimum_normal_force_n"], axis=2
                )
            )
            overflow |= rows[..., 0, 0] > CONTACT_SLOTS
        all_contacts, hand = contacts
        return states, hand != 0, all_contacts > hand, overflow

    def predict(self, actions, initial_gap):
        states, hand, other, overflow = self.integrate(actions)
        task = self.task
        q = states[:, task.frame_skip - 1 :: task.frame_skip, 1 : 1 + self.model.nq]
        before = np.broadcast_to(task.data.qpos, (len(actions), 1, self.model.nq))
        axis, centre, palm = self.geometry.evaluate(np.concatenate((before, q), axis=1))
        phase = np.unwrap(np.arctan2(axis[..., 0], axis[..., 2]), axis=1)
        radius = np.linalg.norm(centre - palm, axis=2)
        projection = np.linalg.norm(axis[..., [0, 2]], axis=2)
        steps = np.arange(hand.shape[1])
        support_index = np.maximum.accumulate(
            np.where(hand, steps, -initial_gap - 1), axis=1
        )
        dt = self.model.opt.timestep
        gap = (steps - support_index).max(axis=1) * dt
        valid = (
            np.isfinite(q).all(axis=(1, 2))
            & np.isclose(states[:, -1, 0] - self.initial[0], actions.shape[1] * task.dt)
            & ~overflow.any(axis=1)
        )
        feasible = (
            valid
            & ~other.any(axis=1)
            & (gap <= SPIN_PROTOCOL["maximum_no_hand_contact_s"] + 1e-10)
            & (radius.max(axis=1) <= SPIN_PROTOCOL["retention_radius_m"])
            & (projection.min(axis=1) >= SPIN_PROTOCOL["minimum_plane_projection"])
        )
        contact_cost = (
            110 * np.maximum(0, gap - 0.05)
            + 0.55 * (1 - hand.mean(axis=1))
            + 2.5 * other.any(axis=1)
        )
        limits_cost = (
            65 * np.maximum(0, radius - 0.08).max(axis=1)
            + 80 * np.maximum(0, 0.215 - centre[..., 2]).max(axis=1)
            + 7 * np.maximum(0, 0.62 - projection).max(axis=1)
        )
        return {
            "valid": valid,
            "feasible": feasible,
            "contact_cost": contact_cost,
            "limits_cost": limits_cost,
            "centre": centre,
            "phase": phase,
            "radius": radius,
        }


class Phase:
    """Causal clockwise angle and time since solved contact."""

    def __init__(self, dt):
        self.gap = 0
        self.peak = 0.0
        self.dt = dt
        self.angle = None
        self.relative = 0.0
        self.upper = 0.0
        self.progress = 0.0

    def observe(self, sample):
        contact = bool(sample["hand_contact_digits"])
        self.gap = 0 if contact else self.gap + 1
        x, _, z = sample["pen_axis_in_palm"]
        angle = np.arctan2(x, z)
        if (
            sample["other_contact"]
            or sample["palm_distance_m"] > SPIN_PROTOCOL["retention_radius_m"]
            or np.hypot(x, z) < SPIN_PROTOCOL["minimum_plane_projection"]
            or self.gap * self.dt > SPIN_PROTOCOL["maximum_no_hand_contact_s"] + 1e-10
        ):
            self.angle = None
            self.progress = 0.0
            return
        if self.angle is not None:
            change = (angle - self.angle + np.pi) % (2 * np.pi) - np.pi
            if abs(change) > np.pi / 2:
                self.angle = None
                self.progress = 0.0
                return
            self.relative += change
            self.upper = max(self.upper, self.relative)
            self.progress = (self.upper - self.relative) / (2 * np.pi)
            self.peak = max(self.peak, self.progress)
            self.angle = angle
        elif contact:
            self.angle = angle
            self.relative = self.upper = 0.0


def motion_windows(actions, horizon, stride):
    offsets = np.minimum(
        np.arange(0, len(actions), stride)[:, None] + np.arange(horizon),
        len(actions) - 1,
    )
    return actions[offsets]


class Recovery:
    """Keep reference tracking until a retained turn approaches a contact gap or stalls."""

    def __init__(
        self, task, actions, reference, extra, threads, population, catch_tick
    ):
        self.task = task
        self.forecast = Forecast(task, threads)
        self.tracking = TrackingSearch(task, reference, TRACK_HORIZON, 38, threads)
        self.actions = actions
        self.reference = reference
        self.population = population
        self.axes, self.centres, _ = self.forecast.geometry.evaluate(reference)
        self.clip_ids = np.arange(0, catch_tick, 3)
        self.clips = motion_windows(actions[:catch_tick], RECOVERY_HORIZON, 3)
        self.catch_clips = motion_windows(actions[catch_tick:], RECOVERY_HORIZON, 5)
        self.extra = (
            np.concatenate([motion_windows(a, RECOVERY_HORIZON, 6) for a in extra])
            if extra
            else self.clips
        )
        self.knot_ticks = np.array([0, 9, 19, RECOVERY_HORIZON - 1])
        self.blend = np.column_stack(
            [
                np.interp(np.arange(RECOVERY_HORIZON), self.knot_ticks, basis)
                for basis in np.eye(len(self.knot_ticks))
            ]
        )

    def close(self):
        self.forecast.pool.close()
        self.tracking.pool.close()

    def nearest_clips(self):
        q = self.task.data.qpos
        axis, centre, _ = self.forecast.geometry.evaluate(q)
        indices = self.clip_ids
        distance = np.linalg.norm((self.centres[indices] - centre) / 0.025, axis=1)
        distance += np.linalg.norm((self.axes[indices] - axis) / 0.55, axis=1)
        distance += np.sqrt(
            np.mean(
                ((self.reference[indices, :24] - q[:24]) / self.task.act_rng) ** 2,
                axis=1,
            )
        )
        return self.clips[np.argsort(distance)[:12]]

    def optimize(self, previous, phase, rng, mode):
        task = self.task
        command = np.clip((task.data.ctrl - task.act_mean) / task.act_rng, -1, 1)
        hold = np.broadcast_to(command, (RECOVERY_HORIZON, task.model.nu))
        selected = hold if previous is None else previous
        centre = hold[self.knot_ticks].copy()
        width = np.full_like(centre, 0.50)
        if mode == "turn":
            library = np.concatenate(
                (
                    self.nearest_clips(),
                    self.extra[rng.choice(len(self.extra), min(len(self.extra), 54))],
                )
            )
        else:
            library = self.catch_clips
        for iteration in range(3):
            knots = centre + width * rng.standard_normal(
                (self.population, len(self.knot_ticks), task.model.nu)
            )
            proposals = [selected[None], hold[None], np.clip(self.blend @ knots, -1, 1)]
            if iteration == 0:
                proposals.append(library)
            actions = np.concatenate(proposals)
            p = self.forecast.predict(actions, phase.gap)
            angle = p["phase"]
            cost = 14 * p["radius"][:, -1]
            if mode == "turn":
                cost += 2.5 * (angle[:, -1] - angle[:, 0])
            else:
                speed = np.linalg.norm(np.diff(p["centre"], axis=1), axis=2)
                spin = np.abs(np.diff(angle, axis=1))
                cost += 2.5 * speed[:, -8:].mean(axis=1) / task.dt
                cost += 0.09 * spin[:, -8:].mean(axis=1) / task.dt
            cost += p["contact_cost"] + p["limits_cost"] + 4 * ~p["feasible"]
            cost[~p["valid"]] = np.inf
            good = np.flatnonzero(np.isfinite(cost))
            if not len(good):
                break
            elite = actions[good[np.argsort(cost[good])[:10]]]
            selected = elite[0]
            samples = elite[:, self.knot_ticks]
            centre = samples.mean(axis=0)
            width = np.maximum(0.09, 0.86 * samples.std(axis=0))
        return selected

    def run(self, env, seed, shift, mode_switch, horizon_ticks):
        reset_pen(env, seed, shift)
        self.forecast.reset()
        task, actions = self.task, self.actions
        recorder = SpinTrace(task)
        phase = Phase(task.model.opt.timestep)
        rng = np.random.default_rng(seed)
        mode = "track"
        tick = 0
        events = []
        history = []
        delays = {"track": [], "turn": [], "catch": []}
        executed = []
        track_previous = actions[:TRACK_HORIZON]
        recovery_previous = None
        known_reference = np.array_equal(task.data.qpos, self.reference[0])
        while tick < horizon_ticks:
            before = time.perf_counter_ns()
            if mode == "track":
                indices = np.minimum(tick + np.arange(TRACK_HORIZON), len(actions) - 1)
                nominal = actions[indices]
                plan = (
                    nominal
                    if known_reference
                    else self.tracking.choose(nominal, track_previous, tick, rng)
                )
                step = TRACK_EXECUTE
                track_previous = np.concatenate((plan[step:], nominal[-step:]))
                if (
                    mode_switch
                    and not known_reference
                    and tick >= 104
                    and phase.peak >= 0.93
                ):
                    safe = self.forecast.predict(plan[None], phase.gap)["feasible"][0]
                    plateau = (
                        len(history) >= 4
                        and phase.progress - history[-4] < 0.025
                        and phase.progress >= 0.93
                    )
                    if not safe or plateau:
                        mode = "turn"
                        events.append(
                            {
                                "tick": tick,
                                "mode": mode,
                                "reason": "contact_or_geometry"
                                if not safe
                                else "plateau",
                                "turns": phase.progress,
                            }
                        )
                history.append(phase.progress)
            if mode == "turn" and phase.peak >= SPIN_PROTOCOL["sustained_turns"]:
                mode = "catch"
                recovery_previous = None
                events.append({"tick": tick, "mode": mode, "turns": phase.progress})
            if mode != "track":
                plan = self.optimize(recovery_previous, phase, rng, mode)
                step = RECOVERY_EXECUTE
                recovery_previous = np.concatenate(
                    (plan[step:], np.repeat(plan[-1:], step, axis=0))
                )
            delay = (time.perf_counter_ns() - before) / 1e6
            delays[mode].append((delay, 1000 * step * task.dt))
            for action in plan[: min(step, horizon_ticks - tick)]:
                executed.append(action.copy())
                task.data.ctrl[:] = task.act_mean + task.act_rng * action
                for _ in range(task.frame_skip):
                    mujoco.mj_step(task.model, task.data)
                    recorder.observe()
                    phase.observe(recorder.samples[-1])
            tick += step
            known_reference = known_reference and np.array_equal(
                task.data.qpos, self.reference[min(tick, len(actions))]
            )
        dt = task.model.opt.timestep
        elapsed = np.asarray([row for stage in delays.values() for row in stage])
        return (
            {
                "seed": seed,
                "shift": shift.tolist(),
                "spin": rotations(recorder.samples, dt),
                "hold": held_at_end(recorder.samples, dt),
                "switches": events,
                "median_ms": float(np.median(elapsed[:, 0])),
                "p99_ms": float(np.percentile(elapsed[:, 0], 99)),
                "late_decisions": int(np.count_nonzero(elapsed[:, 0] > elapsed[:, 1])),
                "decisions": len(elapsed),
                "timing_by_mode": {
                    name: {
                        "decisions": len(stage),
                        "p99_ms": float(np.percentile([d for d, _ in stage], 99)),
                        "late": sum(d > interval for d, interval in stage),
                    }
                    for name, stage in delays.items()
                    if stage
                },
                "warnings": int(task.data.warning.number.sum()),
            },
            np.asarray(executed),
            recorder.samples,
        )


def audit_forecast(env, forecast, actions, cases):
    steps = mismatches = largest = 0
    phase_error = 0.0
    exact = True
    task = env.unwrapped
    dt = task.model.opt.timestep
    for seed, shift in cases:
        reset_pen(env, seed, shift)
        forecast.reset()
        states, hand, other, overflow = forecast.integrate(actions[None])
        q = []

        def record(data, recorded=q):
            recorded.append(np.r_[data.qpos, data.qvel])

        native, trace = replay_actions(env, actions, record)
        wanted = np.array(
            [(bool(row["hand_contact_digits"]), row["other_contact"]) for row in trace]
        )
        got = np.column_stack((hand[0], other[0]))
        steps += len(trace)
        mismatches += np.count_nonzero(np.any(wanted != got, axis=1) | overflow[0])
        exact &= np.array_equal(q, states[0, :, 1 : 1 + task.model.nq + task.model.nv])
        phase = Phase(dt)
        for sample in trace:
            phase.observe(sample)
        if native["signed_turns"] < 0:
            phase_error = max(phase_error, abs(phase.peak + native["signed_turns"]))
        largest = max(largest, len(trace))
    if mismatches or not exact or phase_error > 1e-10:
        raise RuntimeError(
            "The forecast or causal phase readout disagrees with native integration"
        )
    return {
        "cases": len(cases),
        "physics_steps": steps,
        "max_steps_per_case": largest,
        "exact_positions_and_velocities": bool(exact),
        "contact_mismatches": int(mismatches),
        "phase_error_turns": phase_error,
        "contact_slots": CONTACT_SLOTS,
    }


def reset_cases(cohort, count, offset=0):
    if cohort == "matched":
        cases = pen_reset_cases(offset + count)
        return [cases[0], *cases[1 + offset :]]
    random_seed, start = RESET_COHORTS[cohort]
    rng = np.random.default_rng(random_seed)
    bound = np.array([0.001, 0.001, np.deg2rad(1)])
    shifts = rng.uniform(-bound, bound, (offset + count, 3))[offset:]
    return [
        (8921, np.zeros(3)),
        *[(start + offset + i, r) for i, r in enumerate(shifts)],
    ]


def run(args):
    require_commissioning(args.audit)
    actions = load_actions(args.actions)
    if not 0 < args.catch_tick < len(actions):
        raise ValueError("The reference catch must begin inside the command sequence")
    extra = [load_actions(path) for path in args.library]
    cases = reset_cases(args.cohort, args.trials, args.offset)
    result = {
        "motion_sha256": file_sha256(args.actions),
        "cohort": args.cohort,
        "library_sha256": {str(p): file_sha256(p) for p in args.library},
        "controller": (
            "fixed"
            if args.fixed_only
            else "tracking"
            if args.track_only
            else "recovery"
        ),
        "population": args.population,
        "command_ticks": len(actions),
        "track_execute_ticks": TRACK_EXECUTE,
        "recovery_execute_ticks": RECOVERY_EXECUTE,
        "track_horizon_ticks": TRACK_HORIZON,
        "recovery_horizon_ticks": RECOVERY_HORIZON,
        "results": [],
    }
    args.output.mkdir(parents=True, exist_ok=False)
    motion_dir = args.output / "motions"
    if args.store_motions:
        motion_dir.mkdir()
    with make("pen") as env:
        reference = reference_states(env, actions)
        search = Recovery(
            env.unwrapped,
            actions,
            reference,
            extra,
            args.threads,
            args.population,
            args.catch_tick,
        )
        try:
            result["forecast_audit"] = audit_forecast(
                env, search.forecast, actions, cases
            )
            print(result["forecast_audit"], flush=True)
            if not args.audit_only:
                best = -np.inf
                for seed, shift in cases:
                    if args.fixed_only:
                        reset_pen(env, seed, shift)
                        spin, trace = replay_actions(env, actions)
                        commands = actions
                        report = {
                            "seed": seed,
                            "shift": shift.tolist(),
                            "spin": spin,
                            "hold": held_at_end(
                                trace, env.unwrapped.model.opt.timestep
                            ),
                            "switches": [],
                            "warnings": int(env.unwrapped.data.warning.number.sum()),
                        }
                    else:
                        report, commands, trace = search.run(
                            env, seed, shift, not args.track_only, len(actions)
                        )
                    if args.store_motions:
                        saved = motion_dir / f"{seed}.npy"
                        np.save(saved, commands)
                        report["motion_sha256"] = file_sha256(saved)
                    result["results"].append(report)
                    if seed != 8921:
                        merit = (
                            abs(report["spin"]["signed_turns"])
                            + 4 * report["hold"]["held"]
                        )
                        if merit > best:
                            best = merit
                            result["saved_case"] = seed
                            np.save(args.output / "actions.npy", commands)
                            write_report(
                                args.output / "trace.json",
                                {"trial": report, "samples": trace},
                            )
                    print(
                        f"seed={seed} turns={report['spin']['signed_turns']:.3f} "
                        f"held={report['hold']['held']} "
                        f"switches={report['switches']}",
                        flush=True,
                    )
                    write_report(args.output / "report.json", result)
        finally:
            search.close()
    write_report(args.output / "report.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--library", type=Path, nargs="*", default=[])
    parser.add_argument(
        "--audit", type=Path, default=Path("runs/adroit/commissioning/report.json")
    )
    parser.add_argument(
        "--cohort", choices=("matched", *RESET_COHORTS), default="matched"
    )
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--store-motions", action="store_true")
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--population", type=int, default=144)
    parser.add_argument("--catch-tick", type=int, default=242)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--track-only", action="store_true")
    mode.add_argument("--fixed-only", action="store_true")
    mode.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    if args.trials < 1 or args.population < 8 or args.threads < 1 or args.offset < 0:
        parser.error(
            "Choose positive trial and thread counts, at least eight candidates, and a nonnegative offset"
        )
    run(args)


if __name__ == "__main__":
    main()
