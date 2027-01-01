"""Command-line entry points for experiments, the dashboard, and the RC bench."""

import argparse
import json
import sys
from contextlib import contextmanager
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from .adroit import cli as adroit_cli
from .agent import evaluate, load_release, write_request
from .bench import BENCH_CASES, BenchError, run_bench
from .bench_study import calibrate
from .bench_study import report as bench_report
from .dashboard import serve
from .experiment import simulate
from .mac_device import MacThermalDevice
from .memory import Archive
from .physics import cli as physics_cli
from .plant import SCENARIOS
from .recorded_tanks import download, evaluate_recordings
from .shared_supply import SUPPLY_MODES, run_network
from .study import (
    TEST_MODES,
    TEST_SEEDS,
    TRAIN_SEEDS,
    boundary,
    compare,
    release_latency,
    save_study,
    scale,
    train,
)
from .thermal import CASES as THERMAL_CASES
from .thermal import MODES as THERMAL_MODES
from .thermal import ThermalArchive, calibrate_thermal, thermal_report, thermal_trial
from .zema import download_zema, run_zema


def _inputs(parser: argparse.ArgumentParser, *, release: bool = True) -> None:
    parser.add_argument("--archive", type=Path, help="frozen training archive")
    if release:
        parser.add_argument("--release", type=Path, help="approved agent portfolio receipt")


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="hl", description="Deterministic adaptive control experiments")
    commands = root.add_subparsers(dest="command", required=True)
    commands.add_parser("scenarios", help="show experiment splits and interventions")
    physics = commands.add_parser("physics", help="run contact-rich MuJoCo experiments")
    physics_cli.register(physics)
    adroit = commands.add_parser("adroit", help="commission and inspect the full ADROIT hand")
    adroit_cli.register(adroit)

    training = commands.add_parser("train", help="collect and compact labelled calibration experience")
    training.add_argument("--seeds", nargs="+", type=int, default=list(TRAIN_SEEDS))
    training.add_argument("--output", type=Path, default=Path("runs/experience.json"))

    run = commands.add_parser("run", help="run one simulated physical experiment")
    run.add_argument("scenario", choices=SCENARIOS)
    run.add_argument("--mode", choices=TEST_MODES, default="composed")
    run.add_argument("--seed", type=int, default=1001)
    run.add_argument("--trace", type=Path)
    run.add_argument(
        "--pace", type=int, choices=(0, 1, 2, 4), default=0, help="0 runs without wall-clock pacing"
    )
    run.add_argument(
        "--activation-lag",
        type=float,
        default=0.0,
        help="simulated seconds before an eligible release is available",
    )
    _inputs(run)

    benchmark = commands.add_parser("benchmark", help="evaluate controllers on paired seeds")
    benchmark.add_argument(
        "--scenarios",
        nargs="+",
        choices=SCENARIOS,
        default=[s.name for s in SCENARIOS.values() if s.split == "test"],
    )
    benchmark.add_argument("--modes", nargs="+", choices=TEST_MODES, default=list(TEST_MODES))
    benchmark.add_argument("--seeds", nargs="+", type=int, default=list(TEST_SEEDS))
    benchmark.add_argument("--output", type=Path, default=Path("runs/benchmark"))
    _inputs(benchmark)

    scaling = commands.add_parser("scale", help="measure latency versus number of coupled channels")
    scaling.add_argument("--channels", nargs="+", type=int, default=[1, 4, 16, 64, 256])
    scaling.add_argument("--seed", type=int, default=4001)
    scaling.add_argument("--output", type=Path, default=Path("runs/scale"))
    _inputs(scaling, release=False)

    sensitivity = commands.add_parser("boundary", help="sweep physical coupling strength")
    sensitivity.add_argument("--seeds", nargs="+", type=int, default=list(range(2001, 2011)))
    sensitivity.add_argument("--output", type=Path, default=Path("runs/boundary"))
    _inputs(sensitivity, release=False)

    delay = commands.add_parser("release-latency", help="sweep controller availability after diagnosis")
    delay.add_argument("--seeds", nargs="+", type=int, default=list(range(3001, 3011)))
    delay.add_argument("--output", type=Path, default=Path("runs/release-latency"))
    _inputs(delay, release=False)

    supply = commands.add_parser(
        "shared-supply", help="test heterogeneous modules on a common actuator budget"
    )
    supply.add_argument("--modes", nargs="+", choices=SUPPLY_MODES, default=["composed"])
    supply.add_argument("--seeds", nargs="+", type=int, default=[5001])
    supply.add_argument("--pace", type=int, choices=(0, 1, 2, 4), default=0)
    supply.add_argument("--trace", type=Path)
    supply.add_argument("--output", type=Path, default=Path("runs/shared-supply.json"))
    _inputs(supply, release=False)

    dashboard = commands.add_parser("serve", help="watch simulation or bench telemetry in the browser")
    dashboard.add_argument("--port", type=int, default=8765)
    dashboard.add_argument("--trace", type=Path, help="read-only view of a growing or completed trace")
    dashboard.add_argument("--demo", action="store_true", help="start a paced scenario when the server opens")
    _inputs(dashboard)

    request = commands.add_parser("agent-request", help="export an observation-only development task")
    request.add_argument("--output", type=Path, default=Path("runs/agent/request"))
    _inputs(request, release=False)

    judge = commands.add_parser("agent-evaluate", help="regression-test a proposed portfolio extension")
    judge.add_argument("proposal", type=Path)
    judge.add_argument("--request", type=Path, help="record wall time from a matching development request")
    judge.add_argument("--output", type=Path, default=Path("runs/agent/release.json"))
    _inputs(judge, release=False)

    bench = commands.add_parser("bench", help="operate the two-node USB RC bench")
    bench.add_argument("--port", required=True)
    bench.add_argument("--trace", type=Path, required=True)
    bench.add_argument("--scenario", choices=BENCH_CASES, default="nominal")
    bench.add_argument(
        "--mode", choices=tuple(mode for mode in TEST_MODES if mode != "oracle"), default="composed"
    )
    bench.add_argument("--seconds", type=float, default=16.0)
    bench.add_argument("--seed", type=int, default=1001)
    bench.add_argument("--rig-id", default="uno-rc")
    _inputs(bench)

    calibration = commands.add_parser("bench-calibrate", help="fit a physical archive from labelled traces")
    calibration.add_argument("traces", nargs="+", type=Path)
    calibration.add_argument("--output", type=Path, default=Path("runs/bench/experience.json"))

    physical_report = commands.add_parser("bench-report", help="score and pair recorded physical trials")
    physical_report.add_argument("traces", nargs="+", type=Path)
    physical_report.add_argument("--output", type=Path, default=Path("runs/bench/report.json"))

    recordings = commands.add_parser(
        "recorded-tanks", help="evaluate phase detection on published laboratory recordings"
    )
    recordings.add_argument("--data", type=Path, default=Path("runs/physical-data/liquid-level/DataSet1"))
    recordings.add_argument(
        "--download", action="store_true", help="fetch only the original numeric recording files"
    )
    recordings.add_argument("--output", type=Path, default=Path("runs/physical-data/study"))

    thermal = commands.add_parser("thermal", help="run a live CPU temperature experiment on Apple Silicon")
    thermal.add_argument("--case", choices=THERMAL_CASES, default="compound")
    thermal.add_argument("--mode", choices=THERMAL_MODES, default="composed")
    thermal.add_argument("--seed", type=int, default=71)
    thermal.add_argument("--seconds", type=float, default=76)
    thermal.add_argument("--probe-ticks", type=int, choices=(1, 4), default=4)
    thermal.add_argument("--inference", action="store_true", help="hide test labels from the live view")
    thermal.add_argument("--monitor", type=Path, default=Path("macmon"))
    thermal.add_argument("--worker", type=Path, default=Path("runs/thermal/bin/workload"))
    thermal.add_argument("--thermal-archive", type=Path, default=Path("runs/thermal/archive.json"))
    thermal.add_argument("--trace", type=Path, required=True)

    thermal_calibration = commands.add_parser(
        "thermal-calibrate", help="fit rates from a live thermal calibration"
    )
    thermal_calibration.add_argument("trace", type=Path)
    thermal_calibration.add_argument("--output", type=Path, default=Path("runs/thermal/archive.json"))

    thermal_summary = commands.add_parser("thermal-report", help="summarize paired real thermal trials")
    thermal_summary.add_argument("traces", type=Path, nargs="+")
    thermal_summary.add_argument("--output", type=Path, default=Path("runs/thermal/study"))

    zema = commands.add_parser(
        "zema", help="test structure composition on the physical hydraulic rig records"
    )
    zema.add_argument("--data", type=Path, default=Path("runs/physical-data/zema/uci.zip"))
    zema.add_argument("--download", action="store_true", help="fetch the public UCI recording archive")
    zema.add_argument("--output", type=Path, default=Path("runs/physical-data/zema/study"))
    return root


@contextmanager
def _trace(path: Path | None, metadata: dict | None):
    if path is None:
        yield None
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as output:

        def send(packet: dict) -> None:
            output.write(json.dumps(packet, allow_nan=False) + "\n")
            output.flush()

        if metadata is not None:
            send(
                {
                    "type": "run",
                    "source": "simulation",
                    "status": "running",
                    "phase": "testing",
                    "created": datetime.now(UTC).isoformat(),
                    **metadata,
                }
            )
        try:
            yield send
        except KeyboardInterrupt:
            send({"type": "summary", "status": "stopped"})
            raise
        except Exception as exc:
            send({"type": "summary", "status": "failed", "error": str(exc)})
            raise


def _simulate(args: argparse.Namespace, archive: Archive, release) -> None:
    if not 0.0 <= args.activation_lag <= 120.0:
        raise ValueError("activation lag must be between 0 and 120 seconds")
    scenario = SCENARIOS[args.scenario]
    metadata = {
        "scenario": scenario.name,
        "law": scenario.law,
        "mode": args.mode,
        "seed": args.seed,
        "channels": scenario.channels,
    }
    with _trace(args.trace, metadata) as send:
        trial = simulate(
            scenario,
            args.mode,
            args.seed,
            archive,
            extra=release,
            pace=args.pace,
            sink=send,
            record_every=1,
            activation_lag=args.activation_lag,
        )
        if send:
            send({"type": "summary", "status": "finished", **trial.metrics})
    print(json.dumps(trial.metrics, indent=2, allow_nan=False))


def _shared_supply(args: argparse.Namespace, archive: Archive) -> None:
    if args.trace and len(args.modes) * len(args.seeds) != 1:
        raise ValueError("one controller and seed are required for a live trace")
    rows = []
    for mode in args.modes:
        for seed in args.seeds:
            metadata = {"scenario": "shared supply", "law": "mixed", "mode": mode, "seed": seed}
            with _trace(args.trace, metadata) as send:
                row = run_network(mode, seed, archive, send, args.pace)
                rows.append(row)
                if send:
                    send({"type": "summary", "status": "finished", **row})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    print(args.output)


def _load_archive(args: argparse.Namespace) -> Archive:
    if getattr(args, "archive", None):
        if args.command == "serve" and not args.archive.exists():
            return Archive()
        return Archive.read(args.archive)
    return Archive()


def main() -> int:
    root = parser()
    args = root.parse_args()
    try:
        if args.command == "physics":
            physics_cli.execute(args)
            return 0
        if args.command == "adroit":
            adroit_cli.execute(args)
            return 0
        archive = _load_archive(args)
        release = load_release(getattr(args, "release", None))
        seeds = getattr(args, "seeds", [getattr(args, "seed", 0)])
        if len(set(seeds)) != len(seeds) or any(not 0 <= seed < 2**32 for seed in seeds):
            raise ValueError("seeds must be distinct unsigned 32-bit integers")
        match args.command:
            case "scenarios":
                print(json.dumps([asdict(value) for value in SCENARIOS.values()], indent=2))
            case "train":
                archive = train(args.seeds)
                archive.write(args.output)
                print(f"Stored {len(archive.records)} calibration records in {args.output}")
            case "run":
                _simulate(args, archive, release)
            case "benchmark":
                if len(set(args.scenarios)) != len(args.scenarios) or len(set(args.modes)) != len(args.modes):
                    raise ValueError("comparison scenarios and modes must be distinct")
                scenarios = [SCENARIOS[name] for name in args.scenarios]
                archive_seeds = {int(item.trial.split("/")[-1]) for item in archive.records}
                if any(
                    scenario.split.endswith("test") for scenario in scenarios
                ) and archive_seeds.intersection(seeds):
                    raise ValueError("use held-out seeds for test comparisons")
                rows = compare(scenarios, args.modes, args.seeds, archive, release)
                save_study(
                    args.output,
                    rows,
                    archive,
                    kind="comparison",
                    release=[structure.name for structure in release],
                )
                print(args.output / "report.md")
            case "scale":
                if any(not 1 <= count <= 1024 for count in args.channels) or len(set(args.channels)) != len(
                    args.channels
                ):
                    raise ValueError("channel counts must be distinct integers between 1 and 1024")
                save_study(args.output, scale(args.channels, args.seed, archive), archive, kind="scale")
                print(args.output / "report.md")
            case "boundary":
                save_study(args.output, boundary(args.seeds, archive), archive, kind="boundary")
                print(args.output / "report.md")
            case "release-latency":
                save_study(args.output, release_latency(args.seeds, archive), archive, kind="release latency")
                print(args.output / "report.md")
            case "shared-supply":
                _shared_supply(args, archive)
            case "serve":
                serve(args.port, archive, release, args.archive, args.trace, args.demo)
            case "agent-request":
                write_request(args.output, archive)
                print(args.output / "request.md")
            case "agent-evaluate":
                result = evaluate(args.proposal, args.output, archive, args.request)
                print(json.dumps(result, indent=2, allow_nan=False))
                return int(not result["accepted"])
            case "bench":
                if not 2 <= args.seconds <= 120:
                    raise ValueError("bench duration must be between 2 and 120 seconds")
                summary = run_bench(
                    args.port,
                    args.trace,
                    args.seconds,
                    args.seed,
                    args.scenario,
                    args.mode,
                    archive,
                    release,
                    args.rig_id,
                )
                print(json.dumps(summary, indent=2, allow_nan=False))
                return int(summary["status"] != "finished")
            case "bench-calibrate":
                physical = calibrate(args.traces)
                physical.write(args.output)
                print(f"Stored {len(physical.records)} physical calibration records in {args.output}")
            case "bench-report":
                bench_report(args.traces, args.output)
                print(args.output)
            case "recorded-tanks":
                if args.download:
                    download(args.data)
                evaluate_recordings(args.data, args.output)
                print(args.output / "report.json")
            case "thermal":
                thermal_archive = (
                    None if args.case == "calibration" else ThermalArchive.read(args.thermal_archive)
                )
                with _trace(args.trace, None) as sink:
                    summary = thermal_trial(
                        MacThermalDevice(args.monitor, args.worker),
                        args.case,
                        args.mode,
                        args.seed,
                        args.seconds,
                        thermal_archive,
                        sink,
                        args.probe_ticks,
                        inference=args.inference,
                    )
                print(json.dumps(summary, indent=2, allow_nan=False))
            case "thermal-calibrate":
                print(json.dumps(calibrate_thermal(args.trace, args.output), indent=2, allow_nan=False))
            case "thermal-report":
                thermal_report(args.traces, args.output)
                print(args.output / "summary.md")
            case "zema":
                if args.download:
                    download_zema(args.data)
                run_zema(args.data, args.output)
                print(args.output / "summary.md")
    except KeyboardInterrupt:
        return 130
    except ModuleNotFoundError as exc:
        if exc.name == "serial":
            print("Install the bench extra to use the serial driver.", file=sys.stderr)
            return 2
        raise
    except (ValueError, OSError, BenchError) as exc:
        print(f"hl: {exc}", file=sys.stderr)
        return 2
    except RuntimeError as exc:
        if args.command != "thermal":
            raise
        print(f"hl: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
