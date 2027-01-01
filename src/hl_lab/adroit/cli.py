"""ADROIT entry points with optional simulation dependencies."""

import argparse
from pathlib import Path

TASK_NAMES = ("pen", "door", "hammer", "relocate")
DEFAULT_REPORT = Path("runs/adroit/commissioning/report.json")
DEFAULT_DATA = Path("runs/adroit/data")
DEFAULT_POLICY = Path("runs/adroit/control/recipes.json")
DEFAULT_HAMMER = Path("runs/adroit/control/hammer-release.json")


def _data_flags(command: argparse.ArgumentParser) -> None:
    command.add_argument(
        "--tasks", nargs="+", choices=TASK_NAMES, default=list(TASK_NAMES)
    )
    command.add_argument("--data", type=Path, default=DEFAULT_DATA)
    command.add_argument("--audit", type=Path, default=DEFAULT_REPORT)


def _seed_flags(command: argparse.ArgumentParser) -> None:
    command.add_argument(
        "--seeds", type=int, nargs="+", default=list(range(6101, 6121))
    )


def _validated_seeds(values: list[int]) -> tuple[int, ...]:
    seeds = tuple(values)
    if len(set(seeds)) != len(seeds) or not all(0 <= seed < 2**32 for seed in seeds):
        raise ValueError("Benchmark seeds must be distinct unsigned 32-bit integers")
    return seeds


def _live_flags(command: argparse.ArgumentParser) -> None:
    command.add_argument("--task", choices=("pen", "hammer"), default="pen")
    command.add_argument(
        "--stage", choices=("calibration", "inference", "test"), default="test"
    )
    command.add_argument("--seed", type=int)
    command.add_argument(
        "--condition",
        choices=(
            "nominal",
            "gradual-load",
            "lateral-pulse",
            "moderate-lift",
            "strong-lift",
        ),
        default="strong-lift",
    )
    command.add_argument("--data", type=Path, default=DEFAULT_DATA)
    command.add_argument("--audit", type=Path, default=DEFAULT_REPORT)
    command.add_argument(
        "--catalog", type=Path, default=Path("runs/adroit/control/catalog-compact.json")
    )
    command.add_argument("--hammer-release", type=Path, default=DEFAULT_HAMMER)


def register(parser: argparse.ArgumentParser) -> None:
    commands = parser.add_subparsers(dest="adroit_command", required=True)
    verify = commands.add_parser(
        "validate", help="audit the complete canonical models and physics"
    )
    verify.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    render = commands.add_parser(
        "render", help="show the stock hand and single-digit commissioning"
    )
    render.add_argument("task", choices=TASK_NAMES, default="pen", nargs="?")
    render.add_argument("--seed", type=int, default=4100)
    render.add_argument("--output", type=Path, default=Path("runs/adroit/hand"))
    render.add_argument("--still", action="store_true")
    render.add_argument(
        "--collisions",
        action="store_true",
        help="show physical contact and touch geoms",
    )
    data = commands.add_parser(
        "data", help="download and authenticate the original Minari demonstrations"
    )
    data.add_argument(
        "--tasks", nargs="+", choices=TASK_NAMES, default=list(TASK_NAMES)
    )
    data.add_argument("--data", type=Path, default=DEFAULT_DATA)
    replay = commands.add_parser(
        "replay", help="audit released v1 Human demonstrations on the v2 stack"
    )
    _data_flags(replay)
    replay.add_argument(
        "--output",
        type=Path,
        default=Path("runs/adroit/commissioning/demonstrations.json"),
    )
    spin = commands.add_parser(
        "spin-audit", help="measure contact-retained turns in native Pen demonstrations"
    )
    spin.add_argument("--data", type=Path, default=DEFAULT_DATA)
    spin.add_argument("--audit", type=Path, default=DEFAULT_REPORT)
    spin.add_argument(
        "--output",
        type=Path,
        default=Path("runs/adroit/control/pen-spin-demo-audit.json"),
    )
    spin_test = commands.add_parser(
        "spin-test",
        help="test a frozen Pen rotation and catch across reset perturbations",
    )
    spin_test.add_argument("actions", type=Path)
    spin_test.add_argument("--audit", type=Path, default=DEFAULT_REPORT)
    spin_test.add_argument("--trials", type=int, default=20)
    spin_test.add_argument(
        "--output",
        type=Path,
        default=Path("runs/adroit/control/pen-spin-fixed-plan.json"),
    )
    fit = commands.add_parser(
        "train", help="fit the bounded controller recipes on calibration seeds"
    )
    _data_flags(fit)
    fit.add_argument("--output", type=Path, default=DEFAULT_POLICY)
    bench = commands.add_parser(
        "benchmark", help="run closed-loop controls on untouched official v2 resets"
    )
    _data_flags(bench)
    bench.add_argument("--release", type=Path, default=DEFAULT_POLICY)
    _seed_flags(bench)
    bench.add_argument(
        "--output", type=Path, default=Path("runs/adroit/control/benchmark.json")
    )
    plan = commands.add_parser(
        "plan", help="search the motion catalog in an independent physics instance"
    )
    _data_flags(plan)
    _seed_flags(plan)
    plan.add_argument(
        "--budget", type=int, help="retain this many candidates using calibration seeds"
    )
    plan.add_argument(
        "--output", type=Path, default=Path("runs/adroit/control/catalog.json")
    )
    shift = commands.add_parser(
        "shifts", help="compare Pen recovery under paired load and contact disturbances"
    )
    shift.add_argument("--data", type=Path, default=DEFAULT_DATA)
    shift.add_argument("--audit", type=Path, default=DEFAULT_REPORT)
    shift.add_argument("--seeds", type=int, nargs="+", default=list(range(6401, 6421)))
    shift.add_argument(
        "--output", type=Path, default=Path("runs/adroit/control/shifts.json")
    )
    alignment = commands.add_parser(
        "relocate-align", help="test coordinate-aligned motions on new Relocate resets"
    )
    alignment.add_argument("--data", type=Path, default=DEFAULT_DATA)
    alignment.add_argument("--audit", type=Path, default=DEFAULT_REPORT)
    alignment.add_argument("--seeds", type=int, nargs="+")
    alignment.add_argument(
        "--single", action="store_true", help="freeze one calibration motion per method"
    )
    alignment.add_argument("--output", type=Path)
    hammer_fit = commands.add_parser(
        "hammer-fit", help="calibrate the Hammer reach and strike timing catalog"
    )
    hammer_test = commands.add_parser(
        "hammer-timing", help="score timed Hammer motions and audit tool contact"
    )
    for command in (hammer_fit, hammer_test):
        command.add_argument("--data", type=Path, default=DEFAULT_DATA)
        command.add_argument("--audit", type=Path, default=DEFAULT_REPORT)
        command.add_argument("--threads", type=int, default=6)
    hammer_fit.add_argument("--output", type=Path, default=DEFAULT_HAMMER)
    hammer_fit.add_argument("--budget", type=int, default=12)
    hammer_test.add_argument("--release", type=Path, default=DEFAULT_HAMMER)
    hammer_test.add_argument("--seeds", type=int, nargs="+")
    hammer_test.add_argument(
        "--output", type=Path, default=Path("runs/adroit/control/hammer-timing.json")
    )
    pomdar = commands.add_parser(
        "pomdar", help="commission the original PoMDAR ORCA fixture bundle"
    )
    pomdar.add_argument(
        "--root", type=Path, default=Path("runs/adroit/benchmarks/pomdar/upstream")
    )
    pomdar.add_argument(
        "--output",
        type=Path,
        default=Path("runs/adroit/benchmarks/pomdar/commissioning.json"),
    )
    grasp_fit = commands.add_parser(
        "pomdar-grasp-fit", help="calibrate ORCA wrist and finger grasp motions"
    )
    grasp_test = commands.add_parser(
        "pomdar-grasp", help="score PoMDAR G1–G6 on shifted fixture resets"
    )
    for command in (grasp_fit, grasp_test):
        command.add_argument(
            "--root", type=Path, default=Path("runs/adroit/benchmarks/pomdar/upstream")
        )
    grasp_release = Path("runs/adroit/benchmarks/pomdar/grasp-release.json")
    grasp_fit.add_argument("--output", type=Path, default=grasp_release)
    grasp_fit.add_argument("--candidates", type=int, default=600)
    grasp_fit.add_argument("--threads", type=int, default=5)
    grasp_fit.add_argument(
        "--robust", action="store_true", help="calibrate across five fixture positions"
    )
    grasp_test.add_argument("--release", type=Path, default=grasp_release)
    grasp_test.add_argument("--seeds", type=int, nargs="+")
    grasp_test.add_argument(
        "--output",
        type=Path,
        default=Path("runs/adroit/benchmarks/pomdar/grasping.json"),
    )
    live = commands.add_parser(
        "live", help="show the actual ADROIT scene and controller telemetry"
    )
    _live_flags(live)
    live.add_argument("--port", type=int, default=8791)
    live.add_argument("--demo", action="store_true")
    film = commands.add_parser(
        "rollout-video", help="record a native ADROIT trial with its telemetry"
    )
    _live_flags(film)
    film.add_argument(
        "--output", type=Path, default=Path("runs/adroit/control/rollout")
    )


def execute(args: argparse.Namespace) -> None:
    tasks = tuple(getattr(args, "tasks", ()))
    if len(set(tasks)) != len(tasks):
        raise ValueError("Tasks must be distinct")
    try:
        if args.adroit_command == "validate":
            from .validate import validate

            report = validate(args.output)
            print(args.output)
            if not report["passed"]:
                raise ValueError(
                    "The ADROIT commissioning report contains failed checks"
                )
        elif args.adroit_command == "render":
            from .visual import render

            render(
                args.task,
                args.output,
                args.seed,
                video=not args.still,
                collision=args.collisions,
            )
            print(args.output)
        elif args.adroit_command == "data":
            from .demos import fetch

            fetch(tasks, args.data)
            print(args.data)
        elif args.adroit_command == "replay":
            from .demos import replay

            replay(tasks, args.data, args.audit, args.output)
            print(args.output)
        elif args.adroit_command == "spin-audit":
            from .spin import audit_demonstrations

            report = audit_demonstrations(args.data, args.audit, args.output)
            print(
                f"{report['sustained']}/{report['episodes']} sustained-spin demonstrations"
            )
            print(args.output)
        elif args.adroit_command == "spin-test":
            from .spin import test_plan

            if args.trials < 1:
                raise ValueError(
                    "Spin test requires a positive number of perturbed trials"
                )
            report = test_plan(args.actions, args.audit, args.output, args.trials)
            nominal = report["nominal"]
            print(
                f"{nominal['spin']['signed_turns']:.3f} turns and final grasp={nominal['hold']['held']}"
            )
            print(
                f"{report['perturbed_spin_and_hold']}/{report['perturbed_trials']} perturbed spins with a final grasp"
            )
            print(args.output)
        elif args.adroit_command == "train":
            from .benchmark import fit

            fit(tasks, args.data, args.audit, args.output)
            print(args.output)
        elif args.adroit_command == "benchmark":
            from .benchmark import benchmark

            benchmark(
                tasks,
                args.data,
                args.audit,
                args.release,
                _validated_seeds(args.seeds),
                args.output,
            )
            print(args.output)
        elif args.adroit_command == "plan":
            from .planning import benchmark_catalog

            if args.budget is not None and args.budget < 1:
                raise ValueError("The catalog budget must be positive")
            benchmark_catalog(
                tasks,
                args.data,
                args.audit,
                _validated_seeds(args.seeds),
                args.output,
                args.budget,
            )
            print(args.output)
        elif args.adroit_command == "shifts":
            from .shifts import experiment

            experiment(args.data, args.audit, _validated_seeds(args.seeds), args.output)
            print(args.output)
        elif args.adroit_command == "relocate-align":
            from .relocate import experiment

            start = 6601 if args.single else 6501
            seeds = (
                args.seeds if args.seeds is not None else list(range(start, start + 20))
            )
            filename = "relocate-single.json" if args.single else "relocate-align.json"
            output = args.output or Path("runs/adroit/control") / filename
            experiment(
                args.data,
                args.audit,
                _validated_seeds(seeds),
                output,
                single=args.single,
            )
            print(output)
        elif args.adroit_command in ("hammer-fit", "hammer-timing"):
            from .hammer import HAMMER_SEEDS, experiment, fit

            if args.threads < 1:
                raise ValueError("Use at least one Hammer rollout thread")
            if args.adroit_command == "hammer-fit":
                if args.budget < 6:
                    raise ValueError(
                        "The Hammer budget must accommodate all six calibration anchors"
                    )
                fit(args.data, args.audit, args.output, args.threads, args.budget)
            else:
                seeds = (
                    HAMMER_SEEDS if args.seeds is None else _validated_seeds(args.seeds)
                )
                experiment(
                    args.data,
                    args.audit,
                    args.release,
                    seeds,
                    args.output,
                    args.threads,
                )
            print(args.output)
        elif args.adroit_command == "pomdar":
            from .pomdar import commission

            report = commission(args.root, args.output)
            print(args.output)
            if not report["passed"]:
                raise ValueError(
                    "The PoMDAR commissioning report contains failed checks"
                )
        elif args.adroit_command in ("pomdar-grasp-fit", "pomdar-grasp"):
            from .pomdar_grasp import GRASP_SEEDS, experiment, fit

            if args.adroit_command == "pomdar-grasp-fit":
                if min(args.candidates, args.threads) < 1:
                    raise ValueError("Candidate and thread counts must be positive")
                fit(
                    args.root,
                    args.output,
                    args.candidates,
                    args.threads,
                    robust=args.robust,
                )
            else:
                seeds = (
                    GRASP_SEEDS if args.seeds is None else _validated_seeds(args.seeds)
                )
                experiment(args.root, args.release, args.output, seeds)
            print(args.output)
        elif args.adroit_command in ("live", "rollout-video"):
            from .live import record, serve

            defaults = (
                {"calibration": 5101, "inference": 6702, "test": 6702}
                if args.task == "hammer"
                else {"calibration": 5101, "inference": 6101, "test": 6404}
            )
            seed = defaults[args.stage] if args.seed is None else args.seed
            _validated_seeds([seed])
            inputs = (
                args.stage,
                seed,
                args.condition,
                args.data,
                args.audit,
                args.catalog,
            )
            if args.adroit_command == "live":
                serve(
                    *inputs,
                    args.port,
                    args.demo,
                    task=args.task,
                    hammer_release=args.hammer_release,
                )
            else:
                record(
                    *inputs,
                    args.output,
                    task=args.task,
                    hammer_release=args.hammer_release,
                )
                print(args.output)
    except ModuleNotFoundError as error:
        if error.name in ("gymnasium", "gymnasium_robotics", "mujoco", "PIL", "h5py"):
            raise ValueError(
                "Install the ADROIT extra with uv sync --extra adroit"
            ) from error
        raise
