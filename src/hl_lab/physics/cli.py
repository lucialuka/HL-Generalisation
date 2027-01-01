"""Optional MuJoCo commands, imported without loading the engine."""

import argparse
import json
from pathlib import Path


def _case_options(command: argparse.ArgumentParser) -> None:
    command.add_argument("task", choices=("cloth", "acrobat", "pen"))
    command.add_argument("--profile", default="compound")
    command.add_argument("--seed", type=int, default=8101)
    command.add_argument("--mode", choices=("fixed", "gain", "hybrid"), default="hybrid")
    command.add_argument("--archive", type=Path)
    command.add_argument("--solver-profile", type=Path, help="apply a qualified shell solver configuration")


def register(command: argparse.ArgumentParser) -> None:
    commands = command.add_subparsers(dest="physics_command", required=True)
    run = commands.add_parser("run", help="simulate and record one 3-D episode")
    _case_options(run)
    run.add_argument("--fine", action="store_true", help="halve the timestep and refine the shell mesh")
    run.add_argument("--audit", action="store_true", help="inspect rigid contacts at every physics substep")
    run.add_argument("--output", type=Path)

    replay = commands.add_parser("render", help="export a still and silent 3-D replay")
    replay.add_argument("directory", type=Path)
    replay.add_argument("--still", action="store_true", help="write only the still frame")
    replay.add_argument("--time", type=float)
    replay.add_argument("--contacts", action="store_true")

    live = commands.add_parser("live", help="watch an episode running in the 3-D browser viewer")
    _case_options(live)
    live.add_argument("--port", type=int, default=8780)
    live.add_argument("--demo", action="store_true", help="start before the browser connects")

    train = commands.add_parser("train", help="fit bounded controller recipes on isolated perturbations")
    train.add_argument(
        "--tasks", choices=("cloth", "acrobat", "pen"), nargs="+", default=["cloth", "acrobat", "pen"]
    )
    train.add_argument("--jobs", type=int, default=1)
    train.add_argument("--output", type=Path, default=Path("runs/physics/training"))

    revision = commands.add_parser("revise", help="gate revised contact mechanisms at two timesteps")
    revision.add_argument("--archive", type=Path, default=Path("runs/physics/training/recipes.json"))
    revision.add_argument("--output", type=Path, default=Path("runs/physics/revision"))
    revision.add_argument("--jobs", type=int, default=1)

    study = commands.add_parser("benchmark", help="compare frozen recipes on paired unseen combinations")
    study.add_argument(
        "--tasks", choices=("cloth", "acrobat", "pen"), nargs="+", default=["cloth", "acrobat", "pen"]
    )
    study.add_argument("--seeds", type=int, nargs="+", default=list(range(8101, 8121)))
    study.add_argument("--nominal", action="store_true", help="also include clean conditions")
    study.add_argument("--archive", type=Path, default=Path("runs/physics/training/recipes.json"))
    study.add_argument("--output", type=Path, default=Path("runs/physics/study"))
    study.add_argument("--reference", type=Path, help="compare the original hybrid recipe within each seed")
    study.add_argument("--fine", action="store_true", help="use the refined timestep and shell mesh")
    study.add_argument(
        "--audit", action="store_true", help="confirm rigid contact events in a separate replay"
    )

    check = commands.add_parser("verify", help="compare substep paths and rerun with a finer model")
    check.add_argument(
        "--tasks", choices=("cloth", "acrobat", "pen"), nargs="+", default=["cloth", "acrobat", "pen"]
    )
    check.add_argument("--seeds", type=int, nargs="+", default=[8101, 8107, 8113])
    check.add_argument("--archive", type=Path, default=Path("runs/physics/training/recipes.json"))
    check.add_argument("--output", type=Path, default=Path("runs/physics/verification"))

    latency = commands.add_parser(
        "latency", help="measure alternative shell contact solvers at equal mesh resolution"
    )
    latency.add_argument("--seeds", type=int, nargs="+", default=[8210, 8213, 8217, 8221, 8229])
    latency.add_argument("--archive", type=Path, default=Path("runs/physics/training/recipes.json"))
    latency.add_argument("--output", type=Path, default=Path("runs/physics/latency"))
    latency.add_argument("--confirm", type=Path, help="retest the selected solver from a prior timing study")


def execute(args: argparse.Namespace) -> None:
    try:
        from . import lab, study
    except ModuleNotFoundError as error:
        if error.name == "mujoco":
            raise ValueError("Install the physics extra with uv sync --extra physics") from error
        raise

    seeds = getattr(args, "seeds", [getattr(args, "seed", 0)])
    if len(set(seeds)) != len(seeds) or any(not 0 <= seed < 2**32 for seed in seeds):
        raise ValueError("Seeds must be distinct unsigned 32-bit integers")
    if args.physics_command in ("run", "live"):
        params = study.parameters_for(args.archive, args.task, args.mode)
        if args.solver_profile:
            if args.task != "cloth":
                raise ValueError("Solver profiles are calibrated for the shell task")
            from .latency import qualified_settings

            solver, iterations, tolerance = qualified_settings(args.solver_profile)
            params = {**(params or {}), "solver": solver, "iterations": iterations, "tolerance": tolerance}
        if args.profile not in lab.PROFILES[args.task]:
            raise ValueError(f"Unknown {args.task} profile. Choose from {', '.join(lab.PROFILES[args.task])}")
    if args.physics_command == "run":
        directory = (
            args.output
            or Path("runs/physics/replays") / f"{args.task}-{args.profile}-{args.seed}-{args.mode}"
        )
        plant, trial = lab.run_case(
            args.task,
            args.profile,
            args.seed,
            args.mode,
            params,
            fine=args.fine,
            capture=True,
            audit=args.audit,
        )
        lab.record(directory, plant, trial)
        print(json.dumps(trial.outcome, indent=2, allow_nan=False))
        print(directory)
    elif args.physics_command == "render":
        from .render import export

        export(args.directory, video=not args.still, time=args.time, contacts=args.contacts)
        print(args.directory)
    elif args.physics_command == "live":
        from .live import serve

        serve(args.task, args.profile, args.seed, args.mode, params, args.port, args.demo)
    elif args.physics_command == "train":
        if args.jobs < 1:
            raise ValueError("At least one search worker is required")
        study.train(tuple(args.tasks), args.output, args.jobs)
    elif args.physics_command == "revise":
        if args.jobs < 1:
            raise ValueError("At least one search worker is required")
        study.revise(args.archive, args.output, args.jobs)
    elif args.physics_command == "benchmark":
        study.benchmark(
            tuple(args.tasks),
            tuple(args.seeds),
            args.output,
            args.archive,
            nominal=args.nominal,
            reference=args.reference,
            fine=args.fine,
            audit=args.audit,
        )
        print(args.output / "summary.md")
    elif args.physics_command == "latency":
        from .latency import latency

        print(
            json.dumps(
                latency(tuple(args.seeds), args.archive, args.output, args.confirm)["selected"], indent=2
            )
        )
    else:
        from .verify import verify

        verify(tuple(args.tasks), tuple(args.seeds), args.archive, args.output)
        print(args.output / "verification.json")
