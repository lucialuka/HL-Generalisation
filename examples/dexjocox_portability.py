"""Exercise native DexJoCo-X hand-task cells in separate processes."""

import argparse
import ctypes
import json
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def controller_math():
    if sys.platform != "darwin":
        yield
        return
    load_library = ctypes.CDLL
    system_math = load_library("/usr/lib/libSystem.B.dylib")

    def load_native(name, *args, **kwargs):
        return system_math if name == "libm.so.6" else load_library(name, *args, **kwargs)

    ctypes.CDLL = load_native
    try:
        yield
    finally:
        ctypes.CDLL = load_library


def cell(root: Path, task: str, hand: str) -> dict:
    sys.path[:0] = [str(root / "evaluation"), str(root / "simulator")]
    import numpy as np

    with controller_math():
        from dexjoco.numerics import math_fingerprint
        from runtime import Runtime

    runtime = Runtime(task, hand, 0, "grouped80_v1", "native", render=False)
    try:
        observation = runtime.observation()
        action = runtime.encode_action(runtime.e.hold_action())
        runtime.step(action)
        observation_ok = observation["state"].shape == (80,) and np.isfinite(observation["state"]).all()
        finite = bool(observation_ok and np.isfinite(action).all() and np.isfinite(runtime.d.qpos).all())
        fingerprint = math_fingerprint()
        expected = json.loads((root / "requirements" / "native-replay-fingerprint.json").read_text())[
            "controller_math"
        ]
        return {
            "task": task,
            "hand": hand,
            "passed": finite and fingerprint == expected,
            "state_dims": int(observation["state_mask"].sum()),
            "action_dims": int(observation["action_mask"].sum()),
            "math_fingerprint": fingerprint,
        }
    finally:
        runtime.close()


def run(root: Path, output: Path) -> dict:
    protocol = json.loads((root / "evaluation" / "eval_protocol.json").read_text())
    rows = []
    report = {
        "scope": "native camera-free reset, contract check and one hold step per hand-task cell",
        "passed": False,
        "expected_cells": len(protocol["tasks"]) * len(protocol["hands"]),
        "groups": rows,
    }
    for task in protocol["tasks"]:
        for hand in protocol["hands"]:
            command = [sys.executable, __file__, str(root), str(output), "--cell", task, hand]
            try:
                process = subprocess.run(command, capture_output=True, text=True, timeout=50, check=False)
                if process.returncode == 0:
                    row = json.loads(process.stdout.strip().splitlines()[-1])
                else:
                    row = {
                        "task": task,
                        "hand": hand,
                        "passed": False,
                        "return_code": process.returncode,
                        "error": process.stderr[-1600:],
                    }
            except subprocess.TimeoutExpired:
                row = {"task": task, "hand": hand, "passed": False, "error": "Cell exceeded 50 s"}
            rows.append(row)
            print(f"{task}/{hand} {'passed' if row['passed'] else 'failed'}", flush=True)
            report["passed"] = len(rows) == report["expected_cells"] and all(item["passed"] for item in rows)
            staging = output.with_suffix(".tmp")
            staging.write_text(json.dumps(report, indent=2) + "\n")
            staging.replace(output)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cell", nargs=2)
    args = parser.parse_args()
    os.environ.setdefault("MUJOCO_GL", "disable")
    if sys.platform == "darwin":
        os.environ.setdefault("PYOPENGL_PLATFORM", "darwin")
    root = args.root.resolve()
    if args.cell is not None:
        print(json.dumps(cell(root, *args.cell)))
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if not run(root, args.output)["passed"]:
            raise SystemExit(1)
