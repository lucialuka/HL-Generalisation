"""Temperature telemetry and bounded CPU pulses on Apple Silicon."""

import json
import os
import platform
import re
import select
import subprocess
import time
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tempfile import gettempdir
from typing import Self

SAMPLE_S = 0.5
PULSE_S = 0.4
MAX_PERMILLE = 650


@dataclass(frozen=True)
class TemperatureSample:
    seconds: float
    cpu_c: float
    cpu_w: float


@dataclass(frozen=True)
class WorkPulse:
    elapsed_s: float
    cpu_s: float


class LineProcess:
    def __init__(self, *command: str):
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            bufsize=0,
        )
        self.pending = b""

    def read(self, timeout: float) -> bytes:
        stdout = self.process.stdout
        assert stdout is not None
        deadline = time.monotonic() + timeout
        while b"\n" not in self.pending:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([stdout], [], [], remaining)[0]:
                raise RuntimeError("Timed out waiting for the measurement process")
            data = os.read(stdout.fileno(), 65536)
            if not data:
                raise RuntimeError(f"Measurement process exited with status {self.process.poll()}")
            self.pending += data
            if len(self.pending) > 262144:
                raise RuntimeError("Measurement line is too long")
        line, self.pending = self.pending.split(b"\n", 1)
        return line

    def write(self, line: bytes) -> None:
        stdin = self.process.stdin
        assert stdin is not None
        stdin.write(line)

    def close(self) -> None:
        if self.process.stdin is not None:
            self.process.stdin.close()
        if self.process.poll() is None:
            self.process.terminate()
        try:
            self.process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        if self.process.stdout is not None:
            self.process.stdout.close()


class MacThermalDevice:
    def __init__(self, monitor: Path, worker: Path):
        self.monitor = monitor
        self.worker = worker
        self.stack = ExitStack()

    def __enter__(self) -> Self:
        if platform.system() != "Darwin" or platform.machine() != "arm64":
            raise RuntimeError("The thermal experiment requires an Apple Silicon Mac")
        import fcntl

        try:
            lock = self.stack.enter_context((Path(gettempdir()) / f"hl-thermal-{os.getuid()}.lock").open("a"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("Another workload trial is already active on this Mac") from exc
            self.pulses = LineProcess(str(self.worker))
            self.stack.callback(self.pulses.close)
            if self.pulses.read(2) != b"READY 1":
                raise RuntimeError("Unexpected thermal workload protocol")
            self.telemetry = LineProcess(str(self.monitor), "pipe", "--interval", "500")
            self.stack.callback(self.telemetry.close)
        except BaseException:
            self.stack.close()
            raise
        return self

    def __exit__(self, *_):
        self.stack.close()

    def sample(self) -> TemperatureSample:
        data = json.loads(self.telemetry.read(2))
        temperature = data.get("temp", {}).get("cpu_temp_avg")
        if temperature is None or not 10.0 < temperature < 80.0:
            raise RuntimeError("CPU temperature is unavailable or outside the instrument range")
        stamp = datetime.fromisoformat(data["timestamp"]).timestamp()
        if abs(time.time() - stamp) > 1.5:
            raise RuntimeError("Temperature measurement arrived too late")
        power = float(data.get("cpu_power", 0.0))
        if not 0.0 <= power <= 1000.0:
            raise RuntimeError("Unexpected CPU power measurement")
        return TemperatureSample(stamp, float(temperature), power)

    def heat(self, step: int, fraction: float) -> WorkPulse:
        if not 0.0 <= fraction <= 1.0:
            raise ValueError("Workload request must be a fraction from 0 to 1")
        duty = round(fraction * MAX_PERMILLE)
        self.pulses.write(f"{step} {duty}\n".encode("ascii"))
        response = self.pulses.read(1.1)
        parts = re.fullmatch(rb"DONE (\d+) (\d+) (\d+)", response)
        if parts is None or int(parts[1]) != step:
            if response.startswith(b"HALT "):
                raise RuntimeError("The workload stopped on a macOS thermal or Low Power Mode condition")
            raise RuntimeError("Workload acknowledgment did not match the request")
        elapsed, cpu = int(parts[2]) / 1e9, int(parts[3]) / 1e9
        if not 0 < elapsed <= 0.95 or cpu > PULSE_S * duty / 1000 + 0.006:
            raise RuntimeError("Workload acknowledgment exceeded the allotted pulse budget")
        return WorkPulse(elapsed, cpu)
