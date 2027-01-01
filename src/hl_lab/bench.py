"""USB RC bench transport and telemetry. No board is armed until bench is invoked."""

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from queue import Full, Queue
from threading import Thread
from time import monotonic, perf_counter_ns

import numpy as np

from .experiment import DEADLINE_US, Session, frame, probes
from .memory import Archive
from .model import DT, MAX_DELAY, Structure
from .plant import reference

BENCH_CASES = ("nominal", "load", "link", "delay", "compound", "return")


class BenchError(RuntimeError):
    """Loss of a bench invariant, requiring a stop."""


@dataclass(frozen=True)
class Sample:
    index: int
    clock_us: int
    flags: int
    adc: tuple[int, int]

    @property
    def truth(self) -> Structure:
        return Structure("linear", 10 if self.flags & 2 else 0, 1 if self.flags & 1 else 0)


class TraceWriter:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = path.open("x")
        self.pending: Queue[dict | None] = Queue(maxsize=256)
        self.error: OSError | None = None
        self.thread = Thread(target=self._write, name="bench-log", daemon=True)
        self.thread.start()

    def _write(self) -> None:
        with self.handle:
            while (row := self.pending.get()) is not None:
                try:
                    self.handle.write(json.dumps(row, allow_nan=False) + "\n")
                    self.handle.flush()
                except OSError as exc:
                    self.error = exc

    def append(self, data: dict) -> None:
        if self.error:
            raise BenchError(f"trace writer failed: {self.error}")
        try:
            self.pending.put_nowait(data)
        except Full as exc:
            raise BenchError("trace writer did not keep up") from exc

    def close(self) -> None:
        self.pending.put(None)
        self.thread.join()
        if self.error:
            raise BenchError(f"trace writer failed: {self.error}")


class Protocol:
    def __init__(self, transport):
        self.transport = transport

    def send(self, text: str) -> None:
        self.transport.write((text + "\n").encode("ascii"))

    def receive(self, expected: str, timeout: float) -> list[str]:
        until = monotonic() + timeout
        while monotonic() < until:
            raw = self.transport.readline(96)
            if not raw:
                continue
            if not raw.endswith(b"\n"):
                raise BenchError("partial or oversized serial record")
            fields = raw.decode("ascii").split()
            if not fields:
                continue
            if fields[0] == "E" and expected != "STOPPED":
                raise BenchError("firmware stopped: " + " ".join(fields[1:]))
            if fields[0] == expected:
                return fields[1:]
            if fields[0] in ("S", "A") and expected != "STOPPED":
                raise BenchError(f"serial sequence mismatch while waiting for {expected}")
        raise BenchError(f"timeout waiting for {expected}")

    def handshake(self) -> None:
        deadline = monotonic() + 5
        while True:
            self.send("HELLO")
            try:
                ready = self.receive("READY", 0.45)
            except BenchError as exc:
                if monotonic() < deadline and str(exc) == "timeout waiting for READY":
                    continue
                raise
            if ready != ["1", str(DEADLINE_US)]:
                raise BenchError("bench firmware version or sample interval mismatch")
            return

    def sample(self, expected: int) -> Sample:
        index, clock, flags, adc0, adc1 = map(int, self.receive("S", 0.16))
        if index != expected or not 0 <= clock <= 0xFFFFFFFF or not 0 <= flags <= 7:
            raise BenchError("invalid sample sequence or switch state")
        if not 0 <= adc0 <= 1023 or not 0 <= adc1 <= 1023:
            raise BenchError("invalid ADC value")
        return Sample(index, clock, flags, (adc0, adc1))

    def apply(self, index: int, pwm: np.ndarray) -> tuple[int, tuple[int, int]]:
        self.send(f"SET {index} {pwm[0]} {pwm[1]}")
        echoed, age, a, b = map(int, self.receive("A", 0.15))
        if echoed != index or age < 0 or not 0 <= a <= 255 or not 0 <= b <= 255:
            raise BenchError("invalid actuation acknowledgement")
        if age >= DEADLINE_US:
            raise BenchError(f"board missed the {DEADLINE_US} µs command deadline")
        return age, (a, b)

    def stop(self) -> None:
        self.send("STOP")
        self.receive("STOPPED", 0.2)


def run_bench(
    port: str,
    trace: Path,
    seconds: float,
    seed: int,
    scenario: str,
    mode: str,
    archive: Archive,
    extra: tuple[Structure, ...] = (),
    rig_id: str = "uno-rc",
) -> dict:
    import serial

    with serial.Serial(port, 115200, timeout=0.025, write_timeout=0.10, exclusive=True) as transport:
        return run_protocol(Protocol(transport), trace, seconds, seed, scenario, mode, archive, extra, rig_id)


def run_protocol(
    protocol: Protocol,
    trace: Path,
    seconds: float,
    seed: int,
    scenario: str,
    mode: str,
    archive: Archive,
    extra: tuple[Structure, ...] = (),
    rig_id: str = "uno-rc",
) -> dict:
    count = round(seconds / DT)
    control = Session("linear", 2, mode, archive, extra, paced=True)
    target = np.asarray([reference(k * DT, 2) for k in range(count + MAX_DELAY + 1)])
    probe = probes(seed, count, 2)
    errors, post, control_us, ages, intervals = [], [], [], [], []
    events, switches = [], []
    last: Sample | None = None
    error = None
    status = "finished"
    log = TraceWriter(trace)
    try:
        log.append(
            {
                "type": "run",
                "source": "hardware",
                "status": "running",
                "law": "linear",
                "phase": "testing",
                "scenario": scenario,
                "channels": 2,
                "mode": mode,
                "seed": seed,
                "rig_id": rig_id,
                "created": datetime.now(UTC).isoformat(),
                "dt_s": DT,
            }
        )
        protocol.handshake()
        protocol.send("ARM")
        protocol.receive("ARMED", 1)
        for k in range(count):
            sample = protocol.sample(k)
            start = perf_counter_ns()
            if last is not None:
                intervals.append((sample.clock_us - last.clock_us) % (2**32))
            y = np.asarray(sample.adc, dtype=float) / 1023
            tick = control.tick(k, y, target[k : k + MAX_DELAY + 2], probe[k])
            pwm = np.rint(tick.command * 255).astype(int)
            age, applied = protocol.apply(k, pwm)
            transmitted = pwm.astype(float) / 255
            control.record_realized(transmitted)
            host_us = (perf_counter_ns() - start) / 1000
            record = frame(k, y, target[k], tick, control, host_us, "testing", sample.truth.name)
            record.update(
                {
                    "type": "sample",
                    "adc": list(sample.adc),
                    "command": transmitted.tolist(),
                    "firmware_us": sample.clock_us,
                    "switches": sample.flags,
                    "board_command_age_us": age,
                    "applied_pwm": applied,
                }
            )
            if last is not None and last.flags != sample.flags:
                record["intervention"] = True
                events.append({"step": k, "flags": sample.flags, "truth": sample.truth.name})
            tracking = float(np.mean(np.abs(y - target[k])))
            errors.append(tracking)
            if events:
                post.append(tracking)
            control_us.append(tick.control_us)
            ages.append(age)
            if tick.decision.event:
                switches.append(
                    {
                        "step": k,
                        "event": tick.decision.event,
                        "actual": record["controller"],
                        "truth": sample.truth.name,
                    }
                )
            last = sample
            log.append(record)
            if control.controller.trip:
                raise BenchError("host voltage interlock")
    except KeyboardInterrupt:
        status, error = "stopped", "operator interrupted trial"
    except (BenchError, OSError, ValueError) as exc:
        status, error = "failed", str(exc)
    finally:
        try:
            protocol.stop()
        except (BenchError, OSError) as exc:
            status = "failed"
            error = f"{error}; STOP acknowledgement unavailable: {exc}" if error else str(exc)
        control.close()
        summary = {
            "type": "summary",
            "status": status,
            "error": error,
            "samples": len(errors),
            "scenario": scenario,
            "mode": mode,
            "seed": seed,
            "rig_id": rig_id,
            "mae": float(np.mean(errors)) if errors else None,
            "post_mae": float(np.mean(post)) if post else None,
            "control_p99_us": float(np.quantile(control_us, 0.99)) if control_us else None,
            "board_command_p99_us": float(np.quantile(ages, 0.99)) if ages else None,
            "board_interval_p99_us": float(np.quantile(intervals, 0.99)) if intervals else None,
            "supervisor_skipped": control.skipped,
            "supervisor_expired": control.expired,
            "interventions": events,
            "controller_events": switches,
        }
        try:
            log.append(summary)
        finally:
            log.close()
    return summary
