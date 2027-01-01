# Live CPU thermal experiment

The plant is the Mac's physical CPU and heat sink. A user-space worker applies bounded CPU pulses. The controller reads the CPU temperature and aggregate CPU power through macmon. A delay queue and a gain multiplier sit between the command and the worker. This makes the intervention timing repeatable while the state, background heat, scheduler, I/O timing, and thermal response come from the machine.

The feedback loop samples at 2 Hz. The independent workload process spends at most 260 ms of one CPU core per request and checks the macOS thermal and Low Power Mode state during each pulse. The host applies an additional temperature ceiling and stops on stale telemetry. A per-user lock allows one workload trial at a time. Power and temperature acquisition uses macmon's normal user-space monitor. [macmon documentation](https://github.com/vladkens/macmon), [Apple thermal state guidance](https://developer.apple.com/documentation/xcode/responding-to-power-notifications)

## Apparatus and protocol

1. Start each trial with 13 s of idle measurements. Anchor the temperature reference to the median of the last ten idle samples and ramp it 2 °C above the baseline.
2. Collect one open-loop calibration with known stages for the nominal actuator, a gain of 0.65, and a four-second command delay. Fit one shared thermal model and separate nominal and derated input-gain priors. Retain the raw observations and freeze the archive before testing.
3. In each compound test, introduce the gain of 0.65 and the four-second delay together at the 28 s intervention. The controller receives the requested duty, filtered temperature, and measured CPU power. The scorer receives the injected delay, gain, and applied duty.
4. Compare fixed PI, parameter-only adaptation, temperature-only switching, and switching using power prediction. Use the same reference and probe seed within each block. Use opposite controller orders for seeds 71 and 72.
5. Verify a follow-up timing criterion with fresh seeds 81 and 82. Compare parameter adaptation and centered power evidence with the same half-second excitation, reversing order across seeds. Use a separate gain-only trial as a no-structure-change control.
6. Score the first structural commit with a 12 s decision deadline and count incorrect commits anywhere in the run. Report tracking error separately during the first 15 s after intervention and through the rest of the trial. Retain interrupted runs and sample overruns in the report.

The raw temperature is smoothed for feedback. A switched controller projects the measured state through the pending command queue before calculating duty. Parameter updates continue by estimating the cooling rate, duty gain, and heat bias for the active structure. The first power-based detector compares predictions from separately refitted possible delays on blocked recent data. The follow-up uses two blocks of mean-centered power and command data. It profiles out the idle power and the gain in each block, then requires the alternative to improve both residuals and exhibit positive, excited command-to-power response. Centering matters on a multi-process laptop because short-term shifts in background CPU power can otherwise be misread as new actuator timing.

A compound trial evaluates mechanism reuse because calibration includes the individual gain and delay changes. Its timed delay affects the workload command path. The heat transfer itself is physical. Absolute effect sizes depend on the computer, workload schedule, and ambient conditions. These small paired blocks provide engineering measurements on one host.

## Run and watch

The experiment uses a locally built workload helper and macmon on Apple Silicon. Compile the helper from the repository root.

```sh
mkdir -p runs/thermal/bin
cc -O2 -Wall -Wextra -Werror -framework Foundation \
  hardware/mac_thermal/workload.m -o runs/thermal/bin/workload
```

Run calibration, then fit the archive. Use `--monitor PATH` if the macmon executable is outside the shell's executable path.

```sh
uv run --no-editable hl thermal --case calibration --seed 60 \
  --trace runs/thermal/calibration.jsonl
uv run --no-editable hl thermal-calibrate runs/thermal/calibration.jsonl
```

In a second terminal, start the read-only dashboard pointing at a new trace path. It waits for the experiment to begin and displays real measurements, the fitted temperature model, and the intervention and commit times.

```sh
uv run --no-editable hl serve --port 8769 --trace runs/thermal/compound-81.jsonl
```

```sh
uv run --no-editable hl thermal --case compound --mode centered-power \
  --probe-ticks 1 --seed 81 --seconds 60 --trace runs/thermal/compound-81.jsonl
uv run --no-editable hl thermal-report runs/thermal/compound-81.jsonl
```

The JSONL trace records the worker's actual CPU time for each pulse, measured aggregate power, temperature, and controller command latency. Thermal sampling interval and the command calculation are timed separately. The dashboard plots physical °C and shows delivered worker utilization in units of one core.

Use `--inference` on a closed-loop run to watch the deployed controller with a frozen calibration and no intervention labels in the dashboard. The trace still retains evaluation fields for offline scoring. Start the viewer, then run the delay-only demonstration in a second terminal.

```sh
uv run --no-editable hl serve --port 8772 --trace runs/thermal/inference/demo.jsonl
```

```sh
uv run --no-editable hl thermal --inference --case lag --mode centered-power \
  --probe-ticks 1 --seed 84 --seconds 50 --trace runs/thermal/inference/demo.jsonl
```
