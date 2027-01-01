# HL Generalisation

A control-engineering lab for testing when a deterministic controller should retune its parameters, change its structure, or continue under guarded control while it gathers evidence.

The lab includes electrically and hydraulically motivated simulations, a live CPU thermal experiment, a two-node USB RC bench, a live dashboard, and a regression gate for controller structures proposed by coding agents.

The 3-D lab adds deformable shell threading, quadruped aerial recovery, a benchtop pen fixture, and a full ADROIT hand track. The ADROIT track uses the official benchmark assets and a pinned MuJoCo engine. [ADROIT commissioning](docs/adroit.md) · [Earlier 3-D experiments](docs/physics.md)

## Run the lab

Use Python 3.11+ and uv from this directory.

```sh
uv run --no-editable hl train --output runs/experience.json
uv run --no-editable hl serve --archive runs/experience.json --demo
```

Open [the local dashboard](http://127.0.0.1:8765). The demo runs a held-out tank experiment. **Training** adds a labelled calibration to the archive. **Inference** shows the deployed supervisor’s decisions. **Testing** scores an episode against its intervention schedule. The charts show measurements, commands, reference, held-out residuals, and phase decisions. Start a new run after the demo finishes.

## Control flow

```mermaid
flowchart LR
    Plant["Plant or simulator"] --> Sensors["Timestamped measurements"]
    Sensors --> Loop["50 Hz controller and command limits"]
    Loop --> Plant
    Sensors --> Window["Bounded measurement and command history"]
    Window --> Fit["Background identification"]
    Memory["Calibration experience"] --> Fit
    Fit --> Gate["Evidence, excitation and dwell checks"]
    Gate -->|Parameter update or structure switch| Loop
    Gate -->|Weak or conflicting evidence| Guard["Guarded control"]
    Guard --> Loop
    Window --> Trace["Live telemetry and trial records"]
    Gate --> Trace
    Trace --> Agent["Coding agent proposal"]
    Agent --> Review["Paired regression tests"]
    Review -->|Approved portfolio| Fit
```

The controller computes a command from the current structure, estimated coefficients, and reference preview. The supervisor tests whether a refit of that structure still explains the plant, then compares it with other supported structures using chronological held-out data. A coding agent can extend the structure portfolio through a versioned JSON proposal. The deployed controller only sees a release after the evaluation step.

## Reproduce the experiments

```sh
uv run --no-editable hl benchmark --archive runs/experience.json
uv run --no-editable hl scale --archive runs/experience.json
uv run --no-editable hl boundary --archive runs/experience.json
uv run --no-editable hl release-latency --archive runs/experience.json
```

The report, individual trials, and measurement environment are saved in `runs/benchmark`, `runs/scale`, `runs/boundary`, and `runs/release-latency`. The comparison uses paired seeds and includes fixed PI, parameter-only adaptation, switching without an archive, whole-episode retrieval, factorized experience, and an evaluator-labelled oracle.

```sh
uv run --no-editable hl agent-request --archive runs/experience.json
uv run --no-editable hl agent-evaluate examples/second-neighbor.json --archive runs/experience.json
uv run --no-editable hl benchmark --archive runs/experience.json --release runs/agent/release.json --scenarios rc-cross-link --output runs/agent/test
```

The example agent proposal was derived from the development trace. Its held-out transfer test changes the number of channels and combines the new topology with a previously seen actuator delay.

## Run a live physical experiment

On Apple Silicon, the thermal study closes the loop around measured CPU temperature using a bounded workload. The same study compares timing changes, gain changes and their combination. [Thermal protocol and live dashboard](docs/thermal.md)

## Run a 3-D experiment

```sh
uv run --no-editable --extra adroit hl adroit validate
uv run --no-editable --extra adroit hl adroit render pen
```

The ADROIT commands check all four official v2 environments and render the complete wrist, palm and fingers. The dexterity guide covers the held-out controls, live Pen and Hammer dashboards, and policy experiments in PoMDAR, DexJoCo, and BiDex-100. [ADROIT lab guide](docs/adroit.md)

The earlier Pen heading counts used a loose retention rule and are not in-hand spins under the strict audit. The retained result on the unmodified hand is shaft rotation, with the replay and the six 1 mm shifts, in the [ADROIT hand note](docs/dex.md). The older heading study, including the loose scores, is in the [Pen spin study](docs/adroit.md#pen-spinning-with-a-final-catch).

Run `hl physics live cloth` or `hl physics live acrobat` with the physics extra to open the [earlier 3-D viewer](http://127.0.0.1:8780).

## Replay a physical experiment

The published three-tank records provide a transfer check with real pressures and pump inputs. The two single-leak runs calibrate the mechanisms. The held-out run contains both leaks.

```sh
uv run --no-editable hl recorded-tanks --download
uv run --no-editable hl serve --port 8770 --trace runs/physical-data/study/local-balance.jsonl
```

Open [the physical replay](http://127.0.0.1:8770). The ZeMA hydraulic recording study also tests withheld combinations across four mechanisms with `hl zema --download`. For the shared-supply simulation, use `hl shared-supply --help` or follow the experiment guide.

## Engineer’s guide

- [Experiment design, controller equations, and evaluation criteria](docs/experiments.md)
- [Two-node RC fixture, firmware, calibration, and physical trial protocol](docs/bench.md)
- [Contact-rich 3-D benchmark results and numerical checks](docs/physics-results.md)
- [Measured results and limitations](docs/results.md)

The code is licensed under [Apache 2.0](LICENSE).
