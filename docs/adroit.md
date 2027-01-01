# ADROIT dexterity lab

The dexterity lab uses Farama's released ADROIT models for Pen, Door, Hammer, and Relocate. It loads the same MJCF files as the v2 benchmark environments. The earlier pen fixture uses separate catch jaws and has its own protocol. [ADROIT environments](https://robotics.farama.org/envs/adroit_hand/index.html) · [Earlier fixture](physics.md)

## Commission the model

```sh
uv run --locked --extra adroit hl adroit validate
uv run --locked --extra adroit hl adroit render pen
uv run --locked --extra adroit hl adroit render pen --still --collisions --output runs/adroit/collisions
```

The audit requires Gymnasium-Robotics 1.4.3 and MuJoCo 4.2.0. It checks the released scene XML, mesh and texture inputs against SHA-256 digests, then compiles and verifies the four scenes. The compiler yields 24 named hand and wrist hinges, 11 mesh assets and 44 tendons in each scene. Door, Hammer and Relocate add base drives. The geometry used for contact is distinct from the visible CAD mesh.

| Environment | Generalized position coordinates | Drives | Observations | Touch zones |
| --- | ---: | ---: | ---: | ---: |
| Pen | 30 | 24 | 45 | 21 |
| Door | 30 | 28 | 39 | 21 |
| Hammer | 33 | 26 | 46 | 22 |
| Relocate | 36 | 30 | 39 | 21 |

The engine integrates at 2 ms. The wrapper sends a command every five physics steps, with a 200-command episode cap. Commissioning compares the full wrapper state and sensor readings to direct native MuJoCo steps with the same commands. It also compares fingertip Jacobians to central differences and checks mass matrix symmetry and positive definiteness, kinetic energy, commanded actuator gains, and unassisted Pen free fall. Separate contact probes exercise each named fingertip against the pen and compare a 24 ms impact at 2, 1 and 0.5 ms. All four scenes and five fingertip probes passed on the local machine. The largest nominal-to-finest tip impact position difference was 0.169 mm rounded up. These checks establish properties of the released numerical model. Hardware calibration would require measured hand trajectories and contact forces.

See `runs/adroit/commissioning/report.json` for thresholds, residuals, the solver and geometry inventory. See `runs/adroit/hand/commissioning.mp4` for the single-digit and wrist excitation recording. The render crosses 320 command steps because it is a bench sequence. The policy evaluations use the native episode cap.

## Reproduce the control study

![Control architecture from native calibration to the command loop](figures/control-architecture.svg)

[Edit the architecture in Excalidraw](figures/control-architecture.excalidraw)

Calibration replays recordings in the released simulator and freezes a bank
of usable motions. At reset, the controller selects a motion and sets its
timing and coordinates. At command tick $t$, $q_t$ denotes the measured joints,
$\hat q_t$ denotes the planned joints, and $k_t$ counts measured contacting
digits. Dividing each joint error by the corresponding actuator half-range
expresses it in normalized command units. The controller caps and scales that
correction before adding it to the reference command $u_t^0$.

![Two-mode Pen tracking and recovery rule](figures/control-recovery.svg)

[Edit the recovery rule in Excalidraw](figures/control-recovery.excalidraw)

```sh
uv run --locked --extra adroit hl adroit data
uv run --locked --extra adroit hl adroit replay
uv run --locked --extra adroit hl adroit train
uv run --locked --extra adroit hl adroit benchmark
uv run --locked --extra adroit hl adroit plan
uv run --locked --extra adroit hl adroit plan --budget 8 --output runs/adroit/control/catalog-compact.json
uv run --locked --extra adroit hl adroit shifts
```

`data` fetches and checksums the four pinned public Minari Human collections. The HDF5 files store each reset with an initial observation and a success flag. The loader pairs each action with the following success flag. `replay` restores the stored state, applies the original action sequence and publishes both full-length results and results restricted to the native cap. The frozen v2 benchmarking resets are separate from these demonstration resets. [Minari ADROIT Human data](https://huggingface.co/datasets/farama-minari/D4RL/tree/a0fd465d1d9d253b075d532b270e03d8fb4f46e6)

### Data and latency boundaries

| Role | Inputs |
| --- | --- |
| Experience | 20 of 25 Human demonstrations per task, excluding episode IDs congruent to 4 modulo 5 |
| Calibration | Official reset seeds 5101–5106 |
| Nominal test | Official reset seeds 6101–6120 |
| Pen disturbance development | Seed blocks 6201–6220 and 6301–6320 |
| Pen disturbance test | Fresh official reset seeds 6401–6420 with harness forces |
| Relocate geometric alignment | Fresh official reset seeds 6501–6520 |
| Relocate single-motion transfer | Fresh official reset seeds 6601–6620 |
| Hammer timing | Fresh official reset seeds 6701–6720 |

The shared outcome measure is at least 20 successful command ticks according to the environment's per-step goal indicator. Reports also include first success, final success, the longest consecutive streak and return. The span of v1 episodes is sometimes greater than the v2 cap. In stock v2 replay of the original human actions, 17 Pen, 3 Door, 0 Hammer and 1 Relocate episode met the 20-tick criterion by tick 200, from 25 per task.

The observation-only comparison uses normalized actuator commands. It compares neutral commands, an initial-state-selected action sequence, nearest-neighbor feedback with bounded joint corrections, and a hysteretic phase-specific retrieval bank. The recipe archive records calibration runs and binds the verified physics report. The same-model catalog comparison searches either 80 or eight candidate action sequences on a separate copy of the official scene with the same reset. It issues the chosen sequence once on the evaluation scene. The results include model-search time before the first action and execution latency during the episode.

| Task | Neutral | Scheduled | Feedback | Phase retrieval | 80-motion catalog | Eight-motion catalog |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pen | 0/20 | 9/20 | 9/20 | 5/20 | 17/20 | 9/20 |
| Door | 0/20 | 1/20 | 0/20 | 1/20 | 17/20 | 10/20 |
| Hammer | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 |
| Relocate | 0/20 | 0/20 | 0/20 | 0/20 | 2/20 | 0/20 |

Median catalog startup latencies for Pen were 3.51 s with 80 candidates and 0.385 s with eight, measured locally. Nominal exact-model execution matches its own prediction on these resets. A hardware deployment would need a separate reset-state estimator and an uncertainty test for model mismatch.

### Transfer object and target coordinates

The Relocate alignment experiment uses the same 80 motions for each method. It maps the new object and target positions into the three forearm slide commands using the palm's translational Jacobian and installed actuator gains. It blends the object offset into the target offset using progress measured in the source demonstration. Wrist rotations and all finger targets are taken directly from the library motion. On the fresh cohort, alignment raised the number of qualifying runs from 0/20 to 20/20. Both methods use the same model search and native time cap.

The single-motion comparison measures transfer from a motion frozen during calibration. On its own fresh cohort, alignment reached 13/20 and the plain replay reached 0/20. Median alignment took 0.104 ms after reset, with zero candidate predictions during testing.

```sh
uv run --locked --extra adroit hl adroit relocate-align
uv run --locked --extra adroit hl adroit relocate-align --single
```

### Retune reach, lift, and strike

Hammer has a 200-command horizon. A timing recipe assigns separate durations to the reach, lift, and strike from a recorded human motion. The same source motion also provides the finger targets. A damped kinematic correction adapts four wrist and forearm commands to the reset board height. `hammer-fit` evaluates 2,655 timing and alignment combinations on the six calibration seeds and freezes 12 recipes, including a selection for each board height.

```sh
uv run --locked --extra adroit hl adroit hammer-fit
uv run --locked --extra adroit hl adroit hammer-timing
```

| Selection on the fresh Hammer resets | Verified successes | Median preparation | Median per-trial step p99 |
| --- | ---: | ---: | ---: |
| Nearest height, uniform timing | 0/20 | 0.078 ms | 0.977 ms |
| Nearest height, phase timing | 16/20 | 0.081 ms | 0.973 ms |
| Twelve native predictions, phase timing | 17/20 | 274.173 ms | 0.914 ms |

Each success has at least 20 qualified ticks, native hammer-head contact with the nail, and zero direct hand contact with the nail. An independent replay checks those contacts and integrates normal impulse at 2 ms resolution. All 60 paired runs matched the independent goal count and stayed within the 10 ms step interval. `runs/adroit/control/hammer-timing.json` records the commands' source recipe, timing, and contact audit per run.

### Phase changes

The Pen intervention harness measures the number of distinct contacting digits, the position error against the nominal trajectory and time since loss of contact. The controller makes bounded joint-target corrections within its current policy. It opens a separate recovery branch when the prediction has at least two contacting digits and the observed pen has none for two consecutive ticks, with more than 12 mm of position deviation and enough height to attempt recovery. It returns to tracking after three consecutive two-digit contacts or aborts recovery near the ground. Recovery predicts five short control candidates using a state copy and clears any future force input in that copy.

The harness keeps the original dynamics and adds explicit test forces. The downward load ramps to half the pen's weight. The short pulses use a lateral force and two levels of upward force. Both upward pulses broke predicted finger contact in 17 of 20 contact-aware trials and triggered a switch in 11. Recovery matched feedback's post-pulse goal counts at both levels. Across the 300 trials there were zero engine warnings and zero 10 ms overruns on this host. See `runs/adroit/control/shifts.json` for per-trial residuals and timing.

## Watch the native simulation

Start one viewer from the repository root and open [the ADROIT dashboard](http://127.0.0.1:8791). Pass `--port` for concurrent viewers.

```sh
uv run --locked --extra adroit hl adroit live --stage calibration --demo
uv run --locked --extra adroit hl adroit live --stage inference --demo
uv run --locked --extra adroit hl adroit live --stage test --demo
```

Calibration shows progress as the model scores candidate motions and then plays the chosen calibration motion. Inference selects from the compact catalog and shows the deployed Pen trajectory. Testing shows the actual response to a specified force and displays the controller mode, number of contacting digits and step-level goal indicator. The UI runs on loopback and samples the model at 25 fps before browser polling. Rendering, encoding and viewer pacing sit outside the controller latency interval.

```sh
uv run --locked --extra adroit hl adroit live --task hammer --stage calibration --demo
uv run --locked --extra adroit hl adroit live --task hammer --stage inference --demo
uv run --locked --extra adroit hl adroit live --task hammer --stage test --demo
```

Hammer calibration shows the 2,655 native predictions for one of the six anchor resets. Inference selects the nearest frozen recipe. Test predicts the 12 retained candidates and verifies the chosen motion's tool contact. The viewer displays each phase, nail travel, and the native goal indicator.

```sh
uv run --locked --extra adroit hl adroit rollout-video --stage inference --output runs/adroit/control/inference-video
uv run --locked --extra adroit hl adroit rollout-video --stage test --output runs/adroit/control/test-video
uv run --locked --extra adroit hl adroit rollout-video --task hammer --stage test \
  --output runs/adroit/control/hammer-test-video
```

These commands require FFmpeg for MP4 output and a working desktop OpenGL context on macOS. A camera-free run requires no display. The numerical test commands also run on Linux without a graphics backend.

## Pen spinning with a final catch

The heading counts later in this section use a loose retention rule: a 160 mm
radius, a 5 mN contact threshold, an 80 ms contact gap, and no wrist-speed
limit. Under that rule the nominal search was scored as 2.037 turns. The
strict audit in `src/hl_lab/dex/measure.py` rejects the same bank as ballistic
on all 10 stored motions. The nominal replay leaves hand contact, and the
wrist speed reaches several radians per second. Those loose counts are not
in-hand spins. The retained result on this plant is shaft rotation, reported
in [the ADROIT hand note](dex.md): −2.030 turns on the nominal reset, held,
with the clip moving around the barrel.

The released ADROIT Pen task measures target reorientation. This spin test
uses the same complete hand, pen, and physics over 4.52 seconds. The object
moves under the native actuators and contact dynamics. The replayer adds
colored end markers to the render so you can distinguish the two tips.

![How the pen's signed angle is measured in the palm frame](figures/pen-spin-measure.svg)

[Edit the spin measurement in Excalidraw](figures/pen-spin-measure.excalidraw)

At each 2 ms integration step, the ordered bottom and top sites give a
directed shaft vector. Rotating that vector by the inverse palm orientation
moves it from the world frame into the palm frame. Subtracting its component
along the local grasp-site $y$ axis gives the projected vector $r$. Between
two samples, the dot product of the projections gives the cosine term and the
cross product dotted with the plane normal gives the signed sine term.
Using both in `atan2` gives the signed increment. Adding increments and
dividing by $2\pi$ counts turns, with backward motion subtracting from the
count.

A retained interval begins with native hand contact. It ends after an
80 ms hand-contact gap, outside contact, an insufficient shaft projection,
or loss of proximity to the palm. The catch requires contact across the
last 0.5 seconds, with centre motion within 2 mm and shaft variation within
5 degrees.

![Measured ADROIT pen turns, contacting digits, and the final grasp](figures/adroit-spin-trace.svg)

| Test | Result |
| --- | --- |
| ADROIT Human action replays, 25 original resets | Largest retained excursion 0.289 turns. Zero complete turns. |
| ADROIT nominal actuator search, loose heading score | 2.037 turns under the loose rule. The strict audit classifies the replay as ballistic. |
| Frozen ADROIT motion, 20 small reset perturbations | Zero two-turn successes. Median excursion 0.867 turns, maximum 1.049. |
| ADROIT short-horizon feedback, the same 20 perturbations | Zero two-turn successes. Median excursion 1.214 turns, maximum 1.245. |
| Unitree Dex5s SuperMimic, published nominal simulation | 1,195/1,280 completed clips, 93.4%. |
| Unitree Dex5s SuperMimic, published disturbed simulation | 1,105/1,280 completed clips, 86.3%. |
| IQL on legacy D4RL Pen Human | Normalized reorientation return of 71.5. |

Each ADROIT perturbation shifts the pen by up to 1 mm per horizontal axis
and 1 degree on its native `OBJRx` joint at reset. The loose score checks two
heading turns and a final catch. The strict audit does not accept that score
as an in-hand spin. Unitree scores completion of a reference
clip with position and tilt limits. The two Unitree conditions both use
randomized simulation, and the disturbed one adds forces, joint freezes,
and pose perturbations. The IQL row measures accumulated reward on the
legacy goal-alignment task. [Unitree's evaluation and hardware video](https://github.com/unitreerobotics/unitree_dex5s_pen_spin/blob/3f11f6ecd60caf33df4acaa15f22f1a0933143ef/docs/RESULTS.md) · [IQL Table 3](https://arxiv.org/pdf/2110.06169)

RoboPSer reports a mean 98% success across ten task-specific tests and
500 trials on two physical hand platforms. Its Thumb-Around spin and catch
succeeds in 49 of 50 trials. The method uses hardware optimization, a learned
contact model and hardware reinforcement learning. [RoboPSer paper and demonstrations](https://arxiv.org/abs/2611.41908)

The pinned Unitree reference files cover ten motions. The local audit
fits a plane to each reference direction trace and measures 1.47–2.94
turns across the clips. The publisher's simulations supply the success
counts in the table. The local ADROIT spin and catch can be checked
independently with the recorded actuator commands and the commissioned
model.

The feedback experiment predicts 120 ms of native motion from the current
state and executes 40 ms before solving again. It scores centre, shaft, and
joint tracking along the stored path. Every matched perturbation improves
in retained excursion. The median per-episode decision p99 is 53.2 ms,
with 204 of 2,260 decisions exceeding the 40 ms window.

```sh
b=runs/adroit/control
uv run --locked --extra adroit hl adroit spin-audit
uv run --locked --extra adroit hl adroit spin-test "$b/pen-spin-catch-242/actions.npy"
PYTHONPATH=src .venv/bin/python examples/adroit_spin_video.py \
  "$b/pen-spin-catch-242/actions.npy" "$b/pen-spin-catch-242/report.json" \
  "$b/pen-spin-replay"
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 .venv/bin/python examples/adroit_spin_feedback.py \
  "$b/pen-spin-catch-242/actions.npy" "$b/pen-spin-feedback-reproduction.json"
```

The original search begins with `--direction -1 --blocks 24 --population
180`. The second run takes its first 150 ticks as the prefix and uses
`--direction -1 --blocks 22 --population 180 --contact-shortlist 24`.
The catch stage takes the first 242 ticks of that result and uses
`--direction -1 --objective hold --blocks 14 --population 288
--contact-shortlist 32`. All three use seed 8921, a 30-tick look-ahead, and
commit 15 ticks at a time during calibration. The playback executes the
frozen sequence. The results, commands, and two-camera replay are under
`runs/adroit/control/pen-spin-*`.

### Contact-triggered recovery on held-out resets

The controller tracks the first rotation. At and after 1.04 s, once it has
seen at least 0.93 retained turns, it switches if the tracking forecast
would violate the retention rules or if rotation advances by less than
0.025 turns over 160 ms while the pen is still retained. The switch gives
the planner a 300 ms horizon to search for continued rotation. After two
retained turns, the planner searches for a catch.

The simulated contact readout counts load at every 2 ms physics step. Each
forecast starts with the contact gap already measured by the controller. A
second model adds solver contact sensors for candidate rollouts. Its
positions and velocities exactly match direct integration on 47,460 audit
steps, and its hand and outside contact predicates agree at every step.
[MuJoCo contact sensor reference](https://mujoco.readthedocs.io/en/latest/XMLreference.html#sensor-contact)

![Matched reset results and the measured phase of the recovered spin](figures/adroit-spin-recovery.svg)

The counts below use the same loose heading score as the nominal search. They
are not strict in-hand spin counts.

| Controller | Median retained turns | At least two turns | Two turns and a catch |
| --- | ---: | ---: | ---: |
| Fixed replay | 0.969 | 0/20 | 0/20 |
| Trajectory tracking | 1.088 | 1/20 | 0/20 |
| Contact-triggered recovery | 1.722 | 8/20 | 7/20 |

All 20 resets use fresh perturbations with the same bounds as the initial
spin study. The controller configuration and motion library were fixed
after five development cases. On held-out seed 9716, the recovery turned
the pen 2.284 times within a 3.424 s retained interval and held it through
the final half-second. The two-camera video replays the exact 452 measured
commands from the same perturbed reset. The simulator waited for the
planner during evaluation. All 567 turn and catch decisions exceeded
their 120 ms interval. With eight sampled candidates per round, the
median per-episode turn-decision p99 falls from 958 ms to 149 ms.
That configuration misses 75 of 562 turn deadlines and completes
one two-turn spin with zero qualifying catches.

[Two-camera recovery replay](../runs/adroit/control/pen-spin-recovery-video/replay.mp4) · [Frozen motions, reports and checksums](../runs/adroit/control/pen-spin-recovery-artifacts.tar.gz)

```sh
b=runs/adroit/control
for mode in fixed track; do
  PYTHONPATH=src OPENBLAS_NUM_THREADS=1 .venv/bin/python examples/adroit_spin_recovery.py \
    "$b/pen-spin-catch-242/actions.npy" "$b/pen-spin-$mode-reproduction" \
    --cohort holdout --trials 20 "--$mode-only"
done
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 .venv/bin/python examples/adroit_spin_recovery.py \
  "$b/pen-spin-catch-242/actions.npy" "$b/pen-spin-recovery-reproduction" \
  --cohort holdout --trials 20 --population 144 --library \
  "$b/pen-spin-retained-reset/actions.npy" "$b/pen-spin-retained-prefix/actions.npy" \
  "$b/pen-spin-search-negative/actions.npy" "$b/pen-spin-recovery-development/actions.npy"
PYTHONPATH=src .venv/bin/python examples/adroit_spin_video.py \
  "$b/pen-spin-recovery-staged-holdout/actions.npy" \
  "$b/pen-spin-recovery-staged-holdout/trace.json" "$b/pen-spin-recovery-replay"
```

### Recovery with a running command clock

The motion bank contains 10 spin-and-catch runs. It is built from the
nominal reset and 29 calibration perturbations. Building the bank
re-integrates every accepted motion and compares its native score and
final hold with the collection report. It indexes each fragment by pen
pose, velocities, finger position and retained rotation.

Direct state lookup and forecast-based selection of stored fragments
complete zero catches on the 20 pilot resets. The adaptive version adds
variations in the joint commands. Eight directions in command space
come from the four-knot changes in the stored motions. It also samples
independent joint changes. It screens each candidate on an 80 ms prefix
and runs the shortlist for 300 ms. On the pilot resets this completes
two spins and catches, with a median per-episode turn p99 of 146 ms.
The synchronous pilot waits for its decisions.

![The command clock runs while a worker predicts and evaluates future commands](figures/control-paced-recovery.svg)

[Edit the command-clock diagram in Excalidraw](figures/control-paced-recovery.excalidraw)

In the wall-clock test, the simulator issues a command every 10 ms from
its active queue. A separate worker copies the state and advances it
through the commands already queued for the next 40 ms in tracking or
80 ms in recovery. It plans for that future state. At the release tick,
the command loop uses the most recent result available by the deadline
that matches the current mode and exact predicted positions and
velocities. It keeps executing the queue when a result misses its release
or the controller has moved to another mode.

The paced counts below also use the loose heading score.

| Controller on 20 fresh perturbations | Median retained turns | Two turns | Two turns and a catch |
| --- | ---: | ---: | ---: |
| Nearest motion selected at reset | 0.936 | 0/20 | 0/20 |
| Full recovery search, synchronous | 1.865 | 10/20 | 8/20 |
| Adaptive library, synchronous | 1.347 | 1/20 | 0/20 |
| Stored fragments with wall-clock forecasts | 1.131 | 1/20 | 1/20 |
| Adaptive library with wall-clock forecasts | 1.293 | 4/20 | 3/20 |
| Adaptive library with wall-clock forecasts, repeat | 1.374 | 2/20 | 1/20 |

The first paced adaptive run applied 1,208 plans, including 184 intermediate
results. It retired 15 plans after a mode change and missed zero
publication deadlines. One of 9,040 perturbed commands overran its 10 ms
period. The repeat applied 1,150 plans, missed one publication deadline,
and overran five command periods. Both runs caught the pen on seed
11214. Availability of intermediate results can vary with host timing.
The full search catches eight pens on these same resets. All 560 of its
turn and catch decisions take longer than 120 ms.
The first run's normal-speed replay shows a 2.346-turn spin and catch
on seed 11201.

[Normal-speed two-camera replay](../runs/adroit/control/pen-spin-bank-paced-video/replay.mp4) · [Motion bank, command traces and timing reports](../runs/adroit/control/pen-spin-paced-artifacts.tar.gz)

```sh
b=runs/adroit/control
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 .venv/bin/python examples/adroit_spin_library.py \
  build "$b/pen-spin-catch-242/actions.npy" "$b/pen-spin-bank-rebuilt.npz" \
  "$b/pen-spin-bank-development-0" "$b/pen-spin-bank-library-0" \
  "$b/pen-spin-bank-library-8" "$b/pen-spin-bank-library-16"
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 .venv/bin/python examples/adroit_spin_paced.py \
  "$b/pen-spin-catch-242/actions.npy" "$b/pen-spin-bank-rebuilt.npz" \
  "$b/pen-spin-bank-paced-reproduction" --policy adaptive --cohort confirmation \
  --trials 20 --track-candidates 38 --track-lead 4 --turn-lead 8
```

Use the native viewer to watch the modes and retained turns during control.
The viewer renders a copy of the live state. The timing table uses the
headless runs.

```sh
b=runs/adroit/control
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 .venv/bin/mjpython examples/adroit_spin_paced.py \
  "$b/pen-spin-catch-242/actions.npy" "$b/pen-spin-bank-rebuilt.npz" \
  "$b/pen-spin-live-reproduction" --policy adaptive --cohort confirmation \
  --offset 13 --trials 1 --track-candidates 38 --track-lead 4 --turn-lead 8 --view
```

### Changing the grip for a wider Dex5s pen

Weng's CPU evaluator drops the pen into a fixed-wrist, 22-joint Dex5s hand.
A trial passes when the hand touches the pen, keeps it off the floor for
60 seconds, and accumulates 10 effective turns. The policy uses one noisy
pose observation to select a starting point in eight target poses.
[Weng's experiment and CPU evaluator](https://trinkle23897.github.io/beating-neural-nets/)

With a thicker pen, the same joint targets change contact clearance.
The update measures loaded contacts during one eight-second run with the
original pen. At each contact, it projects the finger's position Jacobian
onto the outward contact normal. That row predicts the normal displacement
from a small joint adjustment. The desired displacement is the increase
in radius projected onto the same normal. A regularized least-squares
fit assigns one correction to each pose. We also test pooling the contacts
into a single shared correction. Both inherit the original phase selector
and command timing. The fit uses no drops with the thicker pen.

| Pen | Policy | Public CPU drops | Fresh CPU drops |
| --- | --- | ---: | ---: |
| 16 mm | Weng's 365-byte program | 111/128 | 217/256 |
| 17.6 mm | Weng's original, frozen | 113/128 | 203/256 |
| 17.6 mm | Weng's published wider-pen update | 118/128 | 225/256 |
| 17.6 mm | Shared geometric offset | 115/128 | 225/256 |
| 17.6 mm | Per-pose geometric offset | 120/128 | 220/256 |

The fit and export take about 1 ms after 0.19–0.40 s of nominal integration
and contact extraction. Both generated policies are byte-identical across
the two benchmark launches. On the 256 fresh drops, the shared offset gains
29 and loses seven relative to the frozen policy. The per-pose offset gains
26 and loses nine. The wider model uses the same 35 g pen mass and updates
the inertia to match the wider cylinder.

```sh
b=runs/adroit/benchmarks/weng-pen-spin
repository=Trinkle23897/beating-neural-nets
revision=534a76f5f96d96003623579c8688f964e093af1e
mkdir -p "$b/upstream/unitree"
for file in eval.py 365b.py 365b-thick.py; do
  curl -fLS "https://raw.githubusercontent.com/$repository/$revision/unitree/$file" \
    -o "$b/upstream/unitree/$file"
done
curl -fLS "https://media.githubusercontent.com/media/$repository/$revision/unitree/scene.npz" \
  -o "$b/upstream/unitree/scene.npz"
uv venv --python 3.12 "$b/.venv"
uv pip install --python "$b/.venv/bin/python" mujoco==3.15.0 numpy==2.2.6
OPENBLAS_NUM_THREADS=1 "$b/.venv/bin/python" examples/weng_pen_spin.py \
  "$b/upstream/unitree" "$b/local-results"
OPENBLAS_NUM_THREADS=1 "$b/.venv/bin/python" examples/weng_pen_spin.py \
  "$b/upstream/unitree" "$b/local-confirmation" --seed 983700 --trials 256
```

To watch the updated grip at real speed, run the released evaluator with
`--view --trials 1`. Use `mjpython` on macOS.

```sh
"$b/.venv/bin/mjpython" "$b/upstream/unitree/eval.py" \
  "$b/local-results/geometry_per_pose.py" --thick --seed 845275 --trials 1 --view
```

## External benchmarks

The simulators use different hands, action contracts, state inputs, and success definitions. The following experiments report each task outcome under its stated access to simulator geometry.

### PoMDAR grasping

The grasping run uses all six published ORCA grasp fixtures, with the native finger actuators and a prescribed wrist path through the stock mocap weld. It requires a 50 mm lift sustained through transport, a wrist rotation of 0.65 rad, and a settled release at least 150 mm ahead of the start. In the first matched set, moving the wrist path to the current object position raises placements from 12/120 to 84/120. Each test sends one prepared trajectory into the engine.

`--robust` searches the same 600 recipes per fixture at the nominal position and four diagonal offsets. It discards numerically unstable predictions before retaining one wrist and finger recipe per fixture. Both releases were tested on fresh shifts of up to 40 mm. The aligned five-position release prepares in a median 2.69 ms across those trials. The score below is the placement rubric for this experiment. The official human-normalized throughput requires a human timing reference. [PoMDAR protocol](https://srl-ethz.github.io/POMDAR/assets/pomdar.pdf)

| Fixture | One calibration position, aligned | Five calibration positions, aligned |
| --- | ---: | ---: |
| Wheel | 20/20 | 20/20 |
| Sphere | 19/20 | 19/20 |
| Disk | 3/20 | 20/20 |
| Small cylinder | 20/20 | 20/20 |
| Medium cylinder | 8/20 | 20/20 |
| Large cylinder | 20/20 | 20/20 |
| Total | 90/120 | 119/120 |

Place the [pinned official checkout](https://github.com/srl-ethz/pomdar_benchmark/tree/5ed1ff93fa8c5b9b16a2dce0264019ff3d951f5b) at `runs/adroit/benchmarks/pomdar/upstream`. Run the following from the project root. Omit `--robust` and `--output` from `pomdar-grasp-fit` to regenerate the one-position release. Pass `--seeds {7501..7520}` to both tests for the fresh matched comparison.

```sh
uv run --locked --extra adroit hl adroit pomdar
uv run --locked --extra adroit hl adroit pomdar-grasp-fit
uv run --locked --extra adroit hl adroit pomdar-grasp
uv run --locked --extra adroit hl adroit pomdar-grasp-fit --robust \
  --output runs/adroit/benchmarks/pomdar/grasp-release-robust.json
uv run --locked --extra adroit hl adroit pomdar-grasp --seeds {7501..7520} \
  --release runs/adroit/benchmarks/pomdar/grasp-release-robust.json \
  --output runs/adroit/benchmarks/pomdar/grasping-robust.json
uv run --locked --extra adroit hl adroit pomdar-grasp --seeds {7501..7520} \
  --output runs/adroit/benchmarks/pomdar/grasping-nominal-fresh.json
```

### DexJoCo motion transfer

The v1.1 comparison uses the released actions and reset landmarks for all 11 tasks. It retrieves one motion from the training partition, then either replays it directly, translates the wrist targets, or applies a weighted rigid transform. Each of the 20 held-out seeds per task gets the same retrieved motion in every comparison. The methods use simulator object and target poses at reset. Evaluation records the release's native `is_success` indicator.

Translation succeeds in **152/220** trials, rigid alignment in **145/220**, and fixed replay in **109/220**. Translation prepares in a median 0.63 ms. Bimanual Photograph improves from 5 to 18 successes out of 20. Bimanual Assembly scores 0/20 for all three methods and succeeds in 10 of 12 checks from its original demonstration resets. See `runs/adroit/benchmarks/dexjoco/geometry-transfer-verified.json` for all 660 test runs and 132 source replays.

Use the [pinned DexJoCo v1 checkout](https://github.com/brave-eai/dexjoco/tree/06d8b59a1a827f259e63d0fb158466f93c8ea808/dexjoco1) and its released environment for evaluation. For conversion you need a Python environment with NumPy and PyArrow. The manifest enumerates the 34 downloaded files with SHA-256 checksums. The downloader fetches action tables, metadata, and reset records. Camera video is unnecessary for this protocol. [Public data release](https://huggingface.co/datasets/DexJoCo/DexJoCo-Datasets-v1.1/tree/077bbed4a3c9807ae88dad06842b7989533ab2bc)

```sh
dexjoco=runs/adroit/benchmarks/dexjoco
UV_PROJECT_ENVIRONMENT="$(pwd)/$dexjoco/.venv" uv sync --locked --project "$dexjoco/upstream/dexjoco1"
hf download DexJoCo/DexJoCo-Datasets-v1.1 --repo-type dataset \
  --revision 077bbed4a3c9807ae88dad06842b7989533ab2bc \
  --include 'rand_obj/*/data/chunk-*/*.parquet' --include 'rand_obj/*/meta/info.json' \
  --include 'rand_obj/*/replay_initial_values.jsonl' --local-dir "$dexjoco/dataset"
cp examples/data/dexjoco-v1.1.json "$dexjoco/dataset/manifest.json"
python examples/dexjoco_transfer.py prepare "$dexjoco/dataset" "$dexjoco/dataset/native-actions"
"$dexjoco/.venv/bin/python" examples/dexjoco_transfer.py evaluate \
  "$dexjoco/upstream" "$dexjoco/dataset/native-actions" "$dexjoco/geometry-transfer-verified.json"
```

### DexJoCo-X native motion transfer

The legacy DexJoCo port used three published scene seeds in each of 14 DexJoCo-X task and hand combinations. Fixed replay scored 0/42 and wrist alignment scored 1/42, on Pick Bucket with XHand. The port mapped the old finger arrays into the receiving hands' function-aligned slots and issued one relative wrist command per tick. [DexJoCo-X evaluation release](https://github.com/dexjoco-x/DexJoCo-X-public/tree/main/evaluation)

```sh
dexjocox=runs/adroit/benchmarks/dexjocox
"$dexjocox/.venv/bin/python" examples/dexjocox_transfer.py \
  "$dexjocox/upstream" "$dexjoco/dataset/native-actions" "$dexjocox/legacy-transfer.json" \
  --episodes 3
```

The native experiment reads all 2,100 released training trajectories across six tasks and seven hands. The extractor range-reads 374,665,375 bytes of numeric trajectories and contracts from the pinned release, verifies each member against both published manifests, and can verify the local cache offline. The payload includes the original float64 actuator commands. The strict source replay runs the native simulator and compares each recorded pre-action wrist pose and hand joint state on separate MuJoCo data. The local Apple Silicon runtime matches the release's controller math fingerprint. The MuJoCo and NumPy binary digests and the BLAS fingerprint differ from the Linux reference. [Pinned code and evaluator](https://github.com/dexjoco-x/DexJoCo-X-public/tree/63e748c3a1742e59294ed413d5d15f8109eb8b3b), [pinned Training v1 data](https://huggingface.co/datasets/darenrenjian/DexJoCo-X/tree/9ff16cdf7f4f7342fe7bec7ea5654eab942b4980/training_v1)

For Pick Bucket, eight evenly spaced training clips per hand replay under the native physics. Candidates enter the bank if the initial robot state meets the release tolerance, the payload rises before entering the basket, and the native task succeeds. A test selects one candidate by the box and basket poses at reset. All three controls use that motion and identical reset states. Raw replay issues its saved wrist deltas and finger targets. The box-frame controller registers the wrists to the reset box and tracks the transformed trajectory. The two-frame controller blends into the basket frame between the source's measured lift and transport events. It uses the release's two-frame geometric prior and retains the original finger targets. The runtime executes eight commands from each 30-command chunk at 20 Hz with a 2 ms physics step.

Success requires the box to remain inside the basket and every bottom reference to clear 150 mm. Trials also record first box lift, first entry into the basket, and five consecutive ticks with basket-bottom support, hand clearance, and a cleared wrist. Each matched scene has a budget of 80 ticks beyond the chosen source motion, capped at the release limit. This diagnostic uses simulator object poses at reset and runs on the published test seeds. The formal camera-based protocol uses 150 rollouts per hand and task on the reference runtime. [Native execution contract](https://github.com/dexjoco-x/DexJoCo-X-public/tree/63e748c3a1742e59294ed413d5d15f8109eb8b3b/evaluation)

Two saved motions per hand and task yielded 84 source replays. The stock goal fired in 73 trials, including eight that terminated before the saved final tick. The strict replay required the full saved action sequence, the stock task goal, and a maximum recorded-state error of `2e-5`. Twenty-seven trials met all three conditions. The Pick Bucket calibration bank retained 38 of 56 motions after a separate native outcome and phase check.

| Hand | Calibrated motions | Raw | Box frame | Box to basket | RGB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Allegro | 6 | 8/20 | 14/20 | 17/20 | 14/20 |
| Inspire | 8 | 14/20 | 9/20 | 20/20 | 19/20 |
| LEAP | 6 | 15/20 | 9/20 | 20/20 | 19/20 |
| LinkerHand L20 | 7 | 7/20 | 7/20 | 14/20 | 14/20 |
| Sharpa Wave | 4 | 5/20 | 3/20 | 19/20 | 17/20 |
| Wuji | 1 | 2/20 | 3/20 | 13/20 | 9/20 |
| XHand | 6 | 7/20 | 8/20 | 20/20 | 18/20 |
| **Total** | **38** | **58/140** | **53/140** | **123/140** | **110/140** |

The two-frame controller succeeds on 68 scenes where raw replay fails. Raw replay succeeds on three scenes where the two-frame controller fails. The paired gain is 46.4 percentage points, with a 95% bootstrap interval of 36.4 to 56.4 points when resampling the 20 scene seed indices across all hands. Two of the 17 two-frame failures miss the deposit. The other 15 reach stable support and wrist clearance before failing the loaded lift. Median selection and NumPy file loading take 10.7 ms. The median of per-episode chunk inference p99 values is 0.65 ms for two-frame control. Timing excludes simulation and observation time.

The RGB policy estimates the two reset poses from the released front camera,
then uses the published robot state to track the registered motion. It
fits the projected CAD outlines to red image regions and estimates table
height from the back edge. The pose calibration uses 175 published
training resets and is checked on 175 separate training resets. Each
official test scene uses the same evaluation budget as its exact-pose
pair. Median test pose error is 1.74 mm for the box and 1.58 mm for the
basket. The first chunk takes a median 15.8 ms from observation handoff to
command return, with a 47.9 ms 95th percentile. The 13-success net change
from exact poses is a paired loss of 9.3 percentage points. Resampling
the 20 seed indices gives a 95% interval of −17.1 to −0.7 points.

Use the release's replay environment or the local Python 3.11 port. The audit and test runners accept `--resume` with the same report path, episode selection, and numerical environment. Each completed episode is written to the report's `.episodes.jsonl` file.

```sh
dexjocox=runs/adroit/benchmarks/dexjocox
python examples/dexjocox_data.py "$dexjocox/upstream" "$dexjocox/native-data"
dexpy="$dexjocox/.venv/bin/python"
OPENBLAS_NUM_THREADS=1 "$dexpy" examples/dexjocox_native.py \
  "$dexjocox/upstream" "$dexjocox/native-data" "$dexjocox/native-replay-all-84.json"
OPENBLAS_NUM_THREADS=1 "$dexpy" examples/dexjocox_pick_bucket.py fit \
  "$dexjocox/upstream" "$dexjocox/native-data" "$dexjocox/pick-bucket-fit-8.json" --count 8
OPENBLAS_NUM_THREADS=1 "$dexpy" examples/dexjocox_pick_bucket.py test \
  "$dexjocox/upstream" "$dexjocox/native-data" "$dexjocox/pick-bucket-heldout.json" \
  --fit-file "$dexjocox/pick-bucket-fit-8.json" --first 50 --count 20
```

The RGB capture and evaluation require the native MuJoCo renderer.

```sh
export MUJOCO_GL=glfw
"$dexpy" examples/dexjocox_vision.py capture \
  "$dexjocox/upstream" "$dexjocox/native-data" "$dexjocox/rgb-calibration"
"$dexpy" examples/dexjocox_vision.py fit \
  "$dexjocox/rgb-calibration" "$dexjocox/rgb-pose-fit.json"
"$dexpy" examples/dexjocox_rgb_control.py \
  "$dexjocox/upstream" "$dexjocox/native-data" "$dexjocox/pick-bucket-fit-8.json" \
  "$dexjocox/rgb-pose-fit.json" "$dexjocox/pick-bucket-heldout.json" \
  "$dexjocox/pick-bucket-rgb.json" --first 50 --count 20
```

The replayer draws the native model from separate MuJoCo data and verifies the scored goal, event ticks, and command clipping after rendering. The paired Allegro example shows the fixed replay lifting an empty basket and the two-frame controller lifting the loaded basket. The verified trajectories are under `runs/adroit/benchmarks/dexjocox/pick-bucket-allegro-52-{raw,two-frame}`.

```sh
MUJOCO_GL=glfw "$dexpy" examples/dexjocox_video.py \
  "$dexjocox/upstream" "$dexjocox/native-data" "$dexjocox/pick-bucket-fit-8.json" \
  "$dexjocox/pick-bucket-heldout.json" "$dexjocox/pick-bucket-native-video" --index 52
```

### HandsOn Newton recording integrity

The audit reads the first published Newton/Wuji2 shard for peg insertion, moving and clicking a mouse, and cube orientation. It checks the shard digest, named episode roster, array shapes, finite joint targets, and the continuity of robot and object states. In all 150 recordings, the checked post-action state matches the last recorded physics substep and the next pre-action state wherever a following tick exists. The final recorded tick carries both the success and terminal labels. [Pinned Newton/Wuji2 data](https://huggingface.co/datasets/Cyan666/HandsOn-Datasets/tree/0d8bd6a97aa92c3aacf717714285d973470f74d4/newton_wuji2)

| Released task | Episodes | Control transitions | Physics substeps | Median wall-clock rate |
| --- | ---: | ---: | ---: | ---: |
| 09 Peg insertion | 50 | 28,930 | 144,650 | 21.79 Hz |
| 14 Move and click mouse | 50 | 6,932 | 27,728 | 18.27 Hz |
| 19 Orient Rubik's Cube | 50 | 4,177 | 16,708 | 19.27 Hz |

The simulator clock advances by 1/30 s per command. The substep timestamp array repeats the start time for the entire control tick in all three shards. All 39,889 recorded wall intervals exceed the nominal 33.3 ms period, and none of the 150 recordings meet the collector's 25.5–34.5 Hz wall-clock cadence window. These measurements come from the released collector clocks. The official physical replay of these episodes uses the pinned Linux RTX toolchain and applies each recorded substep's joint targets. [HandsOn physical replay guide](https://github.com/TsinghuaC3I/HandsOn/blob/ba2e413a8db4d261257a7b32466cf61e30447d77/docs/newton-wuji2-dataset.md)

Download `newton_wuji2/SHARDS.json` and the three `newton_wuji2/raw/task-XX-part-000.tar` files at the pinned revision. Pass the published tar files directly to the audit. The local reader uses Zarr 2.18.7 and Numcodecs 0.15.1.

```sh
handson=runs/adroit/benchmarks/handson
for task_id in 09 14 19; do
  "$handson/.venv/bin/python" examples/handson_newton_audit.py \
    "$handson/task-$task_id-part-000.tar" "$handson/SHARDS.json" \
    "$handson/task-$task_id-recorded-audit-final.json"
done
```

### BiDex-100 memory and occlusion

The released `Memory/uncover_red_cube` task uses two Franka arms and two Sharpa hands. The controller stores the red cube's position when it is visible. The right index finger presses the button three times, retracting after each native press edge. The grasp controller then aligns the same calibrated thumb-and-middle-finger pinch to the selected cover. The pair compares selecting the cover at the remembered point with always selecting the middle cover. Each policy receives the same initial simulator geometry and button feedback.

| Released layout | Middle cover | Remembered cover |
| --- | ---: | ---: |
| Base, seeds 8201–8220 | 9/20 | 20/20 |
| Baked shift, seeds 8301–8320 | 9/20 | 20/20 |

Every trial registered three presses and lifted a cover at least 50 mm with native hand contact. The table requires both the release's perfect episode score and the contact-supported lift. The baked task variant shifts the cube row an additional 30.1 mm. These are camera-free diagnostic trials with custom seeds. The full official evaluation also applies scene randomization and uses its published episode schedule. [BiDex-100 protocol](https://robbyant-research.github.io/BiDex-100/document.html)

```sh
bidex=runs/adroit/benchmarks/bidex
"$bidex/.venv/bin/python" examples/bidex_memory.py "$bidex/upstream" "$bidex/memory-base.json"
"$bidex/.venv/bin/python" examples/bidex_memory.py \
  "$bidex/upstream" "$bidex/memory-baked-shift.json" --domain baked-shift
"$bidex/.venv/bin/python" examples/dexterity_video.py bidex --root "$bidex/upstream" \
  --report "$bidex/memory-baked-shift.json" --output "$bidex/memory-table-view" --seed 8301 --mode remembered
```

### DexJoCo2 tactile decisions

The offline replay covers all 1,800 public LeRobot demonstrations, 18 tasks, and 1,007,736 time steps at 30 Hz. A hand enters the loaded mode when at least two of its five fingertip force magnitudes are at or above 0.5 N for three ticks. On an incomplete report, the guard computes the fewest and most pads that could be loaded. It switches only when those bounds certify a new mode for three consecutive ticks.

The experiment injects the same disturbances for each method. It adds 0.08 N Gaussian measurement noise, occasional 0.8 N one-tick spikes on two pads, and gaps of four to nine ticks on two to five pads. The recorded reference labels stay fixed. Switches match within 200 ms and must agree on the direction of change. The plot shows a rejected false switch and a real switch that was confirmed after the matching window.

| Input | Ordinary persistence false / missed | Freshness-aware false / missed |
| --- | ---: | ---: |
| Recorded | 13 / 0 | 0 / 0 |
| Added noise and spikes | 598 / 555 | 583 / 555 |
| Added noise, spikes, and outages | 6,382 / 990 | 944 / 1,305 |

The separate 144-test CPU run uses the upstream control, tactile, task, data, and dataset test modules. The checks cover action routing, wrench units, precomputed tactile tables, task contracts, and dataset schemas. The replay experiment evaluates mode recognition on recorded wrenches. Running the native Isaac Sim policy evaluator requires the published Linux RTX environment. [DexJoCo2 release](https://github.com/brave-eai/dexjoco/tree/06d8b59a1a827f259e63d0fb158466f93c8ea808/dexjoco2)

```sh
dexjoco2=runs/adroit/benchmarks/dexjoco2
python examples/dexjoco2_data.py "$dexjoco2/dataset"
python examples/dexjoco2_tactile.py "$dexjoco2/dataset" "$dexjoco2/tactile-phase.json"
python examples/dexjoco2_phase_plot.py "$dexjoco2/dataset" "$dexjoco2/tactile-guard.pdf"
```

Use NumPy and PyArrow for scoring, and Matplotlib for the plot. The fetcher authenticates the pinned release and downloads approximately 635 MB of numeric tables and metadata. It excludes video. The local run used the public mirror via `--hub https://hf-mirror.com` and verified the release digests.

### VTDexManip tactile contact forecasts

The released human glove archives cover 2,032 recordings, 565,328 frames,
five wearers and ten activities. Every frame contains 20 tactile values.
The authors' preprocessor defines contact as a raw signal above 0.2.
Each test recording is scored with models trained on other wearers
performing other activities. The target is contact on each pad eight
frames ahead. An onset window starts in free space and ends in contact.
A release window starts in contact and ends in free space.
[VTDexManip dataset and preprocessing](https://github.com/LQTS/VTDexManipPretraining/tree/595ed0f4ee238b83e61957423431a49fce0b7074) · [Pinned archive mirror](https://huggingface.co/datasets/wuliwuling/VTDexmanip/tree/ca68c6ba2166b10dc6470cc3cb87ab30b2664557)

| Recorded signals | Contact F1 | Onset recall | Release recall | False changes in stable windows |
| --- | ---: | ---: | ---: | ---: |
| Last contact state | 71.51% | 0.00% | 0.00% | 0.00% |
| Raw trend | 70.63% | 8.92% | 27.90% | 1.12% |
| Pooled ridge | 53.02% | 0.05% | 67.17% | 3.31% |
| Contact-conditioned ridge | 70.78% | 0.04% | 6.19% | 0.22% |

Both ridge models use current signal, changes over one, four and eight
frames, contact on the other pads and sample age. Conditioning fits a
separate coefficient vector for each pad in free space and in contact.
The conditioned model lowers false changes to 0.22% and catches fewer
release windows than the pooled fit. Six-frame synthetic outages on
individual pads raise its false-change rate to 0.44%, with 7.94% release
recall. These are forecasts from the human tactile stream. The official
robot policy benchmark runs six tasks in Isaac Gym.
[VTDexManip benchmark](https://github.com/LQTS/VTDexManip)

```sh
b=runs/adroit/benchmarks/vtdexmanip
release=ca68c6ba2166b10dc6470cc3cb87ab30b2664557
mkdir -p "$b"
for archive in info.tar.gz tactile.tar.gz; do
  curl -fLS "https://huggingface.co/datasets/wuliwuling/VTDexmanip/resolve/$release/$archive" \
    -o "$b/$archive"
done
OPENBLAS_NUM_THREADS=1 .venv/bin/python examples/vtdexmanip_tactile.py \
  "$b" "$b/contact-forecast-reproduction.json"
```

The loader verifies both archive digests and reads the JSON member for
each recording. Dataset credit goes to Qingtao Liu and coauthors. The
data license is [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

### LabDex skill composition

Use the atomic clips for placing a flask and activating its heater to forecast commands in recorded two-skill episodes. Two cohorts have 48 compositional episodes each, with disjoint identifiers and zero shared nonconstant action windows of 10 ticks. Before fitting each library, the script compares the action streams and excludes source clips that repeat a test window. In the first cohort, 48 of 96 candidate atomic clips appear in their entirety inside the test trajectories. In the fresh cohort, 27 do.

All methods receive recorded arm and hand states at each query and predict the operator's command 250 ms ahead. On the fresh cohort, constant-velocity extrapolation gives median errors of 0.0114 rad for the arm and 0.0561 rad for the fingers. Pooled relative retrieval gives 0.0416 and 0.0704 rad. Phase-specific relative retrieval gives 0.0553 and 0.1275 rad. These are trajectory forecasts from the released data. The LabDex project currently lists its simulator code as forthcoming. [LabDex project](https://zhipeng-tang.github.io/LabDex/)

```sh
labdex=runs/adroit/benchmarks/labdex
python examples/labdex_compose.py fetch "$labdex/data"
python examples/labdex_compose.py score "$labdex/data" "$labdex/compose-audit.json"
python examples/labdex_compose.py fetch "$labdex/data" --fresh-test
python examples/labdex_compose.py score "$labdex/data" "$labdex/compose-fresh.json" --fresh-test
```

The script requires NumPy, SciPy and PyArrow. It stores the exact source and test episode lists, checksums, and repeated action ranges. The local runs used `--hub https://hf-mirror.com` for the pinned public files.

### HandEdit preview controls

The unchanged-input baseline uses 18 published samples per track, covering 14 Hand targets and 11 Hand-Arm targets in the preview metadata. It uses the upstream image and mask resizing rules and scores against the harmonized references. Median full-image SSIM is 0.956 for Hand and 0.915 for Hand-Arm. The edit masks occupy 6.0% and 15.0% of the frame by median area, and contain 99.74% and 99.98% of the squared pixel difference. This tests how much a whole-image score can hide a local edit. [HandEdit release](https://github.com/HandEdit/HandEdit)

```sh
handedit=runs/adroit/benchmarks/handedit
"$handedit/.venv/bin/python" examples/handedit_baseline.py fetch "$handedit/preview-data"
"$handedit/.venv/bin/python" examples/handedit_baseline.py score \
  "$handedit/preview-data" "$handedit/upstream" "$handedit/preview-baseline.json"
```

### Benchmark coverage

| Benchmark | Current local evidence or prerequisite | Release |
| --- | --- | --- |
| PoMDAR | All 17 MuJoCo fixtures commissioned with the published ORCA model. Six grasp fixtures have seeded placement scores. | [PoMDAR](https://srl-ethz.github.io/POMDAR/) |
| DexJoCo | All 11 MuJoCo tasks pass native commissioning and have matched policy trials under reset-state access. | [DexJoCo](https://github.com/brave-eai/dexjoco) |
| DexJoCo-X | All 42 cells pass the native action check. The audited training replays meet the full state-and-goal criterion on 27 of 84 episodes on macOS. The Pick Bucket diagnostic includes 420 native trials across seven hands and 20 published test seeds. | [DexJoCo-X](https://github.com/dexjoco-x/DexJoCo-X-public) |
| BiDex-100 | The Memory task has 80 paired camera-free native policy trials with successful button presses and cover lifts. The full 106-task policy suite requires more assets and official domains. | [BiDex-100 protocol](https://robbyant-research.github.io/BiDex-100/document.html) |
| DexBench | Official Isaac Lab Arena/Newton runs require an NVIDIA GPU with RT cores or the upstream hosted runner. | [DexBench](https://github.com/RLWRLD/DexBench) |
| DexArt | Official SAPIEN environment and articulated object packs. Use the upstream held-out instance split. | [DexArt](https://github.com/szlww/dexart) |
| HandsOn | The offline Newton/Wuji2 audit covers 150 episodes, three tasks, and 189,086 recorded substeps. Native replay uses the released Linux RTX toolchain. | [HandsOn](https://github.com/TsinghuaC3I/HandsOn) |
| LabDex | Two 48-episode composition cohorts have offline 250 ms command forecasts and source-overlap audits. Official simulator code is forthcoming. | [LabDex](https://zhipeng-tang.github.io/LabDex/) |
| DexJoCo2 | 144 upstream CPU tests passed. Offline tactile phase evaluation covers the 18-task numeric release. The native Isaac Sim policy run remains open. | [DexJoCo2](https://dexjoco.github.io/) |
| VTDexManip | Offline contact forecasting covers all 2,032 recorded tactile sequences, with subject and activity holdouts. Native robot policy evaluation requires the Isaac Gym and CUDA setup. | [Evaluator](https://github.com/LQTS/VTDexManip) · [Data and preprocessing](https://github.com/LQTS/VTDexManipPretraining) |
| HandEdit | Twelve published offline evaluator tests passed, and 36 test-preview image pairs have unchanged-input scores. The complete editor benchmark uses a separate protocol. | [HandEdit](https://github.com/HandEdit/HandEdit) |
| DexH2R | Human-to-robot handover with a separate data and evaluation protocol. | [DexH2R](https://dexh2r.github.io/) |

Native smoke tests for DexJoCo and BiDex-100 launch separately from `examples/dexterity_smoke.py` using the corresponding release environment.

## Build the manuscript

The anonymous LaTeX manuscript and its native renders are under [paper](../paper/main.tex). Run this from the repository root with a local TeX installation.

```sh
mkdir -p runs/adroit/paper
cd paper
pdflatex -halt-on-error -output-directory=../runs/adroit/paper -jobname=adroit-dexterity main.tex
pdflatex -halt-on-error -output-directory=../runs/adroit/paper -jobname=adroit-dexterity main.tex
```

The source package contains the TeX entry point and every figure it includes. The manuscript reports measured experiments and identifies outstanding policy evaluations. [arXiv TeX submission guide](https://info.arxiv.org/help/submit_tex.html)
