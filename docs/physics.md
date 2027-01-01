# Contact-rich 3-D experiments

The 3-D lab tests whether feedback that changes the controller's structure can improve hard contact tasks after ordinary gain and timing parameters have been tuned. MuJoCo 4.2.0 advances all physical state. Each controller writes bounded actuator commands at its configured sample period. The simulator supplies ideal position, velocity, orientation and contact measurements. Those measurement assumptions are part of the experiment. [Results](physics-results.md), [MuJoCo simulation pipeline](https://mujoco.readthedocs.io/en/4.2.0/programming/simulation.html), [MJCF reference](https://mujoco.readthedocs.io/en/4.2.0/XMLreference.html)

## Models and criteria

| Task | Plant and actions | Scored outcome |
| --- | --- | --- |
| Elastic sheet threading | A 390 × 180 mm shell with 55 vertices, 80 triangles and five vertices held along its leading edge. Bending, stretching, gravity, friction and shell self-contact act concurrently. A three-axis force-limited carriage pulls past an offset lip, guides, roller and overhead clearance. | The whole trailing edge clears the finish, the carriage completes its travel, and measured peak edge stretch stays below 20%. Clearance persists for 120 ms. |
| Quadruped aerial recovery | An original twelve-motor quadruped with a free floating chassis, joint limits, collision bodies and four rubber foot models. A release gives the chassis vertical and angular momentum. The motors can move the legs during flight and push through feet after touchdown. | The chassis inverts during free flight, foot touchdown is within 38° of a full rotation, every ground strike uses a foot, and the chassis settles on at least three feet for 240 ms. |
| Benchtop pen spin and catch | A free capsule-shaped pen rests between opposed center pads. Four articulated paddles apply tangential loads. Separate grooved jaws catch the pen near the requested orientation. | The pen makes one transverse turn, finishes within the allowed angular window, and holds quiet between opposing catch pads for 120 ms. A paddle contacts the pen and the pen stays in the workspace. |

The shell uses MuJoCo's discrete integrator with a sparse conjugate-gradient solve. It uses full 3-D vertex coordinates and a two-dimensional elasticity model with both bending and stretching. The rigid scenes use the implicit-fast integrator with an elliptic friction cone and Newton contact solves. Each uses a 1 ms physics step by default. The rigid body masses, actuator bounds and contact parameters describe modeled fixtures. [Flex discretization](https://mujoco.readthedocs.io/en/4.2.0/XMLreference.html#body-flexcomp), [contact model](https://mujoco.readthedocs.io/en/4.2.0/computation/index.html#contact)

The acrobatics experiment measures midair reconfiguration and dynamic recovery from an externally initialized release. In-air rotation comes from release angular momentum and joint-mediated redistribution of inertia. The pen turn is end over end across the shaft axis. Its translation and rotation remain free and the spin score comes from unwrapped measured orientation. The contact-and-release framing follows a class of precision in-hand manipulation benchmarks. [Charlesworth and Montana, ICML 2021](https://proceedings.mlr.press/v139/charlesworth21a.html), [SWIFT physical pen spinning study](https://arxiv.org/abs/2411.12734)

The earlier pen results measure the benchtop fixture. The full anthropomorphic model and its benchmark protocol are documented separately. [ADROIT commissioning](adroit.md)

## Compare controllers fairly

`fixed` uses task-specific prescribed reference schedules. `gain` keeps the nominal mechanisms and adds observed-state feedback. `hybrid` can also change the active mechanism during a run. It can unload a stalled pull and change clearance, allocate ground forces across feet in contact, or switch which fingers spin the pen and when to release into a coast. A pen catch uses measured angle and angular speed in the feedback modes.

The design loop uses contact traces to identify physical failure modes and change reviewed control primitives. A bounded parameter search fits each baseline as well as the hybrid configurations. It uses nominal conditions and one family of disturbance at a time. An independent gate seed set checks that success counts in each family do not degrade from that mode's default recipe. The archive records the candidates and the selected parameters before the held-out study.

The paired test varies multiple plant properties at once. Cloth changes elasticity, friction, lip height, offset and overhead clearance. Aerial releases combine altered ballistic flight, attitude, momentum and ground friction. Pen trials combine mass, length, surface friction and starting pose. The test randomizes these values reproducibly, evaluates all modes on the same seed, and counterbalances mode order. Development included exploratory compound runs with different seeds before the formal freeze.

## Refine from failures

The original aerial controller placed feet in the global horizontal frame. The revised controller turns the nominal stance with the chassis's measured yaw, adds yaw-rate damping to the contact forces, and transitions to a stable joint stance after the impact. This preserves the four-leg footprint under a rotated release.

The first pen controller selected the finger pair with the best directional alignment. The revised policy checks the actual distance from both finger bases to their approach targets behind the pen. It extends the pads together when both paths are ready and increases grip as measured lateral slip develops. Symmetric bases make the worse of the two reach distances cheap to evaluate. For the pen center `c` and the approach target relative to one base `d`, the common term drops out when ranking `max(||c+d||², ||c-d||²)`.

The revision gate checks both timesteps using fresh validation seeds. The subsequent comparison includes the original hybrid, fixed and feedback baselines alongside the revised hybrid. The rigid contact audit replays each scored trajectory and checks contact at each physics substep. It confirms identical final state and controller phases with the native timed path. A positive normal force on a fingertip counts as evidence of a pass.

## Run and inspect

```sh
uv run --no-editable --extra physics hl physics train --jobs 4
uv run --no-editable --extra physics hl physics benchmark --nominal
uv run --no-editable --extra physics hl physics verify
```

`train` saves the frozen archive and regression receipts in `runs/physics/training`. `benchmark` saves individual trials, misses, physical failure indicators and grouped timing in `runs/physics/study`. `verify` runs identical held commands through both the batched C step path and individual Python calls. It also reruns the hybrid controller at half the nominal timestep and increases the shell to 105 vertices and 168 triangles. Inspect agreement in the physical outcomes alongside step-level equivalence.

```sh
uv run --no-editable --extra physics hl physics revise --jobs 4
uv run --no-editable --extra physics hl physics benchmark --tasks acrobat pen --seeds {8201..8230} \
  --nominal --audit --archive runs/physics/revision/recipes.json \
  --reference runs/physics/training/recipes.json --output runs/physics/revision/audited
uv run --no-editable --extra physics hl physics latency --output runs/physics/latency/tolerance
uv run --no-editable --extra physics hl physics latency --seeds {8301..8320} \
  --confirm runs/physics/latency/tolerance/latency.json --output runs/physics/latency/confirmation
```

Repeat the rigid benchmark with `--fine` and a separate output directory for the timestep comparison. The shell timing study holds the mesh, controller and plant fixed while varying the solver, iteration limit and tolerance. It checks warnings, clearance time, peak stretch and contact penetration before qualifying a configuration. Apply a qualified configuration explicitly with `--solver-profile PATH` on `physics run cloth` or `physics live cloth`.

```sh
uv run --no-editable --extra physics hl physics run cloth --profile compound --seed 8101 \
  --archive runs/physics/training/recipes.json --output runs/physics/demo-cloth
uv run --no-editable --extra physics hl physics render runs/physics/demo-cloth --contacts
```

The replay directory contains the exact MJCF, timed trajectory, outcome, phase transitions, a still and an optional silent MP4. Rendering requires a supported graphics context. The video export uses FFmpeg and can be skipped with `--still`. Open the XML in MuJoCo Studio to inspect geometry and joint or contact axes. [MuJoCo Studio native viewer](https://mujoco.readthedocs.io/en/4.2.0/studio/native_viewers.html)

```sh
uv run --no-editable --extra physics hl physics live acrobat --port 8780 \
  --archive runs/physics/training/recipes.json
```

Open [the local viewer](http://127.0.0.1:8780) and start a paced episode. Use a development seed and a calibration profile to watch configuration checks, or use a held-out seed for a test episode. The viewer uses the same scene and controller while rendering at its own frame cadence. Benchmark timings cover the controller, physics integrator, and post-step measurements. Rendering, replay writes and wall-clock pacing sit outside those timing boundaries.
