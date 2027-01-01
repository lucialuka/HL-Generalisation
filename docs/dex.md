# ADROIT hand: plant, measurement, and the pen-spin limit

This note records what has been measured on the unmodified `AdroitHandPen-v2` scene. It is not a claim that continuous pen spinning has been achieved.

## The plant

The scene is the Farama Gymnasium-Robotics 1.4.3 ADROIT Pen environment, simulated in MuJoCo 4.2.0. The compiled model has 30 configuration coordinates, 24 hand actuators, 44 limit tendons, and 21 touch sensors. Every hand actuator is an affine position servo: the joint torque is the position gain times the difference between the commanded target and the joint angle. The audit is in `results/dex/hand-audit.json`.

The pen is a 0.182 kg body. Its contacts use a four-dimensional friction model with sliding friction 1.0 and torsional friction 0.5. The official solver runs Euler integration at 2 ms with 20 no-slip iterations.

## Engine checks

`src/hl_lab/dex/verify.py` compares the engine with closed-form references: free fall, projectile range, pendulum period, contact restitution, sliding distance, the incline friction threshold, collision momentum, energy drift, timestep convergence, and repeated-rollout determinism. All 12 checks passed. The report is `results/dex/engine.json`.

Two integrator facts matter for later results. Runge-Kutta holds pendulum energy to about \(2 \times 10^{-9}\) relative over 10 s. The first-order integrator used by the official ADROIT scene drifts by about \(2 \times 10^{-3}\) over the same interval.

## What counts as a spin

`src/hl_lab/dex/measure.py` scores a trial only while the pen stays in the palm plane, stays inside the hand, moves slowly, keeps the wrist quiet, and remains in hand contact. It reports net turns, directedness, and the airborne fraction. Rocking, throwing, and wrist slewing are rejected.

Under that protocol, the repository's published open-loop pen-spin bank is ballistic on all 10 stored motions. None is a sustained spin. The report is `results/dex/published-spin-bank.json`.

## Why the pen locks

With the pen resting on the palm, an external yaw torque of 0.5 N·m produces no retained rotation. A fingertip drag produces about 0.008 N·m of yaw torque. Setting the no-slip iteration count to zero does not unlock the pen, so the lock is frictional rather than a solver artifact of that option.

A side-supported grasp can change the heading by a few degrees while the hand still holds the pen. On the current cradle the largest retained single stroke was 10.1 degrees. Repeating the smaller strokes for 60 cycles left the net heading below 0.02 turns. The record is `results/dex/heading-stroke-search.json`. The shooting controller, scored on seed 0, did not sustain that heading change: `results/dex/mpc-seed0.json` records an oscillation of −0.082 turns. After the pen settles flat onto the palm, yaw is locked again.

## Rotation about the pen shaft

Heading and shaft rotation are different motions. The clip geom `cli` is fixed to the barrel, so its orientation measures roll about the pen's own axis. In the pad cradle, an external shaft torque of 0.012 N·m rolled the retained pen through about 140 degrees before the barrel migrated onto the palm and the roll stopped. A little-finger gait that strokes, partially unloads, and returns produced continuous shaft rotation without that migration.

On the nominal reset the gait completed −2.030 shaft turns in 80.2 s and then held the pen. The retained interval stayed inside 58.7 mm of the palm origin, below 6.8 degrees of tilt, with hand contact on every sample and a peak wrist speed of 0.032 rad/s. Directedness was 0.91. The return and reseat are 0.07 s; a 0.10 s return left the pad loaded long enough to drag the clip backward and cut directedness to 0.66. The replay is `results/dex/shaft-roll-replay.mp4`, and the audit is `results/dex/shaft-roll-replay.json`.

The same gait was repeated after six 1 mm pen shifts applied before the cradle. All six finished at or beyond two retained turns, with directedness between 0.83 and 0.91. An earlier stroke of 0.12 had dropped the two shifts along the palm's second tangent after the pen was left on one pad. The current stroke is 0.06 and the unload is 0.16. The shift results are in `results/dex/shaft-roll-perturbations.json`.

This is rotation about the shaft. On the same nominal trial the strict heading audit returned −0.009 turns, with directedness 0.021. The heading did not spin. This is not the end-over-end heading change used by the Unitree Dex5s clips, and it is not a claim that the published ballistic bank is a spin.

The low-level command can also be written as a task-space impedance and inverted through the native position servo, \(u_i = q_i + \tau_i / k_i\). On the reset posture, an 8 mm index-tip step reduced the tracking error from 8.00 mm to 2.48 mm in 0.8 s, with an RMS error of 3.29 mm. The stall rule that deepens the little-finger unload lives in `src/hl_lab/dex/heuristic.py`. It did not fire on the six successful roll trials.

## Reproduce

```sh
PYTHONPATH=src .venv/bin/python -m pytest tests/test_dex_measure.py tests/test_dex_plant.py tests/test_dex_roll.py tests/test_dex_control.py -q
PYTHONPATH=src .venv/bin/python -c "from hl_lab.dex.verify import run_all; print(run_all().to_dict()['passed'])"
PYTHONPATH=src .venv/bin/python -c "from hl_lab.dex.hand_audit import audit_hand; print(audit_hand()['passed'])"
PYTHONPATH=src .venv/bin/python examples/dex_roll_eval.py --output runs/dex/roll
PYTHONPATH=src .venv/bin/python examples/dex_roll_video.py --output runs/dex/roll/replay
```
