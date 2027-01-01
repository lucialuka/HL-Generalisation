# Contact-rich physics results

The initial study ran 360 episodes across three tasks, two perturbation profiles, three fitted controllers and 20 matched seeds. The revision study evaluated four controllers on 30 new seeds. It scored 480 nominal and compound episodes at a 1 ms physics step and 240 compound episodes at 0.5 ms. The rigid-body results below use a substep contact audit. Tests ran on Apple Silicon with MuJoCo 4.2.0.

The pen rows refer to the earlier benchtop spin-and-catch fixture. The full hand experiments follow the official [ADROIT protocol](adroit.md).

## Compound disturbances

| Task | Fixed | Feedback | Original hybrid | Revised hybrid | Median controller p99 | Median physics p99 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sheet threading, initial study | 0/20 | 0/20 | 20/20 | — | 2.3 µs | 2.84 ms |
| Aerial recovery, 1 ms | 14/30 | 23/30 | 22/30 | 29/30 | 41.1 µs | 52.4 µs |
| Aerial recovery, 0.5 ms | 14/30 | 23/30 | 22/30 | 29/30 | 41.3 µs | 94.5 µs |
| Pen spin, 1 ms | 11/30 | 26/30 | 18/30 | 27/30 | 17.8 µs | 40.5 µs |
| Pen spin, 0.5 ms | 14/30 | 27/30 | 19/30 | 27/30 | 17.6 µs | 75.2 µs |

Each timing column reports the median of the per-episode p99 values for the rightmost hybrid controller available in that row. Physics timing includes every engine substep within a controller tick. The 100 Hz shell controller completed all 20 compound episodes within trial limits. The initial nominal fixed shell controller had two ticks longer than its 10 ms budget. None of the audited revision episodes missed the rigid controllers' 5 ms aerial or 4 ms pen budget on this host.

Ground-fixed foot targets caused the original aerial controller to lose a steady support polygon when yaw changed. Keeping the stance aligned with body yaw and settling into joint stance after impact produced seven additional successes on the 30 matched compound seeds. All seven differing outcomes favored the revision. Its sole miss involved a non-foot strike, visible at both timesteps. Initialization supplied the lift and spin momentum for those episodes. An exploratory 120-configuration motor-only launch sweep generated jumps from the ground and landed at up to roughly 40° of rotation on its best attempt. Full self-powered takeoff and somersault remain unverified with this plant.

The reach-aware pen controller won nine compound trials that the original hybrid missed at 1 ms. The comparison with the strongest feedback controller differed on three seeds, with two favoring the reach-aware method. At 0.5 ms both passed 27/30. All three remaining misses for the revised controller involved losing the pen after asymmetric contact. The high-rate audit recovered one success at 1 ms where two brief loaded finger contacts fell between controller samples. The audit replay kept the native phase sequence and final physical state.

## Numerical checks and latency

Calling the engine once per native substep or batching the same held commands produced identical saved positions, velocities and commands in nine checks. Halving the shell timestep and refining from 55 to 105 vertices preserved the outcome and clearance time to the controller's sampling resolution in three independent compound checks. Peak edge stretch differed by up to 3.6 percentage points. This mesh comparison supports the task score and gives a measured sensitivity for deformation estimates.

The pen's reach calculation uses the symmetry of the two opposed finger bases to avoid constructing two arrays of distances every tick. The revised arithmetic preserved saved positions, actions and phase transitions in eight reference runs. The measured median controller p99 for the revised pen went from 21.7 µs in the first frozen study at 1 ms to 17.8 µs with the new calculation in the audited study. Physics timing was about 40 µs in both.

The shell was the largest compute cost. A 28-iteration CG solve at relative tolerance `1e-7` lowered median physics p99 from 2.85 ms to 2.36 ms on 20 confirmation seeds. Both settings completed all 20 episodes. In a second 20-seed check, the 34-iteration profile also completed every episode and reached 2.62 ms. Its maximum penetration difference from the reference was 3.0 mm, above the 1.5 mm equivalence tolerance. The reference remains the qualified shell solver. The reports retain the errors and warning counts for every tested configuration.

All reported transfer uses modeled variation and ideal simulator measurements. The data define reproducible tests of physical mechanisms and timing on a single host. [Setup, scoring and reproduction](physics.md)
