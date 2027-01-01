# Results

These results cover paired deterministic simulator trials, live CPU thermal control, and two published hydraulic experiments. Wall-clock timings are observations from this Mac on CPython 3.12 and NumPy 2.6. The raw study outputs remain under `runs/`.

## Held-out simulator trials

The main study ran nine conditions, six controllers and 20 seeds per condition. The default controller selected the correct structure on its first commit in all 20 RC and all 20 tank compound trials. No trial in the main study crossed the soft state envelope, tripped the interlock or exceeded a 20 ms offline cycle.

| Phase intervention | Fixed PI post-event MAE | Parameter only | Whole episodes | Composed | Composed median detection | Composed one shot |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RC coupling and delay | 0.0362 | 0.0444 | 0.0444 | 0.0220 | 1.66 s | 20/20 |
| Tank coupling and delay | 0.0482 | 0.0645 | 0.0645 | 0.0334 | 1.66 s | 20/20 |
| RC delay and return | 0.0264 | 0.0298 | 0.0274 | 0.0274 | 1.55 s | 20/20 |

MAE is in normalized state units. The 95% Wilson interval on 20/20 is about 84–100%. Structure switching without an archive had almost identical compound performance. On these simulations the transferable structure grammar accounts for most of the win. The archived priors add little measurable accuracy at the default excitation.

Weak phase evidence is not a tracking failure by itself. Fixed PI and adaptation tracked tank drift within 0.0002 MAE of each other. Fixed PI had lower MAE after a tank impulse and across the reversible delay episode. Under low excitation, the controller correctly kept its original structure while the evaluator’s injected delay remained undetected. After complete loss of input authority, adaptation entered guarded control. It could no longer track the moving reference.

The agent proposal added second-neighbor exchange after inspecting one development trace. It passed six fresh trials per development condition. With a larger, unseen eight-node plant and simultaneous delay, the composed controller went from 0/20 to 20/20 one-shot successes with the release. Its post-event MAE fell from 0.0396 before the release to 0.0205. The fixed PI reference was 0.0328. This measures reuse of a developmental mechanism in a new combination.

The proposal receipt recorded 915 s from creating the development request to submitting the proposal and about 4.9 s from submission to the regression verdict. The first interval includes analysis and tool use. It measures the authoring workflow in this run. The deployed loop can use the reviewed mechanism as soon as its local evidence qualifies.

## Where switching pays off

Each point in the coupling sweep used ten paired seeds. At 10% of nominal exchange, neither simulator produced a structural commit and tracking stayed close to fixed PI. At 20%, the framework detected a link in all runs. It met the one-shot timing criterion in 5/10 RC and 9/10 tank trials. The RC tracking change at this point was near zero. At 55% and above, both systems met the one-shot criterion in all ten trials at each setting and tracked better than fixed PI.

A diagnosis can be statistically credible while the performance value of switching is small. The threshold therefore needs to be calibrated for the plant’s error tolerance and the cost of changing controllers.

## Availability and scale

The availability sweep delays installation of an already identified structure while the current loop keeps controlling. At 0–0.5 s of added delay, both compound scenarios met the one-shot criterion in all ten trials per setting. At 1 s, both fell to 0/10, despite eventually identifying every shift. This is a controlled sensitivity experiment. It estimates the cost of waiting after diagnosis under these scenarios.

The scale run uses a fixed-degree graph and one seed per size. The controller p99 measures command calculation. The cycle p99 includes the offline simulator and synchronous estimation work.

| Channels | Command p99 | Identification p99 | Cycle p99 |
| ---: | ---: | ---: | ---: |
| 4 | 0.181 ms | 0.743 ms | 0.897 ms |
| 16 | 0.180 ms | 0.818 ms | 0.994 ms |
| 64 | 0.193 ms | 1.269 ms | 1.454 ms |
| 256 | 0.205 ms | 4.081 ms | 3.260 ms |
| 512 | 0.225 ms | 5.512 ms | 5.687 ms |

The slowest 512-channel offline cycle was 5.94 ms. These observations characterize this implementation and workload. A real-time guarantee requires deadline measurement on the deployment host and transport.

In the shared-supply simulation, two RC modules and one tank module share an aggregate actuator duty budget. Reusing allocated commands in each module’s estimator yielded first-commit success in 10/10 affected RC modules and 10/10 affected tank modules. Using requested commands in their place yielded 5/10 and 8/10. Neither method falsely switched the impulse-only RC module. The shared supply clipped commands on a mean of 86 ticks in the composed runs.

## Recorded physical tanks

Workneh and Raptis published measured pressure, pump duty and leak-flow pulses from a three-tank laboratory fixture. I calibrated the hydraulic terms on its two single-leak runs, then replayed the third run with a previously unseen two-leak sequence. Detector decisions used the logged pressure and pump history. The pulse counters supplied evaluation timing only. The first nonzero cumulative pulses appeared at 64 and 121 seconds in the held-out record. [Paper](https://doi.org/10.1002/adc2.70011), [pinned recording files](https://github.com/iraptis/Liquid-Level-Control-System-Fault-Diagnosis-Data/tree/57557ea940bdc379fc0a5052a04c91ce1c9f86cd)

| Replay method | Causal one-step MAE | First correct selections | Incorrect commits |
| --- | ---: | ---: | ---: |
| Parameter only | 2.17 mm | 0/2 | 0 |
| Whole single-leak episodes | 2.05 mm | 0/2 | 1 |
| Switching with locally fitted leak rates | 1.98 mm | 0/2 | 1 |
| Composed single-leak experience | 2.01 mm | 0/2 | 1 |
| Exploratory measured inflow and volume balance | 1.97 mm | 1/2 | 0 |
| Exploratory local balances | 1.85 mm | 2/2 | 0 |

The composed model selected tank 1 at 154 s, after both leaks were present, and selected both tanks at 202 s. The original composed replay missed both first-selection targets. The small one-step prediction errors show why good short-horizon fit alone is weak evidence about the correct physical fault mode. These are descriptive results from one held-out recording. The pumps followed the original experiment during replay. The read-only dashboard can compare measured and predicted heights and mark intervention and diagnosis times.

The exploratory volume-balance variant selected tank 1 at 70 s, six seconds after its flow-meter onset. It missed the tank 2 leak. This variant used the original calibration runs and was designed after inspecting the first held-out result. Its physical result therefore needs a new confirmation set.

Local balances selected tank 1 at 66 s and added tank 2 at 123 s, two seconds after each independent flow-meter onset. They fit exchange and outlet terms on the two single-leak records. In the middle tank balance, pump delivery affects the residual through measured neighbor levels and exchange. The combined run had already been inspected while developing earlier methods, so these timing figures are exploratory.

## Live thermal control

A bounded CPU workload acted on the physical Mac while the controller tracked measured die temperature. The compound intervention introduced a four-second actuator delay and a 35% duty derating together. Calibration covered each intervention individually. All 13 test trials finished. Across 1,560 active feedback ticks, control calculation p99 was 0.89 ms and each trial's telemetry interval p99 was at most 0.517 s. There were zero sample overruns beyond 0.75 s.

| Protocol | Controller | Timely first commits | Incorrect commits | Mean post-intervention error |
| --- | --- | ---: | ---: | ---: |
| Original compound | Fixed PI | 0/2 | 0 | 1.623 °C |
| Original compound | Parameter only | 0/2 | 0 | 0.746 °C |
| Original compound | Temperature-only switching | 0/2 | 1 | 0.661 °C |
| Original compound | Composed power prediction | 1/2 | 2 | 0.790 °C |
| Fresh compound | Parameter only | 0/2 | 0 | 0.430 °C |
| Fresh compound | Centered power evidence | 1/2 | 0 | 0.958 °C |
| Gain-only control | Centered power evidence | — | 0 | 0.434 °C |

Centered power evidence selected the correct delay first in both fresh compound trials, in 8.0 s and 15.0 s. One met the 12 s criterion. The gain-only run retained the original delay model. Parameter-only control tracked better on both fresh paired trials. Starting temperatures varied across runs, and these tracking differences describe this machine and workload. The result motivates measuring the value of installing a controller separately from detecting its structural hypothesis.

In a separate delay-only inference demonstration, the first attempt stopped at the configured 68 °C interlock. The repeat identified the four-second delay in 9.0 s and finished all 100 samples with zero overruns or incorrect commits. The inference view showed the deployed controller's decision while hiding the test labels.

The USB RC fixture has a compiled Uno R3 firmware build and a verified emulated serial path. Its closed-loop trials require a connected fixture and remain pending. The live thermal plant supplied the closed-loop physical measurements in this study.

## Independent four-component hydraulic transfer

The ZeMA recordings provide 144 measured operating settings with distinct cooler, valve, pump, and accumulator grades. Only stable cycles enter this comparison. The calibration uses 11 isolated settings in the first arm and 48 isolated or paired settings in the second. Held-out evaluation uses the first stable cycle at each unseen setting. [ZeMA recordings](https://doi.org/10.5281/zenodo.1323611)

| Calibration and method | Unseen settings | Exact setting at 16 s | Correct active set at 16 s |
| --- | ---: | ---: | ---: |
| Single mechanisms, independent | 133 | 26/133 | 68/133 |
| Single mechanisms, additive | 133 | 60/133 | 76/133 |
| Up to two mechanisms, independent | 96 | 30/96 | 61/96 |
| Up to two mechanisms, additive | 96 | 48/96 | 66/96 |
| Up to two mechanisms, pair-corrected | 96 | 52/96 | 87/96 |

The phase-first gate waited for sufficient calibrated separation to commit an active set, then updated severity inside it. With pair calibration, it committed in 70/96 unseen settings, correctly identified the active set in 62/70 commits, and correctly identified all four final severity grades in 40/70. Median commit was 16 s into the recorded cycle. A nearest-whole-setting baseline can only return a setting already present in the archive. The independent factor predictor can compose new settings and provides the stronger baseline shown above.
