# Experiment design

## Research question

Weng’s Heuristic Learning treats code, replay, and regression checks as the object a coding agent improves. His examples include modular controllers that combine posture, contact, and short-horizon planning. This lab asks when that editing loop can run at engineering timescales while a deployed controller reacts at sensor timescales. The follow-up’s distinction between archived measurements, rerunning a fixed policy, and fitting it again motivates keeping calibration and held-out evaluation separate. [Learning Beyond Gradients](https://trinkle23897.github.io/learning-beyond-gradients/), [first experiment artifacts](https://github.com/Trinkle23897/learning-beyond-gradients), [follow-up reproducibility notes](https://github.com/Trinkle23897/beating-neural-nets/blob/main/REPRODUCE.md)

A useful threshold needs to distinguish a change in coefficient values from a change in the dependency graph or the causal input timing. We test three hypotheses.

1. Given safe excitation, estimating existing coefficients handles load and gain drift at lower cost than searching for new structure.
2. A challenger should predict future measurements better than a **refitted incumbent** in two disjoint validation blocks before a structural change is activated.
3. Reusing plant, link, and input-delay mechanisms makes some new combinations solvable on the first intervention. Arbitrary out-of-family dynamics remain an open problem. The quiet trial tests the limit directly by removing most of the information needed to identify an input delay.

The identification and tuning loop follows the indirect self-tuning control tradition. The portfolio, dwell, and update logic are a concrete instance of switching and tuning. [Åström and Wittenmark, On Self-Tuning Regulators](https://doi.org/10.1016/0005-1098(73)90073-3), [Narendra and Balakrishnan, Adaptive Control Using Multiple Models](https://onlinelibrary.wiley.com/doi/abs/10.1002/acs.740)

## Plant equations

Each state is a normalized node voltage or reservoir height. The estimator sees only sampled states and transmitted commands. The plant law and channel order are known engineering metadata. Delay, coupling, and coefficients are hidden from deployable controllers.

For node \(i\),

```text
dyᵢ/dt = bᵢ uᵢ(t − τ) − aᵢ f(yᵢ) + cᵢ [g(yᵢ₋ₘ − yᵢ) + g(yᵢ₊ₘ − yᵢ)]/2
```

The RC model uses \(f(y)=y\) and \(g(z)=z\). The tank model uses \(f(y)=\sqrt{\max(0,y)}\) for orifice discharge and \(g(z)=\operatorname{sgn}(z)\sqrt{|z|}\) for bidirectional flow. Indexing wraps through the known ring ordering. The local exchange term is absent at offset zero. Positive gains and passive exchange make these controlled processes suitable for studying the update mechanism. They cover transport delay, topology, and nonlinear flow with low-dimensional local models.

The simulator holds each input for 20 ms and integrates with two explicit midpoint substeps. It clips the normalized domain at 0 and 1, and adds seeded observation noise at the sensor boundary. The simulator itself sets the known event time with small seeded jitter. Candidate identification and control lack access to its state before sensor noise and to the event schedule. The feasible laboratory envelope is narrower than the simulator’s domain.

## Controller and supervisor

| Layer | Implementation |
| --- | --- |
| Control structure | Discrete signature for the passive law, input delay, and exchange offset. The signature selects which terms to estimate, whether feedforward cancels exchange at the reference, and how far the controller predicts through pending commands. |
| Parameters | Projected per-channel loss, input gain, and exchange coefficients. Time-weighted ridge least squares estimates the rates from accumulated changes over four samples. Priors shrink noisy fits toward calibration. |
| Command | Model-based feedforward uses the reference and its slope. PI corrects the prediction error. A delay-aware controller propagates the measured state through the queued inputs and compares it with the previewed setpoint. The tick applies command clipping, slew limiting, anti-windup and a latched sensor interlock. |
| Updates | A paced run submits a causal observation window to a single background worker every ten ticks. A completed estimate can install at a tick boundary. Pending jobs are skipped and expired results are discarded. Offline comparisons run the same estimator on the scheduled tick to make the control trajectory reproducible. |
| Change test | Refit the incumbent and every active challenger on the same training rows. Score four-step voltage or height increments in two chronological blocks withheld from fitting. Require residual above 0.0026 in the refitted incumbent, improvement of at least 26% and 0.00055 in each challenger fold, challenger error at most 0.0042 in both, and support from the data. |
| Structural support | Reject a new link unless its fitted rate is present across nodes. The lower quartile must exceed 0.45 for RC or 0.22 for the tank law. An information-matrix threshold checks joint excitation, and each fitted input gain must remain at least 0.30. |
| Transfer | The same challenger must qualify on two scheduled checks. Structural commits impose a 0.7 s dwell and remap integral output. Repeated unresolved residuals engage a lower-gain PI guard when tracking error reaches 0.070 or estimation indicates loss of control authority. A hardware interlock and a stale-command watchdog operate independently on the bench. |

The four-step residual uses the logged intermediate observations to integrate passive terms. It is a conditional prediction score. Full closed-loop replay measures the actual consequence of a proposed structure on tracking. The two diagnostic evaluations have overlapping histories, so confirmation is a hysteresis rule. The reported seed-level intervals derive from independent episodes. Saturation, anti-windup, and transfer motivate measuring recovery and command effort as well as error. [Feedback Systems, PID Control](https://www.cds.caltech.edu/~murray/amwiki/PID_Control.html)

The thresholds define an **operational** phase change for this portfolio, sampling rate, and performance envelope. A connected system with effectively zero exchange may be indistinguishable from a disconnected one. A physical regime change may be immaterial to the control objective. The boundary sweep reports how detection and tracking vary with physical coupling strength.

## Experience and agent updates

Calibration uses six labelled development conditions and disjoint seeds. An experience stores the structure, a channel-median fit, validation residual, and trial provenance. The archive keeps up to eight examples per signature. It starts with the smallest residual and adds examples farthest from the retained set in normalized coefficient space. Retrieval uses up to three nearby examples. Plant rates and transfer rates can come from different trials. The delay mechanism is part of the typed portfolio and maintains its own causal input index.

The whole-episode baseline only considers signatures present in labelled calibrations. The switch-only baseline considers the same factorized portfolio as the composed controller with generic priors. Use that comparison to isolate the value of archived coefficients from the value of compositional structure.

The current extension language lets an agent add bounded time delays and exchange offsets to the portfolio. All expressions ultimately use reviewed controller primitives. The observation export drops intervention and evaluator truth fields. The proposal is evaluated on six fresh development seeds, including steady operation, parameter drift, single-mechanism shifts and the target failure. Passing requires improved target-case one-shot recovery and regression checks on tracking, false commits, and envelope excursions. The JSON release is an experiment receipt. It should be stored alongside the exact source and calibrations used to judge it. Installed structures still have to pass the supervisor’s local evidence gate.

A coding agent needs more instruments to discover a new sensing law or design a new controller primitive. Adding a primitive is a source change that belongs in the same development and regression workflow. A next experiment could add a state-dependent actuator dead zone and compare a new primitive against the existing portfolio under the same transfer protocol.

## Trials and measurements

| Experiment | Variation | Evidence |
| --- | --- | --- |
| Within-structure adaptation | RC input-gain step, slow tank drift, impulses | Error, abstention time, and false structural commits |
| Held-out mechanism composition | RC and tank delay plus exchange, altered coefficients, new channel count | One-shot fraction, detection latency, recovery, paired post-event MAE |
| No identifiable shift | Low-excitation delay change and complete loss of input authority | Missed detection, guard engagement, and residual safety |
| Reversible regime | RC delay inserted then removed | First selection and latency in both directions |
| Agent extension | Second-neighbor RC exchange in development, then delay plus this exchange on a larger unseen plant | Regression receipt and paired held-out results |
| Phase boundary | Sweep exchange from 10% to 100% of calibrated strength | Detection frequency, delay, and whether switching improves tracking |
| Release availability | Delay activation after a structure qualifies | One-shot success and error with the old controller still operating |
| Shared supply | Two electrical modules and one hydraulic module with joint command limits | Local recovery and false commits, with requested-versus-realized command ablation |
| Scale | Increase channel count while keeping each node’s dependency degree bounded | Control p50/p99, supervisor p99, maximum cycle time, deadline misses |

Default test seeds are 1001–1020. Each method receives the same seed, event jitter, stimulus, and observation noise. Its own actions determine the subsequent plant state. Timing can vary with host scheduling. The scale study isolates channel-count effects at a single seed. Use multiple seeds and separately controlled machine load to characterize tail latency on a deployment host.

A one-shot success selects the correct structure at its first post-intervention commit within 2.4 s, enters the recovery band within 2.4 s, and incurs no incorrect commit, soft-envelope crossing, or interlock in the episode. The recovery band is 0.085 normalized mean absolute error sustained for 25 ticks. Record misses and failures in the denominator. Detection latencies are conditional on detection. The oracle sees the simulator intervention and coefficients for an upper reference. It uses the same limits as other methods.

Each benchmark stores raw per-trial metrics and paired deltas against fixed PI. Bootstrap intervals resample seeds within each scenario. Results about software latency must specify the clock boundary. Control timing covers the deterministic command. Cycle timing includes simulation and estimation in offline studies. The paced driver measures deadline misses separately. The USB fixture records ADC, firmware timestamps, transmitted and applied PWM, and command acknowledgment latency.

## Shared-supply experiment

The three modules retain local control structures and estimates. They interact through a time-varying, shared duty budget. The allocator scales requested commands proportionally and publishes the realized commands. Local identification and delay prediction use those realized commands. The ablation hides the allocation from the local model and controller state.

```sh
uv run --no-editable hl shared-supply --archive runs/experience.json --modes fixed parameter composed requested-input --seeds 5001 5002 5003 5004 5005 5006 5007 5008 5009 5010
uv run --no-editable hl shared-supply --archive runs/experience.json --pace 1 --trace runs/shared-live.jsonl
uv run --no-editable hl serve --port 8766 --trace runs/shared-live.jsonl
```

Start the viewer in a separate terminal before the paced command to watch allocations and local decisions emerge. Choose a channel to see its module’s evidence and parameters. The shared duty budget couples authority across modules while the plant equations inside each module stay local.

## Transfer on recorded physical measurements

The published three-tank fixture uses directional edges 1–2 and 2–3, pumps at tanks 1 and 3, and isolated leak mechanisms at tanks 1 and 2. The replay uses the paper’s pressure-to-height calibration and aligns one-second samples by the recorded clock. It reads 25 numeric pressure, duty, inflow and leak pulse files from the pinned data revision. Flow pulses are reserved for calibration labels and held-out scoring. [Workneh and Raptis](https://doi.org/10.1002/adc2.70011), [recording archive](https://github.com/iraptis/Liquid-Level-Control-System-Fault-Diagnosis-Data/tree/57557ea940bdc379fc0a5052a04c91ce1c9f86cd)

Two single-leak recordings estimate the edge and pump gains and the two independent outflow coefficients. The held-out recording runs parameter-only adaptation, selection among whole single-leak episodes, untrained local leak estimation and selection using the composed leak rates. The replay updates from historical four-step increments with blocked validation and records a one-step prediction before reading its future measured value. The reported model scores include a small per-leak complexity penalty. Fault labels never enter the held-out fitting or switching path. The output JSONL traces can be displayed with `hl serve --trace`.

An exploratory replay uses measured pump inflow and total volume balance. Exchange between the three tanks cancels when their height increments are summed. A proposed leak must improve the individual tank predictions and the net volume prediction over the last eight observed intervals. The model checks three consecutive samples before committing. Inflow values are scaled for regression conditioning and calibrated on the two single-leak records. A next-sample forecast uses the latest available flow measurement. This procedure was developed after the first held-out analysis and needs an independent confirmatory recording.

## Local physical evidence

The three-tank replay has two useful balance equations. The global balance cancels internal exchange. The balance of the unactuated middle tank keeps its two observed exchange terms, which makes the local outlet residual independent of pump delivery in the neighboring tanks. The local-balance replay fits a residual model for each instrumented outlet on the single-leak recordings. It divides the six-second accumulated deficit by the corresponding integrated square-root head. An outlet's lower and upper thresholds come from healthy calibration windows and its calibrated leakage rate. The deadband and repeated checks reduce toggling. A dry tank provides insufficient head to estimate a rate.

The two outlet decisions compose into one control mode. The shared hydraulic forecast still uses one conserved exchange model. The local evidence is an exploratory refinement developed after the combined recording was inspected. Replay the output with `hl serve --trace runs/physical-data/study/local-balance.jsonl`.

## Combinatorial transfer on the ZeMA rig

The ZeMA archive records 2,205 sixty-second cycles from a physical hydraulic test rig with four independently varied components. The apparatus includes pressure, flow, power, temperature, and vibration measurements. For this study, a component's active fault is a structural choice and its severity is a parameter. The split holds out entire component settings and uses the recorded stable flag only for selecting evaluation and calibration cycles. [ZeMA data and license](https://doi.org/10.5281/zenodo.1323611), [bench study](https://doi.org/10.1109/I2MTC.2015.7151267)

The first arm calibrates on stable cycles with at most one fault. The second adds pairs. Each arm evaluates the first stable cycle of every remaining setting. Features use only completed sensor windows at each time budget. Calibration profiles are divided chronologically into template and score-calibration samples. The baselines retrieve whole known settings or fit independent component scores. The additive model composes isolated component signatures. The pair model adds half the interaction measured in each intact two-fault calibration setting. At most 48 settings provide calibration for a bank that represents all 144 possible settings.

The phase-first analysis compares the best reachable severity within a support with the best severity under a different support. It requires separability of all four components in calibration after projecting away signatures of the other components. Two admissible prefixes with the same support are required before a structural commit. It searches for severity updates within that support for the rest of the cycle. The forced scores, unconditional commit scores, and conditional accuracy on accepted decisions describe different operating points. Prefix latency is time from the beginning of a recorded load cycle.

```sh
uv run --no-editable hl zema --download
```

The report includes each test setting and its first admissible commit. Calibration and test share the published rig and load schedule. Transfer to arbitrary equipment or unknown fault families needs additional plant evidence.
