# Benchmark and baseline survey

This note records which of the named dexterous-manipulation benchmarks exist, what they measure, and which published numbers can be cited. A number is included only when a paper, project page, or repository states it. Where a source gives no headline score, the entry says so.

Two different projects are both called DexBench. They are listed separately.

## Named benchmarks

| Name | Exists | What it is | Source |
| --- | --- | --- | --- |
| DexBench (RLWRLD) | Yes | 15 industrial tasks in four scenes, Isaac Lab-Arena, Newton physics. Released 9 November 2026. | [dexbench.ai](https://dexbench.ai/), [RLWRLD/DexBench](https://github.com/RLWRLD/DexBench) |
| DexBench (HAND ERC survey) | Yes, different project | A 56-case dexterity taxonomy cited as `rlwrld2026dexbench` in arXiv:2609.05585. Not the same artifact as the RLWRLD release. | [arXiv:2609.05585](https://arxiv.org/html/2609.05585) |
| POMDAR | Yes | ETH Zurich dexterity benchmark. Score = 0.8 correctness + 0.2 speed against a human baseline. 18 tasks. | [srl-ethz.github.io/POMDAR](https://srl-ethz.github.io/POMDAR/) |
| DexArt | Yes | CVPR 2023. Allegro hand, four articulated-object tasks, seen/unseen split. | [CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/html/Bao_DexArt_Benchmarking_Generalizable_Dexterous_Manipulation_With_Articulated_Objects_CVPR_2023_paper.html) |
| HandsOn | Yes | Tsinghua. 66 tasks, 18,000 demonstrations, ROKAE–Wuji. Best reported multi-task checkpoint: 29.1% task-macro success. | [TsinghuaC3I/HandsOn](https://github.com/TsinghuaC3I/HandsOn) |
| DexJoCo-X | Yes | arXiv:2610.03278, October 2026. Seven hands, six tasks, 2,100 demonstrations. Being-H0.5 with function-aligned action slots: 47.7% mean success. | [arXiv:2610.03278](https://arxiv.org/abs/2610.03278) |
| BiDex-100 | Yes | arXiv:2610.25459, October 2026. 106 bimanual tasks, MuJoCo, 8,080 demonstrations. LingBot-VLA-v2: 52.21% in-domain success. GR00T-N1.7: 5.45% out-of-domain. | [arXiv:2610.25459](https://arxiv.org/abs/2610.25459) |
| DexJoCo / DexJoCo2 | Yes | DexJoCo2: 1,800 demonstrations, 18 tasks, 1,007,736 frames at 30 Hz, Franka plus Sharpa Wave in Isaac Sim. | [dexjoco.github.io](https://dexjoco.github.io/) |
| VTDexManip | Yes | ICLR 2025. Human visual-tactile dataset plus six Shadow Hand tasks. Joint visual-tactile pretraining is reported near 72% average success. | [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/e19b6f65791e350347bcff8a3955cb5b-Abstract-Conference.html) |
| HandEdit | Yes | Egocentric human-to-robot hand image editing. Over 200M instances, 26 URDFs. | [arXiv:2608.12122](https://arxiv.org/html/2608.12122) |
| DexH2R | Yes | ICCV 2025. Human-to-robot handover, 4,282 trials, Shadow Hand teleoperation. | [dexh2r.github.io](https://dexh2r.github.io/) |
| LabDex | Yes | Laboratory dexterous manipulation, Franka plus XHand, atomic / compositional / long-horizon levels. | [LabDex project page](https://zhipeng-tang.github.io/LabDex/) |
| Bi-DexHands | Yes, different name | NeurIPS 2022 bimanual Shadow Hand benchmark. Not the same artifact as BiDex-100. | [PKU-MARL/DexterousHands](https://github.com/PKU-MARL/DexterousHands/) |

No named benchmark in the user's list failed verification. BiDex-100 is a real 2026 benchmark; it is not Bi-DexHands.

## Pen spinning and the ADROIT baseline

| Method | Hand | Setting | Metric | Reported value | Source |
| --- | --- | --- | --- | --- | --- |
| DAPG | ADROIT, 24 DoF | Simulation | Iterations to 90% success, sparse reward | Pen 30 iterations, 3.33 robot hours | Rajeswaran et al., RSS 2018, [arXiv:1709.10087](https://arxiv.org/abs/1709.10087) |
| D4RL Adroit pen, ReBRAC | ADROIT | Offline, normalized score | 0 = random, 100 = expert | human 103.5, cloned 91.8, expert 154.1 | Tarasov et al., [arXiv:2305.09836](https://arxiv.org/abs/2305.09836), Table 4 |
| OpenAI Dactyl | Shadow Hand | Real robot | Median consecutive successful reorientations | Block, motion capture: 13; locked wrist: 28.5; vision: 11.5 | OpenAI, [arXiv:1808.00177](https://arxiv.org/abs/1808.00177), Table 3 |
| Hora | Allegro | Real robot | Radians rotated in 30 s | Heavy objects 23.96 ± 3.16 rad; irregular objects 19.22 ± 4.08 rad | Qi et al., CoRL 2022, [arXiv:2210.04887](https://arxiv.org/abs/2210.04887) |
| Touch Dexterity | Allegro, 16 contact sensors | Real robot | Rounds turned in 30 s | Seen cuboid C1: 4.91 ± 0.52 rounds, time-to-fall 30.00 s | Yin et al., RSS 2023, [arXiv:2303.10880](https://arxiv.org/abs/2303.10880), Table I |
| RotateIt | Allegro | Simulation | Rotation reward, 20 s episodes | Full policy, z-axis: 126.73 ± 10.11 | Qi et al., CoRL 2023, [arXiv:2309.09979](https://arxiv.org/abs/2309.09979) |
| Wang et al., Lessons from Learning to Spin Pens | Allegro-class hand | Real robot | Radians rotated, success = at least 180 degrees | Best listed unseen object: 4.10 rad, 80.65% success | CoRL 2024, [arXiv:2407.18902](https://arxiv.org/abs/2407.18902) |
| Unitree Dex5s SuperMimic | Dex5s, 22 DoF | Simulation, 10 training clips | Clip completion without drop, 5.5 cm drift, or 65 degree tilt | 1,195/1,280 = 93.4% nominal; 1,105/1,280 = 86.3% disturbed | [RESULTS.md](https://github.com/unitreerobotics/unitree_dex5s_pen_spin/blob/main/docs/RESULTS.md) |

The Unitree figures are publisher-reported simulation results on the same 10 clips used for training. The repository shows real-robot footage and does not publish a real-robot success rate. Peak joint speed reported by the repository is 7.02 rad/s.

Hora's "Rotations" figure is in radians: 23.96 rad in a 30 s trial is the 0.8 rad/s rate stated in the same paper. RotateIt does not publish a single success-rate percentage; its simulation table reports rotation reward and time-to-fall.

The ADROIT pen task in DAPG and in D4RL is reorientation to a target pose, not continuous spinning. A continuous-spin claim on that plant is a different task and needs its own metric. D4RL normalized scores above 100 mean the policy exceeded the expert return used for normalization; they are not success rates.

Clean Offline RL reproductions of the same D4RL pen datasets differ from the ReBRAC table, sometimes by tens of points. A comparison table must name the paper and the evaluation protocol, not mix the two.

## What this repository has actually run

The local loaders for DexJoCo, DexJoCo2, DexJoCo-X, BiDex-100, LabDex, HandEdit, HandsOn, VTDexManip, POMDAR, and the Unitree reference clips read pinned public releases. Several of those runs are custom diagnostics rather than the official evaluation protocol. Those limits are recorded in `docs/adroit.md`. They are not official leaderboard scores.

DexArt and DexH2R were cloned in full on this Mac and were not scored. DexArt pins SAPIEN 2.2.1, and `pip` reported that only 3.0.2 and 3.0.3 are available for this interpreter. After Gym 0.25.2 was installed, `create_env` failed because SAPIEN 3 has no `VulkanRenderer`. The DexArt assets were not downloaded. DexH2R's public tree is `4DVLab/DexH2R`. Its GraspAndMotionet README specifies CUDA 12.1, this host has no CUDA device, and the handover dataset was not present. DexBench was not run because this host has no NVIDIA GPU. The blocker record is `results/dex/benchmark-status.json`.

## DexBench naming

A paper that cites "DexBench" must say which one. The RLWRLD release is an industrial 15-task suite. The HAND ERC survey uses the same name for a different taxonomy. This repository's later experiments should name the artifact, the version, and the protocol, and should not merge the two.
