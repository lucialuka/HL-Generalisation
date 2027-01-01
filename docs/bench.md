# Two-node USB RC bench

The fixture provides physical capacitor voltages with independent actuator channels, a switchable electrical exchange link, a load change, and a controller-blind 200 ms input delay. Use the same Python control and identification code as the simulator. The Arduino applies commands and interlocks. The physical switches provide intervention labels to the trace writer.

## Fixture

Use an Arduino Uno R3, a solderless breadboard, two 100 µF polarized capacitors rated for at least 10 V, two 1.8 kΩ resistors, two 10 kΩ resistors, a 3.3 kΩ link resistor, and a 15 kΩ load resistor. Use two double-pole switches for the electrical interventions and simple switches for delay and manual stop. Power the board by USB. Assemble with USB unplugged. Fit the capacitors’ negative terminals to GND.

| Connection | Node 1 | Node 2 |
| --- | --- | --- |
| PWM through 1.8 kΩ | D9 to N1 | D10 to N2 |
| Sense lead | A0 to N1 | A1 to N2 |
| Capacitor to Arduino GND | N1 to GND | N2 to GND |
| 10 kΩ bleed to Arduino GND | N1 to GND | N2 to GND |

The first link-switch pole connects the 3.3 kΩ resistor between N1 and N2. The second pole connects D2 to GND when the link is closed. The first load-switch pole adds 15 kΩ from N1 to GND. The second connects D4 to GND when that load is applied. D3 to GND enables the fixed ten-sample command delay. A normally open momentary switch from D7 to GND stops the firmware. The inputs use internal pull-ups. The signal and power ground are shared at the Arduino GND pin.

The capacitors average the PWM through the series resistors. The nominal input coefficient from 1.8 kΩ and 100 µF is about 5.56 s⁻¹. The 10 kΩ bleed adds 1.0 s⁻¹ to the voltage loss term. The 3.3 kΩ link contributes about 3.03 s⁻¹ per node. Component tolerance, PWM ripple, ADC quantization, and host timing should appear in the recorded data. An Uno R3 uses the `arduino:avr:uno` board target. [Arduino Uno R3](https://docs.arduino.cc/hardware/uno-rev3), [Arduino ADC reference](https://docs.arduino.cc/language-reference/en/functions/analog-io/analogRead/), [Arduino PWM reference](https://docs.arduino.cc/language-reference/en/functions/analog-io/analogWrite/)

Check polarity and resistance to GND before power-up. Keep the bench to this low-voltage passive circuit. Confirm both outputs return low and capacitor voltages decay after manual stop or a host disconnect. The firmware removes drive after 120 ms without a command and stops on out-of-envelope readings or an overrun of its sample clock. A USB disconnect removes power from the fixture. The lab commands are limited to this fixture.

## Install and observe

Identify the serial port using the device listing. Replace `PORT` with that port for upload and runs.

```sh
arduino-cli core install arduino:avr
arduino-cli compile --fqbn arduino:avr:uno hardware/rc_bench
arduino-cli board list
arduino-cli upload --fqbn arduino:avr:uno --port PORT hardware/rc_bench
uv sync --no-editable --extra bench
```

Start the read-only dashboard before arming so that it follows the growing trace. [Arduino CLI installation](https://docs.arduino.cc/arduino-cli/installation/)

```sh
uv run --no-editable hl serve --port 8766 --trace runs/bench/nominal-1001.jsonl
```

In a second terminal, start the run with the load, link, and delay switches open. The port is opened exclusively by the driver. The dashboard resolves the source from the file metadata.

```sh
uv run --no-editable --extra bench hl bench --port PORT --scenario nominal --mode fixed --seed 1001 --rig-id lab-uno-01 --trace runs/bench/nominal-1001.jsonl
```

The Uno emits a timestamped sample every 20 ms. The host sends one command with that sample number. The board replies with the time from sampling to command receipt and the PWM values it actually applied, including the injected delay. The host logs normalized sensor values alongside raw ADC codes and the intervention switches. Reusing a trace filename is rejected before the device is armed.

## Physical protocol

1. **Calibrate.** Record resistor measurements, marked or measured capacitor values, Arduino board model, and the installed build. Check each ADC with both PWM outputs held low. Start with a fixed-controller nominal trace, then verify the 20 ms firmware sample cadence and healthy command acknowledgment distribution. With link open, repeat for several distinct initial capacitor voltages. Compare the fitted loss/input rates and measurement residuals against the RC model.
2. **Test coefficient adaptation.** Apply the extra N1 load while the delay and link are open. Compare fixed and parameter-only controllers. Keep a fixed-switch nominal trial and move the load-switch pole during separate trials.
3. **Test structural changes.** Close the exchange link in one trial and engage the software delay in another. For independent interventions, use `--scenario link` or `--scenario delay`. Use `--scenario return` for a delay-on then delay-off episode.
4. **Test composition.** Open all switches, let the fixture discharge, then apply link and delay in the same trial. Use `--scenario compound`. Log the two hardware timestamps. Treat two switches several ticks apart as two interventions when interpreting the result.
5. **Repeat and compare.** Run at least ten blocks with seeds 1001–1010. Within each block randomize controller order and record operator and component changes. Run `fixed`, `parameter`, `switch`, and `composed` with the same target and input probes. Toggle at scheduled times near 5 s and once again near 10 s for return. Score the actual switch times from the trace. Use a fresh filename per trial. Freeze any physical calibration archive before the held-out runs and retain simulator-trained and board-calibrated results as separate conditions.
6. **Check deadlines and failure behavior.** Capture nominal timing before running the viewer and with the viewer open. Compare firmware intersample timing, sample-to-command acknowledgment, and controller processing time. Use the D7 stop and a deliberately interrupted host run on the nominal fixture to verify discharge and record the stop behavior. Keep aborts and missing acknowledgments in the trial count.

The CLI records a summary at the end of each trace. Compare normalized post-event tracking, first structural commit, switch delay, guard engagement, and deadline failures. Board switching metadata defines physical intervention context. The parameter estimator and control policy receive voltage measurements and transmitted commands.

Collect calibration traces with distinct identifiers and held-out seeds. Fit the final stable interval of each calibration trace and save the resulting archive before comparing controllers.

```sh
uv run --no-editable hl bench-calibrate runs/calibration/*.jsonl --output runs/bench/experience.json
uv run --no-editable hl bench-report runs/bench/*.jsonl --output runs/bench/report.json
```

The report pairs completed trials by rig, intervention, and seed. It retains aborted trials and missing switch interventions in the attempted-run count. Use `--archive runs/bench/experience.json` during deployment to evaluate the physical calibration condition.
