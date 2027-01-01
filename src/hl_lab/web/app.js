const byId = id => document.getElementById(id);
const form = byId("run-form");
const stageButtons = [...document.querySelectorAll("[data-phase]")];
const plots = {
  signal: byId("signal"),
  evidence: byId("evidence"),
};
const modes = {
  calibration: "Calibration excitation",
  fixed: "Fixed PI",
  parameter: "Parameter only",
  switch: "Switch without archive",
  episode: "Whole episodes",
  composed: "Composed experience",
  oracle: "Labelled oracle",
  "requested-input": "Requested-input ablation",
  "untrained-leaks": "Untrained leak models",
  "flow-balance": "Measured inflow and volume balance",
  "local-balance": "Local volume balances",
  "temperature-only": "Temperature-only switching",
  "centered-power": "Centered power evidence",
};
const names = {
  intervention: "Intervention applied",
  "phase-switch": "Controller structure changed",
  abstain: "Guarded control engaged",
  resume: "Guarded control released",
  interlock: "Interlock tripped",
};
let phase = "testing";
let catalog;
let tracks = [];
let status = {};
let activeRun = -1;
let cursor = 0;

function changePhase(value) {
  phase = value;
  stageButtons.forEach(button => button.setAttribute("aria-pressed", String(button.dataset.phase === value)));
  if (!catalog) return;
  const current = form.elements.scenario.value;
  const choices = catalog.scenarios.filter(scenario => phase !== "training" || scenario.calibration);
  form.elements.scenario.replaceChildren(...choices.map(scenario => new Option(scenario.name, scenario.name)));
  const suggested = { training: "rc-link", inference: "rc-lag", testing: "tank-composed" }[phase];
  form.elements.scenario.value = choices.some(choice => choice.name === current) ? current : suggested;
}

async function api(path, data) {
  const response = await fetch(path, data === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "Request failed");
  return result;
}

function showError(message = "") {
  const banner = byId("error");
  banner.hidden = !message;
  banner.textContent = message;
}

function plot(canvas, fields, maxY, suffix = "", markers = false, formatTick = null, minY = 0) {
  const ratio = window.devicePixelRatio || 1;
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (!width || !height) return;
  if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
  }
  const context = canvas.getContext("2d");
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  context.clearRect(0, 0, width, height);
  const inset = { left: suffix ? 47 : 30, right: 7, top: 10, bottom: 22 };
  const last = tracks.at(-1)?.time || 0;
  const span = status.source === "recording" ? Math.max(8, last) : status.trace_span_s ?? 8;
  const end = Math.max(span, last);
  const start = end - span;
  const x = time => inset.left + (time - start) * (width - inset.left - inset.right) / span;
  const y = value => inset.top + (1 - (value - minY) / (maxY - minY)) * (height - inset.top - inset.bottom);
  context.font = '11px Inter, "Helvetica Neue", Arial, sans-serif';
  context.fillStyle = "#62758d";
  context.strokeStyle = "#e2e9f3";
  context.lineWidth = 1;
  for (let i = 0; i <= 4; i += 1) {
    const value = minY + (maxY - minY) * i / 4;
    const row = y(value);
    context.beginPath();
    context.moveTo(inset.left, row);
    context.lineTo(width - inset.right, row);
    context.stroke();
    context.textBaseline = "middle";
    const label = formatTick ? formatTick(value) : suffix ? `${value.toFixed(0)}${suffix}` : value.toFixed(2);
    context.fillText(label, 0, row);
    const time = start + i * span / 4;
    context.textBaseline = "top";
    context.textAlign = i === 4 ? "right" : "left";
    context.fillText(`${time.toFixed(1)} s`, x(time), height - 15);
    context.textAlign = "left";
  }
  context.save();
  context.beginPath();
  context.rect(inset.left, inset.top, width - inset.left - inset.right, height - inset.top - inset.bottom);
  context.clip();
  if (markers) {
    for (const point of tracks) {
      const changed = point.event === "phase-switch" || point.zones?.some(zone => zone.event === "phase-switch");
      if (!point.intervention && !changed) continue;
      context.strokeStyle = point.intervention ? "#879ab6" : "#a55711";
      context.setLineDash([4, 3]);
      context.beginPath();
      const at = x(point.intervention ? point.time : point.event_time ?? point.time);
      context.moveTo(at, inset.top);
      context.lineTo(at, height - inset.bottom);
      context.stroke();
    }
  }
  for (const [color, dashed, extract] of fields) {
    let active = false;
    context.strokeStyle = color;
    context.lineWidth = 1.8;
    context.setLineDash(dashed ? [5, 4] : []);
    context.beginPath();
    for (const point of tracks) {
      const value = extract(point);
      if (!Number.isFinite(value)) {
        active = false;
        continue;
      }
      if (active) context.lineTo(x(point.time), y(value));
      else context.moveTo(x(point.time), y(value));
      active = true;
    }
    context.stroke();
  }
  context.restore();
}

function activeZone(point, channel) {
  for (const zone of point.zones || []) {
    if (channel < zone.observed.length) return zone;
    channel -= zone.observed.length;
  }
  return point;
}

function updatePlots() {
  const channel = Number(byId("channel").value);
  const thermal = status.source === "thermal";
  const traces = [
    ["#718198", true, point => point.target[channel]],
    ["#2556a5", false, point => point.observed[channel]],
  ];
  if (!thermal) traces.splice(1, 0, ["#087568", false, point => point.command[channel]]);
  const low = thermal ? Math.min(0, ...tracks.map(point => point.observed[0])) : 0;
  plot(plots.signal, traces, thermal ? 1.25 : 1, thermal ? " °C" : "", true,
    thermal ? value => `${(status.baseline_c - 3 + value * 12).toFixed(1)} °C` : null, low);
  const cuts = status.mode === "local-balance";
  if (cuts) {
    const floor = Math.min(0, ...tracks.map(point => point.cut_rates?.[channel] ?? 0));
    const peak = Math.max(0.01, ...tracks.map(point => point.cut_rates?.[channel] ?? 0));
    plot(plots.evidence, [
      ["#a55711", true, point => point.cut_thresholds?.[channel]],
      ["#2556a5", false, point => point.cut_rates?.[channel]],
    ], peak, " √m/s", true, value => value.toFixed(3), floor);
    byId("evidence-subtitle").textContent = channel < 2
      ? "Local outlet coefficient (√m/s)" : "Tank 3 has no outlet hypothesis";
    if (tracks.length) renderPlant(tracks.at(-1), channel);
    return;
  }
  const recent = status.source === "recording"
    ? tracks : tracks.filter(point => point.time >= (tracks.at(-1)?.time || 0) - (status.trace_span_s ?? 8));
  const scale = thermal ? 1 : 1000;
  const peak = Math.max(thermal ? 0.12 : 4, ...recent.map(point => {
    const zone = activeZone(point, channel);
    return scale * Math.max(zone.residual ?? 0, zone.alternative ?? 0);
  }));
  plot(plots.evidence, [
    ["#a55711", false, point => scale * (activeZone(point, channel).alternative ?? NaN)],
    ["#2556a5", false, point => scale * (activeZone(point, channel).residual ?? NaN)],
  ], thermal ? peak : Math.ceil(peak / 4) * 4, thermal ? status.evidence_unit : " ‰", true,
  thermal ? value => `${value.toFixed(2)} ${status.evidence_unit || "°C"}` : null);
  if (tracks.length) renderPlant(tracks.at(-1), channel);
}

function refreshNodes(latest) {
  const root = byId("plant-nodes");
  const count = Math.min(latest.observed.length, 8);
  if (root.childElementCount !== count) {
    root.replaceChildren();
    for (let i = 0; i < count; i += 1) {
      const node = document.createElement("div");
      node.className = "node";
      node.innerHTML = '<div class="vessel"><div class="guide"></div><div class="fill"></div></div><b></b><span></span>';
      node.querySelector("span").textContent = `Channel ${i + 1}`;
      root.append(node);
    }
  }
  Array.from(root.children).forEach((node, i) => {
    node.querySelector(".fill").style.height = `${Math.min(100, Math.max(0, latest.observed[i] * 100))}%`;
    node.querySelector(".guide").style.bottom = `${latest.target[i] * 100}%`;
    node.querySelector("b").textContent = status.source === "thermal"
      ? `${latest.estimate_c.toFixed(1)} °C` : `${(latest.observed[i] * 100).toFixed(1)}%`;
    node.querySelector("span").textContent = status.source === "thermal" ? "Filtered CPU temperature" : `Channel ${i + 1}`;
  });
}

function renderEvents() {
  const entries = tracks.flatMap(point => {
    const output = [];
    for (const zone of point.zones || [point]) {
      const prefix = zone.label ? `${zone.label} · ` : "";
      if (zone.intervention) output.push([point.time, prefix + names.intervention]);
      if (zone.event) {
        const name = status.source === "recording" && zone.event === "phase-switch"
          ? "Diagnostic model changed" : names[zone.event] || zone.event;
        output.push([zone.event_time ?? point.time, prefix + (zone.event === "phase-switch" ? `${name} to ${zone.controller}` : name)]);
      }
    }
    return output;
  });
  byId("events").replaceChildren(...entries.slice(-8).reverse().map(([seconds, name]) => {
    const li = document.createElement("li");
    const time = document.createElement("time");
    const label = document.createElement("b");
    time.textContent = `${seconds.toFixed(2)} s`;
    label.textContent = name;
    li.append(time, label);
    return li;
  }));
}

function renderPlant(latest, channel) {
  const zone = activeZone(latest, channel);
  const law = zone.law || status.law;
  const plant = law === "sqrt" ? "Coupled-tank model" : "RC voltage network";
  const thermal = status.source === "thermal";
  byId("plant-kind").textContent = thermal ? `Raw CPU sensor ${zone.temperature_c.toFixed(1)} °C`
    : status.source === "recording" ? "Recorded water levels · 3 tanks" : zone.label || `${plant} · ${zone.observed.length} channels`;
  if (thermal) {
    const cpu = 100 * zone.worker_cpu_s / status.sample_s;
    byId("thermal-workload").textContent = `Worker ${cpu.toFixed(0)}% of one core · CPU ${zone.cpu_w.toFixed(1)} W`;
  }
  byId("structure").textContent = zone.controller;
  byId("gate").textContent = zone.state.replaceAll("-", " ");
  byId("gate").dataset.guarded = String(zone.guarded);
  ["loss-param", "gain-param", "link-param"].forEach((id, i) => {
    byId(id).textContent = zone.parameters[i]?.toFixed(thermal || status.source === "recording" ? 4 : 2) ?? "—";
  });
  refreshNodes(zone);
}

function render(state) {
  const latest = tracks.at(-1);
  const metrics = state.metrics;
  byId("archive").textContent = state.archive_records;
  const recording = status.source === "recording";
  const thermal = status.source === "thermal";
  byId("source").textContent = thermal ? "Live thermal hardware" : recording ? "Physical recording"
    : status.source === "hardware" ? "Physical bench" : "Simulation";
  byId("observed-label").textContent = thermal ? "Filtered CPU temperature" : "Measured";
  byId("target-label").textContent = recording ? "Predicted" : "Reference";
  byId("command-legend").hidden = thermal;
  byId("thermal-workload").hidden = !thermal;
  byId("command-label").textContent = recording ? "Recorded pump input" : "Command";
  byId("evidence-subtitle").textContent = thermal && status.evidence_unit === "W"
    ? (status.mode === "centered-power" ? "CPU power residual after gain and offset refit" : "Held-out CPU power prediction residual")
    : recording ? "Held-out model score" : "Held-out prediction residual";
  byId("current-label").textContent = status.mode === "local-balance" ? "Estimated outlet rate" : "Current refit";
  byId("candidate-label").textContent = status.mode === "local-balance" ? "Switch threshold" : "Best candidate";
  document.querySelectorAll(".parameters dt").forEach((label, index) => {
    label.textContent = (thermal ? ["Cooling / sample", "Duty gain", "Heat bias"]
      : recording ? ["Pump 1 gain", "Leak 1 rate", "Leak 2 rate"]
      : ["Loss rate", "Input gain", "Exchange rate"])[index];
  });
  const statusBadge = byId("status");
  statusBadge.dataset.state = status.status;
  statusBadge.replaceChildren(document.createElement("i"), document.createTextNode(` ${status.status}`));
  const running = status.status === "running";
  form.querySelector(".primary").disabled = running;
  byId("stop").disabled = !running;
  if (catalog.read_only || status.error) showError(status.error);
  if (!latest) {
    ["elapsed", "mae", "latency", "structure", "loss-param", "gain-param", "link-param"].forEach(id => {
      byId(id).textContent = "—";
    });
    byId("plant-nodes").replaceChildren();
    byId("events").replaceChildren();
    byId("trial-result").textContent = "Events appear during a run";
    updatePlots();
    return;
  }
  const count = latest.observed.length;
  const channel = byId("channel");
  if (channel.options.length !== count) {
    channel.replaceChildren(...Array.from({ length: count }, (_, i) => {
      const zone = activeZone(latest, i);
      return new Option(zone.label ? `${i + 1} · ${zone.label}` : i + 1, i);
    }));
  }
  byId("elapsed").textContent = `${latest.time.toFixed(2)} s`;
  const observedError = tracks.reduce((sum, sample) => sum + sample.observed.reduce(
    (total, observed, i) => total + Math.abs(observed - sample.target[i]), 0,
  ) / sample.observed.length, 0) / tracks.length;
  byId("mae").textContent = thermal ? `${(metrics?.tracking_mae_c ?? 12 * observedError).toFixed(2)} °C`
    : recording && Number.isFinite(metrics?.mae_m)
    ? `${(metrics.mae_m * 1000).toFixed(2)} mm`
    : `${((metrics?.mae ?? observedError) * 100).toFixed(2)}%`;
  const latency = tracks.map(sample => sample.control_us).filter(Number.isFinite).sort((a, b) => a - b);
  const p99 = metrics?.control_p99_us ?? latency[Math.floor(.99 * (latency.length - 1))];
  byId("latency").textContent = Number.isFinite(p99) ? `${p99.toFixed(1)} µs` : "—";
  byId("trace-subtitle").textContent = `${status.scenario} · ${modes[status.mode] || status.mode} · ${status.phase}`;
  let outcome = `${tracks.length} samples displayed`;
  if (status.status === "failed") outcome = "Trial stopped with an error";
  else if (metrics && status.phase === "training") outcome = "Calibration trial finished";
  else if (metrics && thermal && status.phase === "inference" && status.status === "finished") outcome = "Live inference finished";
  else if (thermal && metrics?.structural_change) outcome = metrics.first_correct
    ? `Delay selected in ${metrics.detection_s.toFixed(1)} s` : "Delay change missed on first commit";
  else if (recording && metrics?.first_selection) {
    const correct = metrics.first_selection.filter(selection => selection.correct).length;
    outcome = `${correct} of ${metrics.first_selection.length} leak events correctly identified on first selection`;
  }
  else if (metrics?.zones) {
    const required = metrics.zones.filter(zone => zone.phase);
    outcome = `${required.filter(zone => zone.one_shot).length} of ${required.length} changed zones met one-shot criterion`;
  }
  else if (metrics?.phase) outcome = metrics.one_shot ? "One-shot criterion met" : "One-shot criterion missed";
  byId("trial-result").textContent = outcome;
  renderEvents();
  updatePlots();
}

async function poll() {
  try {
    let data = await api(`/api/live?after=${cursor}`);
    if (data.last < cursor) {
      activeRun = -1;
      data = await api("/api/live?after=0");
    }
    if (activeRun !== data.run_id) {
      tracks = [];
      activeRun = data.run_id;
      if (data.metadata.phase && !catalog.read_only) {
        changePhase(data.metadata.phase);
        form.elements.scenario.value = data.metadata.scenario;
        form.elements.mode.value = data.metadata.mode;
        form.elements.seed.value = data.metadata.seed;
      }
    }
    cursor = data.last;
    status = data.metadata;
    tracks = tracks.concat(data.samples).slice(-1200);
    render(data);
  } catch (error) {
    showError(error.message);
  } finally {
    setTimeout(poll, 160);
  }
}

form.addEventListener("submit", async event => {
  event.preventDefault();
  showError();
  try {
    await api("/api/run", { ...Object.fromEntries(new FormData(form)), phase });
  } catch (error) {
    showError(error.message);
  }
});
byId("stop").addEventListener("click", () => api("/api/stop", {}).catch(error => showError(error.message)));
stageButtons.forEach(button => button.addEventListener("click", () => {
  const stage = button.dataset.phase;
  if (stage === "training" && phase !== stage) form.elements.seed.value = "101";
  if (stage !== "training" && phase === "training") form.elements.seed.value = "1001";
  changePhase(stage);
}));
byId("channel").addEventListener("change", updatePlots);
window.addEventListener("resize", updatePlots);

api("/api/catalog").then(data => {
  catalog = data;
  if (data.read_only) byId("configuration").hidden = true;
  form.elements.mode.replaceChildren(...data.modes.map(mode => new Option(modes[mode], mode)));
  form.elements.mode.value = "composed";
  changePhase("testing");
  poll();
}).catch(error => showError(error.message));
