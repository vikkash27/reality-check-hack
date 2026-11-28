"use strict";
const el = (id) => document.getElementById(id);
const number = (value, places = 3) => Number.isFinite(value) ? value.toFixed(places) : "—";
const coords = (values) => values ? values.map((x) => number(x)).join("  ·  ") : "—";
const labels = {bolt_to_tray:"Bolt or washer to tray", bolt_and_nut_to_fixture:"Bolt and nut to fixture",
  lab_bolt_insertion:"Bolt insertion", lab_nut_alignment:"Nut alignment", lab_nut_sort:"Nut sorting", lab_ordered_fixture:"Ordered fixture"};
const describe = (id) => labels[id] || id.replaceAll("_", " ");
const capitalize = (text) => text[0].toUpperCase() + text.slice(1);
let catalog, frame, camera = "right", goalExpanded = false, running = false, busy = false, playGeneration = 0;
const presets = [];
async function api(path, body) {
  const options = body === undefined ? {} : {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)};
  const response = await fetch("/api/" + path, {cache:"no-store", ...options});
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Request failed.");
  return data;
}
function message(text, error = false) {
  el("notice").textContent = text;
  el("notice").classList.toggle("error", error);
  el("notice").hidden = !text;
}
function addOption(select, label, value) {
  const option = document.createElement("option");
  option.value = value;
  option.textContent = label;
  select.append(option);
}
function addPreset(group, name, setup) {
  const index = presets.push(setup) - 1;
  addOption(group, name, index);
}
function buildForm() {
  const groups = new Map();
  catalog.tasks.forEach((id) => {
    const type = catalog.public_tasks.includes(id) ? "Competition practice" : "Local skill tasks";
    if (!groups.has(type)) {
      const group = document.createElement("optgroup");
      group.label = type;
      el("task").append(group);
      groups.set(type, group);
    }
    addOption(groups.get(type), describe(id), id);
  });
  catalog.rooms.forEach((room) => addOption(el("room"), capitalize(describe(room)), room));
  addPreset(el("preset"), "Bolt pickup · seed 4", {task_id:"bolt_to_tray",seed:4});
  addPreset(el("preset"), "Washer pickup · seed 1", {task_id:"bolt_to_tray",seed:1});
  addPreset(el("preset"), "Fixture assembly · seed 0", {task_id:"bolt_and_nut_to_fixture",seed:0});
  const stress = document.createElement("optgroup");
  stress.label = "Pressure suite";
  el("preset").append(stress);
  for (const c of catalog.cases) {
    const poses = Object.entries(c.poses).map(([part, pose]) => pose + " " + part).join(", ");
    addPreset(stress, [poses || describe(c.task_id), describe(c.room), "seed " + c.seed].join(" · "), c);
  }
}
function selectSetup(setup) {
  el("task").value = setup.task_id;
  el("seed").value = setup.seed;
  el("room").value = setup.room || "";
  el("fault").value = setup.fault || "none";
}
function controls() {
  const active = Boolean(frame && !frame.done);
  for (const node of el("case-form").elements) node.disabled = !catalog || busy || running;
  document.querySelectorAll(".manual button,.manual select").forEach((node) => node.disabled = !active || busy || running);
  el("once").disabled = !active || !catalog?.policy_ready || busy || running;
  el("run").disabled = !running && (!active || !catalog?.policy_ready || busy);
  el("run").textContent = running ? "Pause policy" : "Run policy";
}
function renderCameras() {
  document.querySelectorAll("[data-view]").forEach((b) => b.setAttribute("aria-pressed", b.dataset.view === camera));
  if (!frame) return;
  const mainKind = goalExpanded ? "Goal" : "Current";
  const thumbKind = goalExpanded ? "current" : "goal";
  for (const [id, images, kind] of [["current",goalExpanded ? frame.goal : frame.images,mainKind],
      ["goal",goalExpanded ? frame.images : frame.goal,capitalize(thumbKind)]]) {
    el(id).src = "data:image/jpeg;base64," + images[camera];
    el(id).alt = kind + " scene from the " + camera + " camera";
  }
  el("frame-label").textContent = mainKind + " · " + capitalize(camera);
  el("thumb-caption").textContent = "Enlarge " + thumbKind;
  el("swap").setAttribute("aria-label", "Enlarge " + thumbKind + " view");
}
function paint() {
  renderCameras();
  el("instruction").textContent = frame.instruction;
  el("case-summary").textContent = [describe(frame.case.task_id),"Seed " + frame.case.seed,
    frame.case.fault === "none" ? "" : el("fault").querySelector('option[value="' + frame.case.fault + '"]').textContent].filter(Boolean).join(" · ");
  el("room-label").textContent = frame.room ? capitalize(describe(frame.room)) : "";
  el("step").textContent = frame.step + " / 1200";
  el("sim-time").textContent = number(frame.step / 20, 2) + " s";
  el("score").textContent = number(frame.score, 2);
  el("outcome").textContent = frame.success ? "Complete" : frame.done ? "Ended" : running ? "Running" : "Paused";
  const p = frame.proprio;
  const last = frame.last_command;
  const telemetry = [
    ["Palm · m", coords(p.ee_pos)], ["Gripper opening", number(p.gripper)], ["Arm joints · rad", coords(p.joint_pos)],
    ["Target joints · rad", coords(frame.target)], ["Last command", last ? last.mode + " · " + last.applied + " step(s)" : "Reset"],
  ];
  if (frame.info?.safety_peaks) telemetry.push(["Peak force · N", number(frame.info.safety_peaks.tcp_force_n, 1)]);
  el("telemetry").replaceChildren();
  for (const [label, value] of telemetry) {
    const name = document.createElement("dt"), reading = document.createElement("dd");
    name.textContent = label; reading.textContent = value;
    el("telemetry").append(name, reading);
  }
  el("parts").replaceChildren();
  for (const part of frame.parts) {
    const li = document.createElement("li");
    li.textContent = describe(part.asset) + " · " + coords(part.pose.slice(0,3));
    el("parts").append(li);
  }
  el("trace").hidden = false;
  controls();
}
async function reset() {
  busy = true; running = false; controls();
  message("Loading the seeded workcell…");
  try {
    frame = await api("reset", {task_id:el("task").value, seed:Number(el("seed").value),
      room:el("room").value || null, fault:el("fault").value});
    paint(); message("");
  } catch (error) { message(error.message, true); }
  finally { busy = false; controls(); }
}
async function step(mode, extra = {}) {
  if (busy || !frame || frame.done) return false;
  busy = true; controls();
  try {
    frame = await api("step", {episode_id:frame.episode_id, step:frame.step, mode, ...extra});
    paint(); message(""); return true;
  } catch (error) {
    running = false;
    message(error.message, true);
    return false;
  } finally { busy = false; controls(); }
}
el("case-form").onsubmit = (event) => { event.preventDefault(); reset(); };
el("preset").onchange = () => { if (el("preset").value !== "") selectSetup(presets[Number(el("preset").value)]); };
["task","seed","room","fault"].forEach((id) => el(id).oninput = () => { el("preset").value = ""; });
document.querySelectorAll("[data-view]").forEach((b) => b.onclick = () => { camera = b.dataset.view; renderCameras(); });
document.querySelectorAll("[data-mode]").forEach((b) => b.onclick = () => step(b.dataset.mode));
document.querySelectorAll("[data-jog]").forEach((b) => b.onclick = () => step("jog",
  {joint:el("joint").selectedIndex, direction:Number(b.dataset.jog)}));
el("swap").onclick = () => { goalExpanded = !goalExpanded; renderCameras(); };
el("once").onclick = () => step("policy");
el("run").onclick = async () => {
  const generation = ++playGeneration;
  if (running) { running = false; paint(); return; }
  running = true; paint();
  while (generation === playGeneration && running && !frame.done) {
    if (!await step("policy")) break;
    await new Promise((resolve) => setTimeout(resolve, 110));
  }
  if (generation === playGeneration) { running = false; paint(); }
};
async function init() {
  controls();
  try {
    catalog = await api("catalog"); buildForm();
    el("policy-note").textContent = catalog.policy_ready
      ? "The submitted controller targets bolt-to-tray. Check the action trace for holds on other tasks."
      : "Policy offline. Start python3 -m evaluation.playground_policy and reload. Manual controls are available.";
    frame = await api("state");
    if (!frame) {
      el("preset").value = "0"; selectSetup(presets[0]); await reset();
    } else { selectSetup(frame.case); paint(); message(""); }
  } catch (error) { message(error.message + " Reload when the local engine is ready.", true); }
}
init();
