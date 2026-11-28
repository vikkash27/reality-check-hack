"use strict";
const $ = (id) => document.getElementById(id);
const roles = ["wrist", "left", "right"];
const query = new URLSearchParams(location.search);
const run = query.get("run") || "";
const episode = query.get("episode") || "";
const endpoint = `api/replay/${encodeURIComponent(run)}/${encodeURIComponent(episode)}`;
const current = new Map();
let steps = [];
let timer = null;

function makeViews(container, group) {
  for (const role of roles) {
    const figure = document.createElement("figure");
    const label = document.createElement("figcaption");
    label.textContent = role;
    const img = document.createElement("img");
    img.alt = `${group} ${role} camera`;
    img.width = 640;
    img.height = 360;
    img.addEventListener("error", () => {
      $("status").textContent = "A captured camera frame could not be read.";
      $("status").hidden = false;
    });
    figure.append(label, img);
    $(container).append(figure);
    if (group === "goal") img.src = `${endpoint}/goal-${role}.jpg`;
    else current.set(role, img);
  }
}

function show(index) {
  const step = steps[index];
  $("timeline").value = index;
  $("step").value = `Step ${step} · ${(step / 20).toFixed(2)} s`;
  for (const [role, image] of current) image.src = `${endpoint}/${step}-${role}.jpg`;
}

function pause() {
  clearTimeout(timer);
  timer = null;
  $("play").textContent = "Play";
}

function advance() {
  const index = Number($("timeline").value);
  if (index >= steps.length - 1) return pause();
  timer = setTimeout(() => {
    show(index + 1);
    advance();
  }, (steps[index + 1] - steps[index]) * 50);
}

$("play").addEventListener("click", () => {
  if (timer !== null) return pause();
  if (Number($("timeline").value) === steps.length - 1) show(0);
  $("play").textContent = "Pause";
  advance();
});
$("timeline").addEventListener("input", () => {
  pause();
  show(Number($("timeline").value));
});
document.addEventListener("visibilitychange", () => {
  if (document.hidden) pause();
});

async function load() {
  if (!run || !episode) throw new Error("Select a replay from a practice report.");
  $("back").href = `./?run=${encodeURIComponent(run)}`;
  const response = await fetch(endpoint);
  if (!response.ok) throw new Error("Camera evidence is unavailable for this episode.");
  const record = await response.json();
  steps = record.frames;
  $("title").textContent = record.title;
  $("context").textContent = `${record.protocol.execution} · ${record.task.replaceAll("_", " ")} · seed ${record.seed}`;
  $("instruction").textContent = record.instruction;
  const score = Number.isFinite(record.score) ? `${record.score.toFixed(2)} points` : "Score unavailable";
  $("outcome").textContent = `${record.success ? "Solved" : "Goal unmet"} · ${score} · ${record.steps} control steps`;
  if (record.end_reason) $("outcome").textContent += ` · ${record.end_reason}`;
  makeViews("current", "current");
  makeViews("goal", "goal");
  $("timeline").max = steps.length - 1;
  $("play").disabled = steps.length < 2;
  const requestedStep = Number(query.get("step"));
  const firstMatch = steps.findIndex((step) => step >= requestedStep);
  const start = Number.isFinite(requestedStep) && requestedStep > 0
    ? (firstMatch < 0 ? steps.length - 1 : firstMatch)
    : 0;
  show(start);
  $("status").hidden = true;
  $("evidence").hidden = false;
}
load().catch((error) => { $("status").textContent = error.message; });
