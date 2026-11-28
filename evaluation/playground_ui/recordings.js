"use strict";
const el = (id) => document.getElementById(id);
const variants = {clean:"Clean", delayed_close:"Delayed close", missed_grasp:"Missed grasp", blocked_grasp:"Blocked grasp", missed_grasp_retry:"Missed grasp + assisted retry"};
let catalog = [], selected = {}, rows = {}, generation = 0;
const cache = new Map();
function option(select, value, label) {
  const item = document.createElement("option"); item.value = value; item.textContent = label; select.append(item);
}
async function get(path) {
  const response = await fetch("/api/recordings" + path);
  if (!response.ok) throw Error("This recording is unavailable.");
  return response.json();
}
function notice(text) {
  el("review-status").textContent = text;
  el("review-status").hidden = !text;
}
function jumpStep(test) {
  const matches = Object.values(rows).map((trial) => trial.findIndex(test)).filter((n) => n >= 0);
  return matches.length ? Math.min(...matches) : -1;
}
function checkpoints() {
  const retries = Object.values(selected).map((trial) => trial.assisted_retry_at).filter(Number.isInteger);
  return {injection:jumpStep(row => row.injected), retry:retries.length ? Math.min(...retries) : -1,
    target:jumpStep(row => row.segment === "recovery" && row.imitation_ok)};
}
function showStep() {
  const step = Number(el("scrub").value), camera = el("camera").value;
  el("counter").textContent = step + " / " + el("scrub").max;
  el("back").disabled = step === 0; el("next").disabled = step === Number(el("scrub").max);
  for (const [side, trial] of Object.entries(selected)) {
    const row = rows[side][step], image = el("image-" + side), ended = el("ended-" + side), info = el("info-" + side);
    image.hidden = !row; ended.hidden = Boolean(row); info.replaceChildren();
    if (!row) { ended.textContent = "Trial ended after " + trial.outcome.step + " steps"; continue; }
    image.src = "/api/recordings/" + trial.id + "/" + camera + "/" + step;
    image.alt = variants[trial.variant] + ", " + camera + " camera at step " + step;
    const headline = document.createElement("strong"), detail = document.createElement("span");
    const eligible = row.imitation_ok ? (row.segment === "recovery" ? "Corrective imitation target" : "Eligible imitation target") : "Excluded from imitation";
    headline.textContent = [row.stage, row.segment, row.injected ? "injected action" : ""].filter(Boolean).join(" · ");
    detail.textContent = eligible + " · gripper measured " + row.gripper.toFixed(2) + ", commanded " + row.gripper_sent.toFixed(2);
    info.append(headline, detail);
  }
}
function seek(value) { el("scrub").value = value; showStep(); }
async function loadPair() {
  const current = ++generation;
  notice("Loading trial labels…");
  const trials = catalog.filter(t => t.parent_id === el("parent").value);
  const matched = {};
  for (const side of ["a","b"]) {
    const id = el("variant-" + side).value;
    if (id && (side === "a" || id !== matched.a.id)) matched[side] = trials.find(t => t.id === id);
  }
  try {
    const pairs = await Promise.all(Object.entries(matched).map(async ([side, trial]) => {
      if (!cache.has(trial.id)) cache.set(trial.id, await get("/" + trial.id));
      return [side, cache.get(trial.id)];
    }));
    if (current !== generation) return;
    selected = matched; rows = Object.fromEntries(pairs);
    el("trial-b").hidden = trials.length === 1;
    el("trial-grid").classList.toggle("single", trials.length === 1);
    for (const [side,trial] of Object.entries(matched)) {
      el("outcome-"+side).textContent = (trial.outcome.success ? "Completed" : "Failed") + " · " + trial.outcome.score.toFixed(2) + " pts";
    }
    el("split").textContent = matched.a.split + " split · " + trials.length + (trials.length === 1 ? " trial" : " trials");
    el("scrub").max = Math.max(...pairs.map(([, list]) => list.length)) - 1;
    const jumps = checkpoints();
    for (const [id, target] of Object.entries(jumps)) {
      el(id).disabled = target < 0;
      el(id).onclick = () => seek(target);
    }
    showStep(); notice("");
  } catch (err) { if (current === generation) notice(err.message); }
}
function chooseParent() {
  const trials = catalog.filter(t => t.parent_id === el("parent").value);
  for (const side of ["a","b"]) {
    const select = el("variant-" + side); select.replaceChildren();
    trials.forEach(t => option(select,t.id,variants[t.variant]));
  }
  const first = trials.find(t=>t.variant==="missed_grasp") || trials[0];
  const second = trials.find(t=>t.variant==="missed_grasp_retry") || trials.find(t=>t.id!==first.id);
  el("variant-a").value = first.id; el("variant-b").value = second?.id || "";
  el("scrub").value = 0; loadPair();
}
function changeVariant(side) {
  const other = side === "a" ? "b" : "a";
  if (el("variant-"+side).value === el("variant-"+other).value) {
    const options = Array.from(el("variant-"+other).options);
    const different = options.find(o => o.value !== el("variant-"+side).value);
    el("variant-"+other).value = different?.value || "";
  }
  loadPair();
}
el("parent").onchange = chooseParent;
["a","b"].forEach(side => el("variant-"+side).onchange = () => changeVariant(side));
el("scrub").oninput = showStep; el("camera").onchange = showStep;
el("back").onclick = () => seek(Number(el("scrub").value)-1); el("next").onclick = () => seek(Number(el("scrub").value)+1);
(async () => {
  try {
    catalog = await get("");
    if (!catalog.length) { notice("No capture files found in .local/playground/data-v1 on this machine."); return; }
    const parents = new Map(catalog.map(t=>[t.parent_id,t.seed]));
    parents.forEach((seed,id) => option(el("parent"),id,String(seed)));
    const preferred = catalog.find(t=>t.variant==="missed_grasp_retry");
    el("parent").value = preferred?.parent_id || catalog[0].parent_id;
    el("review").hidden = false; chooseParent();
  } catch (err) { notice(err.message); }
})();
