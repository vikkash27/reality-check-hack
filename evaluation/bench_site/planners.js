"use strict";
const byId = id => document.getElementById(id);
let report;
function node(tag, value) {
  const element = document.createElement(tag);
  element.textContent = value;
  return element;
}
function status(message, error = false) {
  byId("status").textContent = message;
  byId("status").classList.toggle("error", error);
}
function displayCases() {
  const planner = report.planners[Number(byId("planner").value)];
  const rows = planner.rows.filter(row => !byId("misses").checked || !row.correct);
  byId("cases").replaceChildren(...rows.map(row => {
    const card = document.createElement("article");
    card.append(node("h3", row.instruction));
    if (row.scene_description) card.append(node("p", row.scene_description));
    const plan = skills => skills.length ? skills.join(" → ") : "Abstain";
    card.append(node("p", "Planner chose: " + plan(row.skills)), node("small",
      (row.correct ? "Matched" : "Missed") + " · Accepted: " + row.accepted_skills.map(plan).join(" or ")));
    return card;
  }));
  if (!rows.length) byId("cases").append(node("p", "All plans matched."));
}
function render(value) {
  if (!Number.isInteger(value?.cases) || value.cases < 1 || !Array.isArray(value.planners) || !value.planners.length)
    throw Error("Choose a scored planner comparison JSON.");
  for (const p of value.planners) {
    if (typeof p.model !== "string" || p.summary?.total !== value.cases || p.rows?.length !== value.cases ||
        !p.rows.every(r => typeof r?.instruction === "string" && Array.isArray(r.skills) && Array.isArray(r.accepted_skills) && r.accepted_skills.every(Array.isArray)))
      throw Error("The selected report has incomplete planner results.");
  }
  report = value;
  byId("case-count").textContent = value.cases + " cases";
  byId("summary").replaceChildren();
  byId("planner").replaceChildren();
  value.planners.forEach((p, i) => {
    const row = document.createElement("tr");
    const s = p.summary;
    const timing = s.latency_samples ? Number(s.latency_p50_ms).toPrecision(2) + " ms" : "Unmeasured";
    row.append(...[p.model, s.correct + " / " + s.total, s.abstained, timing].map(v => node("td", v)));
    byId("summary").append(row);
    byId("planner").add(new Option(p.model + " · " + p.revision, String(i)));
  });
  displayCases();
}
async function checked(url, options) {
  const response = await fetch(url, options);
  if (!response.headers.get("Content-Type")?.includes("application/json")) throw Error("This view requires the local benchmark server to score responses.");
  const value = await response.json();
  if (!response.ok) throw Error(value.error || "Could not read the benchmark.");
  return value;
}
byId("misses").onchange = byId("planner").onchange = displayCases;
byId("import-scored").onchange = async event => {
  try { const file = event.target.files[0]; if (!file) return; render(JSON.parse(await file.text())); status("Opened " + file.name); }
  catch (error) { status(error.message, true); } finally { event.target.value = ""; }
};
byId("predictions").onchange = async event => {
  try {
    const files = Array.from(event.target.files);
    if (!files.length) return;
    if (files.length > 12 || files.reduce((n, f) => n + f.size, 0) > 512000) throw Error("Choose up to 12 response files, totalling at most 500 KB.");
    // Keep raw JSON intact so the server can detect duplicate fields.
    const submissions = await Promise.all(files.map(f => f.text()));
    render(await checked("/api/planners/score", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(submissions)}));
    status("Scored " + files.length + " response file(s) against the local reference.");
  } catch (error) { status(error.message, true); } finally { event.target.value = ""; }
};
byId("save").onclick = () => {
  if (!report) return;
  const url = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2)], {type:"application/json"}));
  const link = document.createElement("a"); link.href = url; link.download = report.suite + "-comparison.json"; link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
};
checked("data/planner-comparison.json").then(render).catch(e => status(e.message, true));
if (["127.0.0.1", "localhost"].includes(location.hostname))
  checked("/api/planners/available").then(v => { byId("score-label").hidden = !v.available; byId("washer-review").hidden = !v.washer_review; }).catch(() => {});
checked("data/planner-trials.json").then(trials => {
  for (const trial of trials) {
    const item = document.createElement("article");
    const title = document.createElement("a"); title.href = trial.evidence; title.textContent = trial.policy;
    item.append(title, node("p", trial.result), node("small", trial.protocol)); byId("trial-results").append(item);
  }
}).catch(e => { byId("trial-results").textContent = e.message; });

byId("pair-step").onchange = event => {
  const step = event.target.value;
  byId("pair-win").src = "assets/washer-pair/10005-" + step + ".jpg";
  byId("pair-miss").src = "assets/washer-pair/10009-" + step + ".jpg";
};

checked("data/paired-policy-bank.json").then(bank => {
  if (!bank.paired_cases?.length) return;
  byId("paired-count").textContent = bank.completed_pairs + " / " + bank.expected_pairs + " matched cases";
  byId("paired-protocol").textContent = "Full native GPU rollouts on identical starting observations and physics states. Values are the organiser’s episode scores.";
  for (const pair of bank.paired_cases) {
    const tr = document.createElement("tr");
    const task = pair.task === "bolt_to_tray" ? "Bolt or washer to tray" : "Bolt and nut to fixture";
    tr.append(...[task, pair.seed, pair.hybrid.toFixed(2), pair.flux_v1.toFixed(2)].map(v => node("td", v)));
    byId("paired-rows").append(tr);
  }
  byId("paired-bank").hidden = false;
}).catch(() => {});
