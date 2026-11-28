"use strict";
const $ = (id) => document.getElementById(id);
const query = new URLSearchParams(location.search);
const state = {
  connected: false,
  busy: false,
  suites: [],
  runs: [],
  local: [],
  selected: query.get("run"),
  compare: query.get("compare") || "",
  download: null,
  catalogLoaded: false,
};
const taskNames = {
  bolt_to_tray: "Bolt to tray",
  bolt_and_nut_to_fixture: "Bolt + nut to fixture",
  local_smaller_bolt_selection: "Shorter bolt selection",
  local_nut_before_bolt: "Nut before bolt",
  local_washer_over_standing_bolt: "Washer over standing bolt",
  local_washer_before_bolt: "Washer before bolt in bore",
};
const candidateNames = {
  vision_ik: "Camera + IK scripted policy",
  hold: "Hold · environment check",
};
const fallbackSuites = [
  {
    id: "smoke",
    name: "Environment smoke",
    description:
      "Two public tasks, seed 0, capped at 16 steps. Checks the runtime and action contract.",
    cases: 2,
  },
  {
    id: "public",
    name: "Full public baseline",
    description:
      "Both public tasks at seed 0. Each episode can use 1,200 control steps.",
    cases: 2,
  },
  {
    id: "quick",
    name: "Quick comparison bank",
    description:
      "Four fixed seeds on each public task. Eight full-length episodes.",
    cases: 8,
  },
];

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}
function number(value, digits = 1) {
  return typeof value === "number" && Number.isFinite(value)
    ? value.toFixed(digits)
    : "—";
}
function taskName(task) {
  return taskNames[task] || task;
}
function sumEntries(value) {
  if (Number.isFinite(value)) return value;
  if (!value || typeof value !== "object") return 0;
  return Object.values(value).reduce((sum, item) => sum + sumEntries(item), 0);
}
function runTitle(run) {
  return (
    run.title ||
    candidateNames[run.candidate] ||
    (run.suite ? run.suite.replaceAll("_", " ") : "Public practice report")
  );
}
function timestamp(value) {
  const date = new Date(value);
  return value && !Number.isNaN(date.valueOf())
    ? date.toLocaleString(undefined, {
        month: "short",
        day: "numeric",
        hour: "2-digit",
        minute: "2-digit",
      })
    : "Saved report";
}
function notice(message, error = false) {
  $("notice").hidden = !message;
  $("notice").textContent = message;
  $("notice").classList.toggle("error", error);
}
function validateReport(report) {
  if (
    !report ||
    typeof report !== "object" ||
    !Array.isArray(report.episodes) ||
    !report.episodes.length ||
    !report.episodes.every(
      (row) =>
        row &&
        typeof row.task === "string" &&
        Number.isInteger(row.seed) &&
        Number.isFinite(row.steps) &&
        (row.score === null || Number.isFinite(row.score)),
    )
  ) {
    throw new Error(
      "Choose an official practice report.json containing episode task, seed, steps and score fields.",
    );
  }
  return report;
}
function allRuns() {
  return [...state.local, ...state.runs];
}
function currentRun() {
  return allRuns().find((run) => run.id === state.selected);
}
function populateSuites(suites) {
  const previous = $("suite").value;
  state.suites = suites.length ? suites : fallbackSuites;
  $("suite").replaceChildren(
    ...state.suites.map((suite) => {
      const option = element("option", "", suite.name);
      option.value = suite.id;
      return option;
    }),
  );
  if (state.suites.some((suite) => suite.id === previous))
    $("suite").value = previous;
  renderSuite();
}
function renderSuite() {
  const suite = state.suites.find((item) => item.id === $("suite").value);
  $("suite-description").textContent =
    suite?.description || "Choose a test suite.";
  const cases = Array.isArray(suite?.cases) ? suite.cases.length : suite?.cases;
  $("suite-cases").textContent = cases ?? "—";
}
function renderConnection() {
  $("rail-mode").textContent = state.connected
    ? "Local runner connected"
    : "Report review";
  $("rail-dot").classList.toggle("live", state.connected);
  $("connection").textContent = state.connected
    ? state.busy
      ? "Runner busy"
      : "Local runner ready"
    : "Hosted review";
  $("connection").classList.toggle("live", state.connected);
  $("execution-mode").textContent = state.connected
    ? state.execution
    : "Report review";
  $("live-playground").hidden = !state.connected;
  $("demo-catalog").hidden = !state.connected;
  $("transfer-scorecard").hidden = !state.runs.some((run) => run.id === "local-transfer-v1");
  $("runner-note").textContent = state.connected
    ? "Runs execute on this machine. Local practice uses no EngineExchange submission slot."
    : "Import reports or review published results here. Start the local console on your Mac to launch benchmarks.";
  $("run-button").disabled =
    !state.connected || state.busy || !$("suite").value;
  $("run-button").querySelector("span").textContent = state.busy
    ? "Benchmark running"
    : state.connected
      ? "Start benchmark"
      : "Local runner required";
}
function metric(label, value, detail) {
  const node = element("div", "metric");
  node.append(
    element("div", "metric-label", label),
    element("div", "metric-value", value),
    element("div", "metric-detail", detail),
  );
  return node;
}
function taskMeans(report) {
  const groups = new Map();
  for (const row of report.episodes) {
    if (!groups.has(row.task)) groups.set(row.task, []);
    groups.get(row.task).push(Number.isFinite(row.score) ? row.score : 0);
  }
  return new Map(
    [...groups].map(([task, scores]) => [
      task,
      scores.reduce((a, b) => a + b, 0) / scores.length,
    ]),
  );
}
function renderChart(report) {
  const means = taskMeans(report);
  const compared = allRuns().find((run) => run.id === state.compare)?.report;
  const compatible = compared && compatibleCases(report, compared);
  const paired = compatible ? taskMeans(compared) : new Map();
  $("comparison-note").hidden = !compared;
  if (compared) $("comparison-note").textContent = compatible
    ? "Both reports use the same public task and seed panel. See the recorded runtime settings below."
    : "These reports use different cases or runtime settings. A paired score delta is unavailable.";
  const scale = Math.max(100, ...means.values(), ...paired.values());
  $("score-chart").replaceChildren();
  for (const [task, value] of means) {
    const row = element("div", "score-row");
    row.append(element("span", "", taskName(task)));
    const track = element("div", "score-track");
    const fill = element("div", "score-fill");
    fill.style.width = `${Math.max(0, (value / scale) * 100)}%`;
    track.append(fill);
    const score = element("span", "score-value", number(value));
    if (paired.has(task)) {
      const other = paired.get(task);
      const marker = element("span", "compare-marker");
      marker.style.left = `${Math.min(99.5, Math.max(0, (other / scale) * 100))}%`;
      track.append(marker);
      const delta = value - other;
      score.append(
        element(
          "span",
          "score-delta",
          `${delta > 0 ? "+" : ""}${number(delta)} delta`,
        ),
      );
      row.title = `${taskName(task)} mean ${number(value)}; comparison mean ${number(other)}`;
    }
    row.append(track, score);
    $("score-chart").append(row);
  }
}
function compatibleCases(report, reference) {
  const caseKey = (row) => JSON.stringify([row.task, row.seed, row.room ?? null]);
  if (!report.protocol || !reference.protocol) return false;
  const referenceByCase = new Map(reference.episodes.map((row) => [caseKey(row), row]));
  if (referenceByCase.size !== report.episodes.length || referenceByCase.size !== reference.episodes.length ||
      new Set(report.episodes.map(caseKey)).size !== report.episodes.length) return false;
  if (!report.episodes.every((row) => {
    const match = referenceByCase.get(caseKey(row));
    if (!match) return false;
    return ["reset_cameras_sha256", "initial_observation_sha256", "initial_physics_sha256"].every((field) =>
      row[field] === undefined || match[field] === undefined ||
      JSON.stringify(row[field]) === JSON.stringify(match[field]));
  })) return false;
  return ["execution", "pack", "max_steps", "profile", "room", "camera_configuration", "timing", "act_budget_s",
    "engine", "modal_sandbox", "platform", "runtime_image", "suite_sha256"].every((field) =>
    JSON.stringify(report.protocol[field] ?? null) === JSON.stringify(reference.protocol[field] ?? null));
}
function renderTransfer(report) {
  const panel = $("transfer-context");
  const transfer = report.transfer;
  panel.hidden = !transfer;
  $("transfer-diagnostics").hidden = report.report_kind !== "local_transfer";
  if (!transfer) return;
  const usage = transfer.usage;
  panel.replaceChildren(
    element("strong", "", "Local transfer estimate"),
    element("span", "", `Public mean ${number(transfer.public_mean, 2)} · held-out mean ${number(transfer.held_out_mean, 2)}. Public tasks count 25% and authored held-out tasks count 75%.`),
    element("span", "", `Public completions ${transfer.public_solved}/${transfer.public_gate_target}. New trained candidates need 8/8 on untouched confirmation layouts.`),
    element("span", "", `Measured peak overlap ${usage.overlapping_workers_peak} workers · ${number(usage.worker_window_wall_seconds, 1)} s worker window.` +
      (Number.isFinite(usage.reserved_cpu_core_seconds) ? ` ${number(usage.reserved_cpu_core_seconds, 1)} reserved CPU-core seconds.` : "")),
  );
  const list = element("ul", "transfer-task-scores");
  for (const task of transfer.tasks) {
    list.append(element("li", "",
      `${taskName(task.task)} · ${task.segment === "public" ? "Public" : "Held-out"} ×${task.weight} · ${number(task.score, 2)} points · ${task.solved}/${task.repetitions} solved`));
  }
  panel.append(list);
}
function transferDiagnostics(row) {
  const cell = element("td");
  const details = element("details");
  const stage = row.diagnostics?.stage;
  const reason = row.diagnostics?.reason;
  const summary = [row.terminal?.replaceAll("_", " "), stage, reason].filter(Boolean).join(" · ");
  const force = row.safety_peaks?.tcp_force_n;
  const stop = row.counterfactual_dynamic_stop;
  const actual = row.enforced_protective_stop;
  details.append(
    element("summary", "", summary || "Episode diagnostics"),
    element("p", "", `${row.room?.replaceAll("_", " ")} · wall ${number(row.episode_wall_s, 2)} s · ${row.arm_motion_steps ?? "—"} arm-motion steps.`),
    element("p", "", `Act p95 ${number(row.act?.p95_ms, 1)} ms · peak force ${number(force, 1)} N.`),
    element("p", "", stop
      ? `Diagnostic dynamic stop at step ${stop.step} · ${stop.limit} ${number(stop.value, 2)}. Scored run records the notice and continues.`
      : "Dynamic thresholds stayed within limits."),
  );
  if (actual) details.append(element("p", "", `Enforced protective stop at step ${actual.step} · ${actual.limit}.`));
  cell.append(details);
  return cell;
}
function renderReport(report, run) {
  const rows = report.episodes;
  const complete = rows.filter((row) => row.success === true).length;
  const finished = rows.filter((row) => !row.failure_code).length;
  const expected = report.expected_cases ?? run.progress?.total ?? rows.length;
  const calls = rows.reduce((sum, row) => sum + (row.act?.calls || 0), 0);
  const time = rows.reduce((sum, row) => sum + (row.act?.total_s || 0), 0);
  const clamps = rows.reduce((sum, row) => sum + sumEntries(row.clamps), 0);
  $("metrics").replaceChildren(
    metric(
      "Episodes finished",
      `${finished} / ${expected}`,
      run.suite === "smoke" ? "16-step environment check" : `${rows.length - finished} runner failures`,
    ),
    metric(
      "Tasks solved",
      `${complete} / ${rows.length}`,
      report.report_kind === "public_diagnostic_summary"
        ? `${report.strict_successes ?? 0} strict passes`
        : `${number((complete / rows.length) * 100, 0)}% task success`,
    ),
    metric(
      report.report_kind === "local_transfer" ? "Weighted local estimate" :
        report.report_kind ? "Diagnostic mean score" : "Reported mean score",
      number(report.total, 2),
      report.report_kind === "local_transfer" ? "Engine v2 · 6 task means" : report.report_kind
        ? "Public diagnostic summary"
        : report.scorer || "Practice report",
    ),
    metric(
      "Recorded act time",
      `${number(time, 3)} s`,
      `${calls} policy calls`,
    ),
    metric(
      "Clamped steps",
      rows.some((row) => row.clamps !== undefined) ? number(clamps, 0) : "—",
      `${rows.reduce((sum, row) => sum + (row.steps || 0), 0).toLocaleString()} control steps`,
    ),
  );
  const diagnostic = report.report_kind === "public_diagnostic_summary";
  renderTransfer(report);
  $("diagnostic-context").hidden = !diagnostic;
  if (diagnostic) {
    const coverage = `${report.completed_cases ?? rows.length} / ${report.expected_cases ?? "—"} configured cases`;
    const protocol = report.protocol_modified
      ? `Capped diagnostic${Number.isFinite(report.max_steps) ? ` · ${report.max_steps}-step limit` : ""}`
      : report.full_suite
        ? "Configured cases complete"
        : "Partial case coverage";
    $("diagnostic-context").replaceChildren(
      element(
        "strong",
        "",
        `${report.suite === "pressure_screen" ? "Pressure screen" : "Pressure diagnostic"} · ${protocol}`,
      ),
      element(
        "span",
        "",
        `${coverage}. ${report.strict_successes ?? 0} strict passes. ${report.strict_suite_pass === true ? "All strict suite gates passed." : "Strict suite pass has not been established."}`,
      ),
    );
  }
  const options = allRuns().filter((item) => item.report && item.id !== run.id);
  if (!options.some((item) => item.id === state.compare)) state.compare = "";
  $("compare-run").replaceChildren(
    new Option("No comparison", ""),
    ...options.map((item) => new Option(runTitle(item), item.id)),
  );
  $("compare-run").value = state.compare;
  renderChart(report);
  $("episode-rows").replaceChildren(
    ...rows.map((row) => {
      const tr = element("tr");
      const outcome =
        row.failure_code || (row.success ? "Solved" : "Goal unmet");
      tr.append(
        element("td", "", taskName(row.task)),
        element("td", "", String(row.seed)),
      );
      const statusCell = element("td");
      statusCell.append(
        element(
          "span",
          `outcome ${row.failure_code ? "failure" : row.success ? "success" : ""}`,
          outcome,
        ),
      );
      tr.append(
        statusCell,
        element("td", "", number(row.score, 2)),
        element(
          "td",
          "",
          Number.isFinite(row.steps) ? row.steps.toLocaleString() : "—",
        ),
        element("td", "", number(row.act?.calls, 0)),
        element("td", "", `${number(row.act?.total_s, 3)} s`),
        element("td", "", row.clamps === undefined ? "—" : number(sumEntries(row.clamps), 0)),
      );
      const cameras = element("td", "", "—");
      if (row.replay_id && state.connected) {
        const replay = element("a", "text-link", "Replay");
        replay.href = `practice-replay.html?run=${encodeURIComponent(run.id)}&episode=${encodeURIComponent(row.replay_id)}`;
        cameras.replaceChildren(replay);
      }
      tr.append(cameras);
      if (report.report_kind === "local_transfer") tr.append(transferDiagnostics(row));
      return tr;
    }),
  );
  const provenance = report.provenance || {};
  const protocol = report.protocol || {};
  const fields = [
    ["Execution", protocol.execution],
    ["Participant pack", protocol.pack],
    ["GPU", protocol.gpu],
    ["Modal app", protocol.modal_app],
    ["Modal sandbox", protocol.modal_sandbox],
    ["Suite SHA-256", protocol.suite_sha256],
    ["Worker image", protocol.runtime_image],
    ["Case seeds", protocol.seeds?.join(", ")],
    ["Case room", protocol.room || (protocol.profile ? "Assigned by seed" : null)],
    ["Step limit", protocol.max_steps],
    ["Cameras", protocol.camera_configuration],
    ["Engine build", protocol.engine ? JSON.stringify(protocol.engine) : null],
    ["Act timing method", protocol.timing],
    [
      "Policy commit",
      provenance.git_sha || report.source_commit || run.source_commit,
    ],
    ["Model revision", provenance.hf_sha],
    ["Model snapshot", provenance.model_snapshot],
    ["Weights manifest SHA-256", provenance.weights_manifest_sha256],
    ["Geometric base", provenance.geometric_base],
    [
      "Image digest",
      provenance.image_platform_digest || report.image_platform_digest,
    ],
    ["Source tree", provenance.tree_sha256],
    [
      "Reported act budget",
      Number.isFinite(protocol.act_budget_s ?? report.act_budget_s) ? `${protocol.act_budget_s ?? report.act_budget_s} s` : null,
    ],
    [
      "Policy readiness",
      Number.isFinite(report.startup?.readyz_s)
        ? `${report.startup.readyz_s} s`
        : null,
    ],
  ];
  $("provenance-values").replaceChildren(
    ...fields.flatMap(([label, value]) => [
      element("dt", "", label),
      element("dd", "", value || "Unavailable in this report"),
    ]),
  );
  $("report-label").textContent =
    typeof report.label === "string"
      ? report.label
      : diagnostic
        ? "This summary aggregates public diagnostic cases and strict operational gates. Original per-group practice reports retain the official scoring output."
        : "Review the report settings and runtime provenance before comparing candidates.";
}
function renderHistory() {
  const runs = allRuns();
  $("history-count").textContent =
    `${runs.length} saved ${runs.length === 1 ? "run" : "runs"}`;
  $("history-list").replaceChildren(
    ...(runs.length
      ? runs.map((run) => {
          const button = element(
            "button",
            `history-item ${run.id === state.selected ? "selected" : ""}`,
          );
          button.type = "button";
          button.setAttribute(
            "aria-pressed",
            String(run.id === state.selected),
          );
          const info = element("span");
          info.append(
            element("strong", "", runTitle(run)),
            element(
              "small",
              "",
              `${timestamp(run.created_at)} · ${run.report?.episodes?.length ?? run.progress?.total ?? "—"} cases`,
            ),
          );
          const score = element(
            "span",
            "history-score",
            run.report ? number(run.report.total, 2) : "—",
          );
          score.append(element("small", "", run.status || "Saved"));
          button.append(info, score);
          button.addEventListener("click", () => {
            state.selected = run.id;
            render();
          });
          return button;
        })
      : [element("p", "muted", "Saved runs will appear here.")]),
  );
}
function render() {
  renderConnection();
  renderHistory();
  const run = currentRun();
  const report = run?.report;
  $("report-content").hidden = !report;
  $("empty-results").hidden = Boolean(report || run);
  $("run-subtitle").textContent = run
    ? `${runTitle(run)} · ${timestamp(run.created_at)}`
    : "Select a saved run or import an official report.";
  $("download-report").hidden = !report;
  if (state.download) URL.revokeObjectURL(state.download);
  state.download = report
    ? URL.createObjectURL(
        new Blob([JSON.stringify(report, null, 2)], {
          type: "application/json",
        }),
      )
    : null;
  if (state.download) $("download-report").href = state.download;
  $("run-state").hidden = !run || Boolean(report && !run.error);
  if (run) {
    const progress =
      run.progress && typeof run.progress === "object"
        ? `${run.progress.completed ?? 0} / ${run.progress.total ?? "—"} cases`
        : "";
    $("run-state").textContent =
      run.error ||
      (run.status === "running"
        ? `Benchmark running. ${progress}. The engine executes episodes in sequence.`
        : `Run ${run.status || "saved"}. ${progress}`);
    $("run-state").classList.toggle("failed", Boolean(run.error));
  }
  $("job-log").hidden = !run?.log_tail;
  $("log-output").textContent = Array.isArray(run?.log_tail)
    ? run.log_tail.join("\n")
    : run?.log_tail || "";
  if (report) renderReport(report, run);
}
async function loadCatalog() {
  if (state.catalogLoaded) return;
  state.catalogLoaded = true;
  let catalog;
  try {
    const response = await fetch("data/catalog.json", { cache: "no-store" });
    if (response.ok) catalog = await response.json();
  } catch {
    /* Report import works without a catalog. */
  }
  const entries = Array.isArray(catalog?.runs)
    ? catalog.runs
    : [
        {
          id: "published-baseline",
          title: "Scripted baseline · public seed 0",
          path: "data/baseline.json",
        },
      ];
  for (const item of entries) {
    try {
      if (
        typeof item.path !== "string" ||
        /^(?:[a-z]+:|\/)/i.test(item.path) ||
        item.path.split("/").includes("..")
      )
        continue;
      const response = await fetch(item.path, { cache: "no-store" });
      if (!response.ok) continue;
      const report = validateReport(await response.json());
      state.local.push({
        id: `published-${item.id}`,
        title: item.title || "Published report",
        report,
        status: "Published",
        source_commit: report.provenance?.git_sha,
      });
    } catch {
      /* A missing published file does not block local imports. */
    }
  }
}
async function refresh() {
  const localHost = ["localhost", "127.0.0.1", "[::1]"].includes(
    location.hostname,
  );
  try {
    if (!localHost) throw new Error("Hosted review mode");
    const response = await fetch("api/state", { cache: "no-store" });
    if (!response.ok) throw new Error("Runner unavailable");
    const payload = await response.json();
    if (!Array.isArray(payload.runs) || !Array.isArray(payload.suites))
      throw new Error("Runner unavailable");
    const firstConnection = !state.connected;
    state.connected = true;
    state.busy = Boolean(payload.busy);
    state.execution = payload.execution || "Local Docker";
    state.runs = payload.runs;
    populateSuites(payload.suites);
    if (Array.isArray(payload.candidates) && payload.candidates.length) {
      const chosen = $("candidate").value;
      $("candidate").replaceChildren(
        ...payload.candidates.map(
          (candidate) =>
            new Option(
              candidate.name || candidateNames[candidate.id] || candidate.id,
              candidate.id,
            ),
        ),
      );
      if (firstConnection && payload.candidates.some((candidate) => candidate.id === "release"))
        $("candidate").value = "release";
      else if (payload.candidates.some((candidate) => candidate.id === chosen))
        $("candidate").value = chosen;
    }
    $("last-sync").textContent =
      `Local runner refreshed ${new Date().toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" })}`;
  } catch {
    state.connected = false;
    state.busy = false;
    if (!state.suites.length) populateSuites(fallbackSuites);
    await loadCatalog();
    $("last-sync").textContent =
      "Imported reports stay in this browser session.";
  }
  if (!allRuns().some((run) => run.id === state.selected))
    state.selected = allRuns()[0]?.id || null;
  render();
}
$("scene-task").addEventListener("change", updateScene);
for (const button of document.querySelectorAll("[data-camera]"))
  button.addEventListener("click", () => {
    for (const sibling of document.querySelectorAll("[data-camera]")) {
      sibling.classList.toggle("selected", sibling === button);
      sibling.setAttribute("aria-pressed", String(sibling === button));
    }
    updateScene();
  });
function updateScene() {
  const view = document.querySelector("[data-camera].selected").dataset.camera;
  const task = $("scene-task").value;
  $("scene-frame").src = `assets/${task}-${view}.jpg`;
  $("scene-frame").alt =
    `${view} camera nominal goal for ${task === "0" ? "bolt to tray" : "bolt and nut to fixture"} from the supplied public MuJoCo environment`;
  $("camera-name").textContent = view;
}
$("suite").addEventListener("change", () => {
  renderSuite();
  renderConnection();
});
$("compare-run").addEventListener("change", () => {
  state.compare = $("compare-run").value;
  const run = currentRun();
  if (run?.report) renderChart(run.report);
});
$("report-file").addEventListener("change", async (event) => {
  const failures = [];
  let imported = 0;
  for (const file of event.target.files) {
    try {
      if (file.size > 20 * 1024 * 1024) throw new Error("File exceeds 20 MB.");
      const report = validateReport(JSON.parse(await file.text()));
      const run = {
        id: `file-${Date.now()}-${state.local.length}`,
        title: file.name,
        status: "Imported",
        report,
        created_at: new Date().toISOString(),
      };
      state.local.unshift(run);
      state.selected = run.id;
      imported++;
    } catch (error) {
      failures.push(`${file.name} — ${error.message}`);
    }
  }
  notice(
    failures.length
      ? failures.join(" ")
      : `${imported} ${imported === 1 ? "report imported" : "reports imported"}. Files are processed in this browser.`,
    failures.length > 0,
  );
  event.target.value = "";
  render();
});
$("run-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!state.connected || state.busy) return;
  $("run-button").disabled = true;
  notice("Starting the selected benchmark.");
  try {
    const response = await fetch("api/runs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        suite: $("suite").value,
        candidate: $("candidate").value,
      }),
    });
    const payload = await response.json();
    if (!response.ok)
      throw new Error(
        payload.error || `Runner returned HTTP ${response.status}`,
      );
    if (payload.run?.id) {
      state.selected = payload.run.id;
      state.runs.unshift(payload.run);
    }
    notice("Benchmark started. You can review saved reports while it runs.");
    await refresh();
  } catch (error) {
    notice(`Could not start the benchmark. ${error.message}`, true);
    renderConnection();
  }
});
refresh();
setInterval(() => {
  if (state.connected && !document.hidden) refresh();
}, 4000);
