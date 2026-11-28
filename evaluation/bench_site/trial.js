(() => {
  "use strict";
  const form = document.querySelector("#trial-form");
  if (!form || !["localhost", "127.0.0.1", "[::1]"].includes(location.hostname)) return;
  const output = document.querySelector("#trial-output");
  const button = form.querySelector('[type="submit"]') || form.querySelector("button");
  fetch("/api/planners/available").then(async response => {
    if (response.ok && (await response.json()).available === true) {
      form.hidden = false;
      button.disabled = false;
    }
  }).catch(() => {});
  form.addEventListener("submit", async event => {
    event.preventDefault();
    if (button.disabled || !form.reportValidity()) return;
    button.disabled = true;
    output.textContent = "Running the saved plan in the local simulator…";
    const seed = document.querySelector("#trial-seed").valueAsNumber;
    try {
      const response = await fetch("/api/planners/trial", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({
          planner: document.querySelector("#trial-planner").value,
          task: document.querySelector("#trial-task").value,
          seed
        })
      });
      const trial = await response.json();
      if (!response.ok) throw Error(trial.error || "Native trial failed.");
      output.textContent = [
        `${trial.model} · seed ${trial.seed} · ${trial.success ? "Completed" : "Incomplete"}`,
        trial.instruction,
        `Plan: ${trial.skills.join(" → ") || "Abstain"}`,
        `${trial.score.toFixed(2)} points · ${trial.steps} steps · ${trial.policy_s.toFixed(3)} s policy time`,
        trial.reason && `Controller diagnostic: ${trial.reason}`,
        `Full report: ${trial.report_path}`,
        `Rerun journal: ${trial.journal_path}`
      ].filter(Boolean).join("\n");
    } catch (error) {
      output.textContent = error.message;
    } finally {
      button.disabled = false;
    }
  });
})();
