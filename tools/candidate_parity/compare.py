"""Check a completed replay against the frozen release's original eight AMD64 journals."""
import argparse
import json
from pathlib import Path

from tools.candidate_parity.gate import RUNTIME, INCUMBENT, identity

TERMINALS = Path(__file__).with_name("evidence") / "original-terminals.json"
TASKS = ("bolt_to_tray", "bolt_and_nut_to_fixture")
CASES = {(task, seed) for task in TASKS for seed in range(872410, 872414)}


def indexed(rows):
    result = {(r["task"], r["seed"]): r for r in rows}
    if result.keys() != CASES or len(rows) != len(CASES):
        raise ValueError("Expected exactly four original public seeds for each task")
    return result


def equal(label, measured, reference):
    if measured != reference:
        raise ValueError(f"{label} differs: {measured!r} != {reference!r}")


def measure(directory):
    launch = json.loads((directory / "launch.json").read_text())
    events = {}
    for line in (directory / "events.jsonl").read_text().splitlines():
        name, obj = json.loads(line)
        events.setdefault(name, []).append(obj)

    def single(name):
        record, = events[name]
        return record

    published = json.loads(RUNTIME.read_text())["kit"]
    equal("original participant", published["code"], INCUMBENT)
    for key in ("image", "pack"):
        equal(key, launch[key], published[key])
    equal("sandbox network block", launch["block_network"], True)
    measured = single("identity")
    for key in ("os", "arch", "manifest", "submission", "weights"):
        equal(key, measured[key], published["identity"][key])
    inventories = json.loads((directory / "inputs.json").read_text())
    for key in ("submission", "weights"):
        equal(f"staged {key}", identity(inventories[key]), measured[key])
    ready = single("runtime")
    equal("ready", ready["ready"], published["runtime"]["ready"])
    equal("policy UID", ready["uid"], 10001)
    check = single("selftest")
    equal("self-test exit", check["exit"], 0)
    equal("self-test", check["stdout"].strip().splitlines()[-1], "ALL PASS")
    runner = single("runner")
    equal("runner exit", runner["exit"], 0)
    equal("judged practice argv", runner["argv"][3:],
          ["--tasks", ",".join(TASKS), "--seeds", "872410-872413", "--judged",
           "--scenario-seconds", "60", "--max-steps", "1200", "--journal-dir", "/scratch/journals"])
    originals = indexed(published["journals"])
    terminal_ref = json.loads(TERMINALS.read_text())
    equal("original sandbox", terminal_ref["sandbox"], published["sandbox_id"])
    terminals = indexed(terminal_ref["cases"])
    firsts = indexed(events["first"])
    pinned_first = indexed(json.loads(TERMINALS.with_name("first-chunks.json").read_text()))
    scores = indexed(runner["report"]["episodes"])
    old_scores = indexed(json.loads((RUNTIME.parent / "kit-amd64.json").read_text())["pairs"])
    cases = []
    for journal in events["journal"]:
        start = journal["episode_start"]
        task, seed = start["task_id"], start["seed"]
        key = (task, seed)
        equal("camera configuration", start["camera_configuration"], "three_view")
        original, end = originals[key], journal["episode_end"]
        reset = journal["reset"]
        images = [reset["observation"][k] for k in ("image_digests", "goal_digests")]
        for group in images:
            equal("camera roles", set(group), {"wrist", "left", "right"})
        for label, new, old in (
            ("reset physics", reset["physics_sha256"], original["physics"]),
            ("reset JPEGs", images, original["camera_digests"]),
            ("all commands", journal["action_log_sha256"], original["action_sha256"]),
            ("original journal", terminals[key]["journal"], original["journal"]),
            ("terminal physics", journal["last_engine_state_hash"], terminals[key]["terminal"]),
            ("physics chain", end["state_chain_digest"], terminals[key]["chain"]),
            ("first command step", firsts[key]["step"], 0),
            ("applied substeps", journal["substeps"], end["steps"]),
        ):
            equal(f"{task}/{seed} {label}", new, old)
        score = scores[key]
        for field in ("success", "score", "steps", "end_reason", "held", "clamps", "failure_code"):
            equal(f"{task}/{seed} {field}", score[field], old_scores[key]["candidate"][field])
        action = firsts[key]["action"]
        equal(f"{task}/{seed} first command chunk", identity(action), pinned_first[key]["sha256"])
        cases.append(dict(task=task, seed=seed, steps=end["steps"], outcome=end["outcome"],
                          score=score["score"], act_seconds=score["act"]["total_s"],
                          reset=reset["physics_sha256"], camera_digests=images,
                          first_chunk_sha256=identity(action), first_command=action["actions"][0],
                          actions=journal["action_log_sha256"], terminal=journal["last_engine_state_hash"],
                          chain=end["state_chain_digest"], journal=journal["journal_sha256"]))
    indexed(cases)
    return dict(launch=launch, identity=measured, selftest=check["stdout"].strip().splitlines()[-2:],
                ready_s=ready["start_to_ready_s"], runner_s=runner["wall_s"], peaks=single("peaks"),
                cases=sorted(cases, key=lambda row: (row["task"], row["seed"])))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("replay", type=Path)
    args = cli.parse_args()
    print(json.dumps(measure(args.replay), indent=2, allow_nan=False))
