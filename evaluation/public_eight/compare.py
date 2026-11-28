"""Compare scored engine journals from the preregistered paired HTTP panel."""

import argparse
import base64
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
LOCK = json.loads((HERE / "lock.json").read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inventory_id(files):
    return hashlib.sha256(
        json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def unique(rows, key):
    indexed = {key(row): row for row in rows}
    require(len(indexed) == len(rows), "Duplicate case")
    return indexed


def read_shard(path, task, bank, arm):
    rows = defaultdict(list)
    for line in (path / "events.jsonl").read_text().splitlines():
        key, value = json.loads(line)
        rows[key].append(value)
    launch = json.loads((path / "launch.json").read_text())
    files = json.loads((path / "inputs.json").read_text())
    identities = {k: inventory_id(v) for k, v in files.items()}
    require(
        launch["task"] == task
        and launch["seeds"] == LOCK[bank]
        and (launch["bank"], launch["arm"]) == (bank, arm),
        "Wrong launch",
    )
    require(
        identities == launch["identity"]
        and all(rows["identity"][0][k] == v for k, v in identities.items()),
        "Mounted inventory drift",
    )
    require(
        rows["identity"][0]["arch"] == "x86_64"
        and rows["identity"][0]["os"] == "Linux",
        "Runtime drift",
    )
    if arm == "candidate":
        require(
            files["weights"]["model.safetensors"] == LOCK["model_sha256"]
            and files["weights"]["video_vae.safetensors"] == LOCK["encoder_sha256"]
            and files["submission"]["public_router.py"] == LOCK["router_sha256"],
            "Learned bytes differ",
        )
    (test,) = rows["selftest"]
    require(
        test["exit"] == 0 and test["stdout"].strip().endswith("ALL PASS"),
        "Self-test incomplete",
    )
    (runner,) = rows["runner"]
    require(
        runner["exit"] == 0 and runner["report"]["scorer"] == "engine-v2",
        "Runner incomplete",
    )
    outcomes = unique(runner["report"]["episodes"], lambda r: r["seed"])
    journals = unique(rows["journal"], lambda r: r["episode_start"]["seed"])
    for seed in {r["seed"] for r in rows["action_fragment"]}:
        fragments = sorted(
            (r for r in rows["action_fragment"] if r["seed"] == seed),
            key=lambda r: r["offset"],
        )
        payload = ""
        for fragment in fragments:
            require(
                fragment["offset"] == len(payload) and fragment["task"] == task,
                "Fragment out of order",
            )
            payload += fragment["data"]
        require(len(payload) == fragments[0]["total"], "Incomplete action trace")
        rows["actions"].append({"task": task, "seed": seed, "gzip": payload})
    streams = unique(rows["actions"], lambda r: r["seed"])
    require(
        set(outcomes) == set(journals) == set(streams) == set(LOCK[bank]),
        "Unexpected seed set",
    )
    data = {}
    (observations,) = rows["observer"]
    routes = [json.loads(x) for x in rows["routes"][0]]
    for seed, result in outcomes.items():
        journal = journals[seed]
        require(
            result["task"]
            == journal["episode_start"]["task_id"]
            == streams[seed]["task"]
            == task,
            "Wrong task",
        )
        stream = json.loads(gzip.decompress(base64.b64decode(streams[seed]["gzip"])))
        require(
            len(stream["commands"])
            == len(stream["targets"])
            == result["steps"]
            == journal["substeps"],
            "Incomplete acted stream",
        )
        reset = journal["reset"]
        require(reset["step"] == 0, "Nonzero reset")
        obs = reset["observation"]
        for field in ("image_digests", "goal_digests"):
            require(
                set(obs[field]) == set(LOCK["roles"])
                and all(
                    v["bytes"] > 0 and len(v["sha256"]) == 64
                    for v in obs[field].values()
                ),
                "Incomplete camera evidence",
            )
        events = [
            (step, event, value)
            for tid, sid, step, event, value in observations
            if (tid, sid) == (task, seed)
        ]
        terminal = [v for _, event, v in events if event == "placement" and v["done"]]
        # A runner-side budget termination may end an episode before the engine's terminal step.
        if not result["end_reason"]:
            require(len(terminal) == 1, "Missing terminal placement telemetry")
        force = [
            [step + 1, v] for step, event, v in events if event == "force_next_step"
        ]
        require(
            bool(force) == (result["safety_peaks"]["tcp_force_n"] > 150),
            "Force observer disagrees with runner",
        )
        data[seed] = {
            "outcome": result,
            "reset": reset,
            "stream": stream,
            "journal": journal,
            "force": force,
            "wrong": [
                [step, v]
                for step, event, v in events
                if event == "placement" and (v["wrong"] or v["violations"])
            ],
            "terminal": terminal,
            "routes": [
                [stage, step]
                for eid, stage, step in routes
                if eid == reset["episode_id"]
            ],
        }
    return identities, data


def first_delta(a, b):
    for i, (left, right) in enumerate(zip(a, b)):
        if left != right:
            return {"step": i, "baseline": left, "candidate": right}
    if len(a) != len(b):
        pos = min(len(a), len(b))
        return {
            "step": pos,
            "baseline": a[pos] if pos < len(a) else None,
            "candidate": b[pos] if pos < len(b) else None,
        }
    return None


def compare(root, bank):
    result = {"bank": bank, "cases": [], "arms": {}, "identities": {}}
    for task in LOCK["tasks"]:
        arms = {}
        for arm in ("baseline", "candidate"):
            ids, data = read_shard(root / bank / arm / task, task, bank, arm)
            require(
                result["identities"].setdefault(arm, ids) == ids,
                "Different participant by task",
            )
            arms[arm] = data
            rows = [r["outcome"] for r in data.values()]
            result["arms"].setdefault(arm, {})[task] = {
                "completed": sum(r["success"] for r in rows),
                "mean": mean(r["score"] for r in rows),
            }
        for seed in LOCK[bank]:
            b, c = (arms[k][seed] for k in ("baseline", "candidate"))
            same_reset = (
                b["reset"]["physics_sha256"] == c["reset"]["physics_sha256"]
                and b["reset"]["observation"] == c["reset"]["observation"]
            )
            require(same_reset, "Initial conditions differ")
            cmd = first_delta(b["stream"]["commands"], c["stream"]["commands"])
            target = first_delta(b["stream"]["targets"], c["stream"]["targets"])
            learned = (
                task == LOCK["tasks"][0] and seed % 2 == 0
            )  # evaluator expectation only
            stage = "act_pickup" if learned else "incumbent"
            require(
                c["routes"] and c["routes"][0] == [stage, 0], "Runtime dispatch differs"
            )
            parity = (
                cmd is None
                and target is None
                and b["journal"]["episode_end"]["state_chain_digest"]
                == c["journal"]["episode_end"]["state_chain_digest"]
                and b["outcome"]["score"] == c["outcome"]["score"]
            )
            o = c["outcome"]
            clean = not (
                o["end_reason"]
                or o["held"]
                or o["clamps"]
                or c["force"]
                or c["wrong"]
                or o["act"]["total_s"] >= 60
            )
            result["cases"].append(
                {
                    "task": task,
                    "seed": seed,
                    "route": stage,
                    "stages": c["routes"],
                    "matched_reset_six_jpegs": True,
                    "full_trajectory_parity": parity,
                    "first_command_difference": cmd,
                    "first_target_difference": target,
                    "baseline": b["outcome"],
                    "candidate": o,
                    "terminal": c["terminal"],
                    "force_over_150_steps": c["force"],
                    "wrong_target_steps": c["wrong"],
                    "clean": clean,
                    "pass_case": o["success"] and clean and (parity or learned),
                }
            )
    for scores in result["arms"].values():
        scores["hidden_zero"] = sum(scores[t]["mean"] for t in LOCK["tasks"]) / 8
    if bank == "confirmation":
        primary = compare(root, "primary")
        require(
            primary["pass"] and primary["identities"] == result["identities"],
            "Confirmation artifacts differ",
        )
    result["pass"] = (
        all(c["pass_case"] for c in result["cases"])
        and result["arms"]["candidate"]["hidden_zero"] > 16
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--bank", choices=("primary", "confirmation"), default="primary"
    )
    args = parser.parse_args()
    print(json.dumps(compare(args.root, args.bank), indent=2))
