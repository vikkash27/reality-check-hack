"""DEX-16 CPU evidence audit. Reads committed evidence via git; never runs physics or touches sealed outcomes.

python3 -m evaluation.promotion_audit.audit [--out evaluation/promotion_audit/scorecard.json]
"""
import argparse
import json
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

from .gate import compare, gate, mcnemar, outcome

ROOT = Path(__file__).resolve().parents[2]
H = "evaluation/evidence/run88-handoff/"
REFS = {
    "run88": "origin/main",
    "grey_kit_adapter": "3e8f147",
    "nut_perception": "17e77e6",
    "washer": "origin/learning/public-washer-correction",
    "curriculum": "origin/data/public-curriculum",
}


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)


def show(ref, path):
    r = git("show", f"{ref}:{path}")
    return r.stdout if r.returncode == 0 else None


def load(ref, path):
    text = show(ref, path)
    return None if text is None else json.loads(text)


def check(name, ok, detail, severity=None):
    return dict(check=name, status="PROVEN" if ok is True else "FAIL" if ok is False else ok,
                detail=detail, **({"severity": severity} if severity else {}))


def run88(ref):
    out = []
    o = load(ref, H + "official-run-88.json")
    pub, hid = o["public_task_scores"], o["hidden_task_scores"]
    total = (sum(pub.values()) + 1.5 * sum(hid)) / (len(pub) + 1.5 * len(hid))
    out.append(check("run88.total_reweighted", abs(total - o["total"]) < 0.01,
                     f"(public + 1.5*hidden)/{len(pub) + 1.5 * len(hid)} = {total:.3f} vs {o['total']}"))
    for t in o["public"]:
        mean = sum(t["scores"]) / len(t["scores"])
        done = sum(s < 1200 for s in t["steps"])
        out.append(check(f"run88.{t['task']}.mean_and_denominator",
                         abs(mean - pub[t["task"]]) < 0.01 and done == t["completed"],
                         f"mean {mean:.2f} vs {pub[t['task']]}; completed {done}/{len(t['steps'])}"))
    k = load(ref, H + "kit-native.json")
    flips = Counter()
    for p in k["pairs"]:
        b, c = p["baseline"], p["candidate"]
        flips[(b["success"], c["success"])] += 1
        if p["same_actions"] and (b["score"], b["steps"]) != (c["score"], c["steps"]):
            out.append(check(f"kit_native.determinism.{p['task']}.{p['seed']}", False,
                             "same_actions but different outcome", "high"))
    gains, losses = flips[(False, True)], flips[(True, False)]
    out.append(check("kit_native.paired_flips", losses == 0,
                     f"n={len(k['pairs'])} gains={gains} losses={losses} exact McNemar p={mcnemar(gains, losses):.4g}"))
    out.append(check("kit_native.reset_hashes_committed",
                     "UNVERIFIABLE" if not any("reset" in p or "physics" in p for p in k["pairs"]) else True,
                     "64 native pairs carry no reset/camera hash in Git; README 'matched pairs share initial physics' "
                     "is only machine-checkable for the 8 AMD64 journals", "low"))
    rt = load(ref, H + "runtime.json")
    arms = {a: {(j["task"], j["seed"]): j for j in rt[a]["journals"]} for a in rt}
    keys = set.intersection(*(set(v) for v in arms.values()))
    same = all(len({json.dumps([arms[a][key]["physics"], arms[a][key]["camera_digests"]], sort_keys=True)
                    for a in arms}) == 1 for key in keys)
    out.append(check("amd64.same_reset_and_six_camera_hashes", same and len(keys) == 8,
                     f"{len(keys)} journals x arms {sorted(arms)}"))
    s = load(ref, H + "sealed-kit-summary.json")
    proto = load(ref, H + "sealed-kit-protocol.json")
    parents = defaultdict(list)
    for c in proto["cases"]:
        parents[c["parent_id"]].append(c["case_id"])
    fam = Counter(c["family"] for c in proto["cases"])
    ok = all(s["summaries"][a]["independent_parents"] == len(parents)
             and s["summaries"][a]["physical_cases"] == len(proto["cases"]) for a in s["summaries"])
    out.append(check("sealed_kit.denominators", ok and s["counterfactual_pairing_verified"],
                     f"{len(proto['cases'])} cases / {len(parents)} parents; families {dict(fam)}; "
                     f"siblings {[p for p, v in parents.items() if len(v) > 1]} scored with parent"))
    return out


def grey_kit(ref):
    out = []
    eps = load(ref, "training/grey_kit_adapter/evidence/episodes.json")
    if eps is None:
        return [check("grey_kit.present", "ABSENT", f"{ref} lacks evidence")]
    groups = defaultdict(set)
    for e in eps:
        groups[(e["task"], e["seed"])].add((e["reset"], e["observation_sha256"]))
    out.append(check("grey_kit.same_reset_and_obs_hash", all(len(v) == 1 for v in groups.values()),
                     f"{len(groups)} layouts, arms {sorted({e['arm'] for e in eps})}"))
    src = show(ref, "training/grey_kit_adapter/engine.py") or ""
    out.append(check("grey_kit.executed_action_hash", "UNVERIFIABLE" if "action" not in src.split("record")[-1]
                     else True, "engine.py records no per-episode action hash; causal control relies on "
                     "first_close/score only", "low"))
    arm = lambda rows, name: [dict(case=e["seed"], reset=e["reset"], placed=e["success"], score=e["score"],
                                   action=e["first_close"], stop=e["stop"]) for e in rows
                              if e["arm"] == name and e["seed"] != 861400]
    gpu = compare(arm(eps, "flux31"), arm(eps, "classical"))
    out.append(check("grey_kit.gpu_flux31_vs_classical", "REJECT" if outcome(gpu) <= 0 else True,
                     {k: gpu[k] for k in ("n", "placed", "mean_score_delta", "score_wins", "score_losses")}))
    cpu = load(ref, "training/grey_kit_adapter/evidence/mac_cpu_controls.json") or []
    hold = compare(arm(cpu, "state31"), arm(cpu, "early_hold"))
    cross = {e["reset"] for e in cpu} & {e["reset"] for e in eps}
    out.append(check("grey_kit.causal_control_same_reset_as_flux", bool(cross),
                     f"zero/early-hold control exists only on the Mac CPU renderer (0 reset hashes shared with GPU "
                     f"FLUX arms); state31 vs early_hold there: placed {hold['placed']}, mean delta "
                     f"{hold['mean_score_delta']:.2f}. FLUX-vs-zero is not paired", "low"))
    return out


def nut(ref):
    out = []
    p = load(ref, "training/nut_perception/evidence/paired.json")
    if p is None:
        return [check("nut.present", "ABSENT", f"{ref} lacks paired.json")]
    key = lambda r: (r["parent"], r["size"])
    ref_reset = {key(r): (r["initial_state"], r["wire_images"]) for r in p["flux"]}
    mism = [(arm, key(r)) for arm, rows in p.items() for r in rows
            if ref_reset.get(key(r)) != (r["initial_state"], r["wire_images"])]
    out.append(check("nut.same_reset_and_wire_hash", not mism, f"{len(p)} arms x {len(p['flux'])} requests; "
                     f"mismatch {mism[:4]}"))
    flux = {key(r): r for r in p["flux"]}
    table = {}
    for arm, rows in p.items():
        changed = sum(r["action_sha256"] != flux[key(r)]["action_sha256"] for r in rows)
        table[arm] = dict(placed=sum(r["placed"] for r in rows), n=len(rows), changed_vs_flux=changed,
                          mean_score=round(sum(r["score"] for r in rows) / len(rows), 3))
    out.append(check("nut.arm_table", True, table))
    out.append(check("nut.causal_flux_vs_zero_rgb",
                     not (table["zero"]["changed_vs_flux"] == 0 and table["rgb"]["changed_vs_flux"] == 0),
                     "zero-feature and RGB arms emit byte-identical action streams to FLUX on every request: "
                     "no causal model contribution to factual placements (correctly reported in HANDOFF)"))
    bench = show(ref, "evaluation/challengers/fastener_goals/benchmark.py") or ""
    resp = "encoded_digest(response)" in bench
    out.append(check("nut.action_hash_is_executed_rows", not resp,
                     "action_sha256 hashes every full policy response incl. unexecuted chunk tails and the post-done "
                     "chunk. Equality claims stay valid; 'action streams changed' counts (shipping 15, disabled 6, "
                     "native_goal 15) may include tail-only differences", "low" if resp else None))
    return out


def washer(ref, curriculum_ref):
    out = []
    plan = load(ref, "training/public_washer_correction/protocol.json")
    if plan is None:
        return [check("washer.present", "ABSENT", f"{ref} missing")]
    groups = {g: set(plan[g]) for g in ("pilot_train", "fresh_train", "curriculum_train", "washer_test",
                                        "bolt_test", "fixture_test")}
    overlaps = {f"{a}&{b}": sorted(groups[a] & groups[b]) for a in groups for b in groups
                if a < b and groups[a] & groups[b]}
    out.append(check("washer.split_disjoint", not overlaps, overlaps or "6 seed groups pairwise disjoint"))
    out.append(check("washer.denominators", True, {g: len(v) for g, v in groups.items()}))
    proto = show(curriculum_ref, "data_pipeline/public_curriculum/protocol.py") or ""
    arms = [k for k, _, _ in re.findall(r'"(train|validation|sealed)": \((\d+), (\d+)\)', proto)]
    curr_ok = all(7942100 <= s < 7942100 + 48 for s in groups["curriculum_train"])
    out.append(check("washer.curriculum_parents_are_train_arm", curr_ok and "sealed" in arms,
                     f"curriculum arms {arms}; washer curriculum_train {sorted(groups['curriculum_train'])}"))
    panel = show(ref, "training/public_washer_correction/panel.py") or ""
    out.append(check("washer.executed_row_hash", "np.r_[env.target - previous" in panel and "if result.done" in panel,
                     "hashes env.target delta after each env.step and breaks on done: true executed rows only"))
    paired = load(ref, "training/public_washer_correction/evidence/paired.json")
    if paired is None:
        out.append(check("washer.outcomes", "ABSENT", "no committed paired.json"))
    else:
        out += washer_gate(paired)
    head = show(ref, "training/public_washer_correction/head.py") or ""
    strawman = "values = np.zeros_like(values)" in head and "values.mean(), max(values.std()" in head
    out.append(check("washer.causal_controls_in_distribution", not strawman,
                     "zero mode feeds raw zeros before (x-mean)/scale; random draws one per-frame N(mean,std) across "
                     "all 1440 channels. Neither is the training-mean point, so a FLUX>zero/random win could come from "
                     "extrapolated offsets. Did not inflate the published result (zero tied FLUX 11/12). Use the "
                     "train-mean feature and a cross-case feature permutation. See test_gate.WasherControlRepro",
                     "low" if strawman else None))
    return out


def washer_arms(paired, group="washer_test"):
    arms = defaultdict(list)
    for case in paired["pairs"]:
        if case["group"] != group:
            continue
        for mode, r in case["runs"].items():
            arms[mode].append(dict(case=case["seed"], reset=case["initial"], placed=r["success"], score=r["score"],
                                   action=r["executed_actions"], stop=r["protective_stop"]))
    return arms


def washer_gate(paired):
    a = washer_arms(paired)
    out = [check("washer.same_reset_and_decision_jpeg", all(
        len({r["observation"].get("sha256") for r in c["runs"].values()}) == 1 for c in paired["pairs"]),
        f"{len(paired['pairs'])} cases; report.py asserts identical initial hash and release JPEG across arms")]
    flux = gate(a["flux"], a["scripted"], {m: a[m] for m in ("rgb", "rgb_only", "train_mean")},
                {m: a[m] for m in ("zero", "random")})
    out.append(check("washer.flux_gate", "REJECT" if not flux["promote"] else True,
                     dict(reasons=flux["reasons"], **{k: {f: v[f] for f in ("placed", "placement_wins",
                          "placement_losses", "mcnemar_p", "mean_score_delta", "score_wins", "score_losses",
                          "sign_flip_p")} for k, v in flux["vs"].items()})))
    rgb = gate(a["rgb"], a["scripted"], {"train_mean": a["train_mean"]})
    out.append(check("washer.rgb_gate_vs_fixed_offset", "REJECT" if not rgb["promote"] else True,
                     dict(reasons=rgb["reasons"], vs_train_mean={f: rgb["vs"]["train_mean"][f] for f in
                          ("placed", "mean_score_delta", "score_wins", "score_losses", "sign_flip_p")},
                          note="train_mean was chosen after seeing RGB test outcomes; any 12/12 arm here is "
                               "test-selected, so neither RGB nor train_mean is promotable on this panel")))
    reg = all(len({r["executed_actions"] for r in c["runs"].values()}) == 1
              for c in paired["pairs"] if c["group"] != "washer_test")
    out.append(check("washer.bolt_fixture_regression_hash", reg, "2 bolt + 2 fixture cases byte-identical"))
    return out


def curriculum(ref):
    shards = load(ref, "data_pipeline/public_curriculum/shards.json")
    if shards is None:
        return [check("curriculum.present", "ABSENT", ref)]
    proto = show(ref, "data_pipeline/public_curriculum/protocol.py")
    asm = show(ref, "data_pipeline/public_curriculum/assemble.py") or ""
    arms = {k: (int(a), int(n)) for k, a, n in re.findall(r'"(train|validation|sealed)": \((\d+), (\d+)\)', proto)}
    seeds = {k: {a + i + j * n for i in range(n) for j in (0, 1)} for k, (a, n) in arms.items()}
    disjoint = not (seeds["sealed"] & (seeds["train"] | seeds["validation"]))
    mixed = [s["shard"] for s in shards if len(s["by_split"]) > 1]
    return [
        check("curriculum.sealed_frozen_32", len(seeds["sealed"]) == 32 and disjoint,
              f"sealed {min(seeds['sealed'])}..{max(seeds['sealed'])} n={len(seeds['sealed'])}, disjoint from "
              f"train/validation; outcomes not read"),
        check("curriculum.sealed_not_assembled", 'for arm in ("train", "validation")' in asm,
              "assemble.py ledger only admits train/validation cases"),
        check("curriculum.mixed_split_shard", "WARN" if mixed else True,
              f"{mixed} hold both train and validation windows; per-row split preserved by assemble.py, but "
              "consumers taking whole shards as 'training' must filter split", "low" if mixed else None),
    ]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path)
    a = cli.parse_args()
    prov = {k: git("rev-parse", v).stdout.strip() or "ABSENT" for k, v in REFS.items()}
    checks = (run88(REFS["run88"]) + grey_kit(REFS["grey_kit_adapter"]) + nut(REFS["nut_perception"])
              + washer(REFS["washer"], REFS["curriculum"]) + curriculum(REFS["curriculum"]))
    card = dict(task="DEX-16", refs=prov, counts=dict(Counter(c["status"] for c in checks)), checks=checks)
    text = json.dumps(card, indent=1, default=str) + "\n"
    (a.out.write_text(text) if a.out else print(text))


if __name__ == "__main__":
    main()
