"""Verify paired HTTP trials and print a portable qualification receipt with no private bank."""
import argparse
from hashlib import sha256
import json
from pathlib import Path


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def collect(root, native_actor, output):
    cases = ("washer","mixed","tray","fixture")
    prior={}
    summaries={}
    for label,stage_name,offline_name,http_name in (
        ("actor","fixture","offline-v1","http-actor-v3"),
        ("direct_recovery","recovery-fixture","offline-recovery","http-recovery-v2")):
        stage,offline,run = [root/n for n in (stage_name,offline_name,http_name)]
        cold=read(offline/"runtime.json")
        lines=(offline/"selftest.log").read_text()
        if cold["exit_code"] or "ALL PASS" not in lines or "x86_64" not in lines:
            raise RuntimeError("Offline qualification failed")
        model=next(p for p in (stage/"weights").iterdir() if p.suffix in (".pt",".npz"))
        rows=[]
        for c in cases:
            location=run/c
            data=read(location/"receipt.json")
            native=data["native"]
            row=data["scorer_result"]
            start=(native["initial"],data["row"]["reset_cameras_sha256"])
            if not data["control_same_initial_physics"] or (c in prior and prior[c]!=start):
                raise RuntimeError("Different initial physics or source/goal images")
            prior[c]=start
            if not row["completed"] or row["policy_seconds"]>=60:
                raise RuntimeError("Runner did not complete its evaluation record within the budget")
            archive=location/"journal.jsonl.gz"
            if digest(archive)!=data["journal_sha256"]:
                raise RuntimeError("Journal digest mismatch")
            rows.append(dict(case=c,seed=row["seed"],steps=row["steps"],end=row["end_reason"],
                native_start_hash=native["initial"],native_terminal_hash=native["terminal"],reset_camera_hashes=start[1],
                success=row["success"],score=row["score"],stop=native["stop"],safety=native["safety"],
                target_contact=native["contact"],other_contact=native["wrong_contact"],lift_mm=native["lift_mm"],
                goals=native["goals"],http_act_s=row["policy_seconds"],act_calls=len(row["act_ms"]),
                holds=row["held"],clamps=row["clamps"],diagnostics=data["row"]["diagnostics"],
                sdk_startup=data["row"]["startup"],env_seed_matches_earlier_native=True,
                receipt_sha256=digest(location/"receipt.json"),journal_sha256=digest(archive),
                native_diagnostics_sha256=digest(location/"per-step-evaluator.jsonl.gz")))
        selftest_script=stage/"source/scripts/selftest.py"
        summaries[label]=dict(entry=read(stage/"source/manifest.json")["entry_point"],model_sha256=digest(model),
            package_file_manifest_sha256=digest(stage/"provenance.json"),root_manifest_sha256=digest(stage/"source/manifest.json"),
            selftest_script_sha256=digest(selftest_script),offline={**cold,"selftest_log_sha256":digest(offline/"selftest.log"),
                "stderr_sha256":digest(offline/"stderr.log"),"source_of_truth":lines.splitlines()[-2:]},
            harness_inputs=read(run/"inputs.json"),cases=rows)
    native_ref=read(native_actor/"summary.json")
    washer=summaries["actor"]["cases"][0]
    if (washer["native_terminal_hash"]!=native_ref["terminal_hash"] or
        washer["native_start_hash"]!=native_ref["initial_hash"] or washer["score"]!=native_ref["score"]):
        raise RuntimeError("Actor washer result differed from earlier class-path reference")
    output.write_text(json.dumps(dict(actors=summaries,paired_all_four_reset_hashes_verified=True,
        actor_washer_native_http_terminal_hash_verified=True,scope="4 development starts, SDK HTTP on local macOS; separate cold v13 AMD64 CPU tests"),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("root","native_actor","output"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    collect(a.root,a.native_actor,a.output)
