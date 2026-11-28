"""Verify that a selected spatial checkpoint belongs to the 201-parent no-washer fit."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify_membership(original, selected):
    # The training export pins the original prepared arrays and an independently
    # audited record for every real trajectory. Select the exact arrays it used.
    if "partitions" in selected:
        audited={r["seed"]:r for r in selected["records"]}
        if len(audited)!=len(original["records"]):
            raise ValueError("Certificate does not cover every prepared trajectory")
        retained=[]
        for record in original["records"]:
            cert=audited[record["seed"]]
            expected_role="excluded_washer" if record["family"]=="washer" else "retained"
            if (cert["prepared_sha256"]!=record["sha256"] or cert["role"]!=expected_role
                    or any(cert[k]!=record[k] for k in ("family","trajectory_sha256","scene_group","split","initial_hash"))):
                raise ValueError("Certificate differs from the prepared trajectory")
            if cert["role"]=="retained":
                retained.append(record)
        selected={"records":retained}
    allowed = {r["parent"]: r for r in original["records"]
               if r["split"] == "train" and r["family"] in {"bolt", "fixture"}}
    actual = [r for r in selected["records"] if r["split"] == "train"]
    counts = Counter(r["family"] for r in actual)
    if counts != {"bolt": 101, "fixture": 100} or len(allowed) != 201:
        raise ValueError(f"Unexpected training families or counts: {dict(counts)}")
    if {r["parent"] for r in actual} != set(allowed):
        raise ValueError("Training parents do not match the 201 frozen eligible episodes")
    for r in actual:
        expected = allowed[r["parent"]]
        if any(r[k] != expected[k] for k in ("seed", "family", "initial_hash", "trajectory_sha256")):
            raise ValueError("Training parent identity or trajectory changed")
    validation = [r for r in selected["records"] if r["split"] == "validation"]
    if Counter(r["family"] for r in validation)!={"bolt":4, "fixture":4}:
        raise ValueError("Expected only the eight non-washer model-selection examples")
    if {r["scene_group"] for r in actual} & {r["scene_group"] for r in validation}:
        raise ValueError("A training scene appears in validation")
    return dict(families=dict(counts), validation_families=dict(Counter(r["family"] for r in validation)),
                parents=len(actual), windows=sum(r["windows"] for r in actual),
                valid_action_rows=sum(r["valid_action_rows"] for r in actual))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("original_manifest","selected_manifest","fit_receipt","checkpoint","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--expected-sha",required=True)
    args=p.parse_args()
    ref=json.loads(args.original_manifest.read_text())
    if digest(args.original_manifest)!="528c0871ee0c46c8b07b7c19a4c8cace60db78b531027498bc8de134ff4bc14c":
        raise ValueError("Original family membership reference changed")
    selected=json.loads(args.selected_manifest.read_text())
    report=verify_membership(ref,selected)
    fit=json.loads(args.fit_receipt.read_text())
    weight=digest(args.checkpoint)
    if not (weight==fit["selected_sha256"]==args.expected_sha):
        raise ValueError("Selected weight and independent evaluator disagree")
    if (fit["prepared_manifest_sha256"]!=digest(args.original_manifest)
            or fit["membership_sha256"]!=digest(args.selected_manifest)
            or selected["prepared_sha256"]!=digest(args.original_manifest)):
        raise ValueError("The fit used a different data manifest")
    if fit["selected_step"]<1 or fit["first_update"]["gradient_norm"]<=0:
        raise ValueError("Missing measured training update")
    report.update(weight_sha256=weight, data_sha256=digest(args.selected_manifest),
                  fit_sha256=digest(args.fit_receipt), selected_step=fit["selected_step"],
                  initialization_sha256=fit["initial_sha256"],
                  first_update=fit["first_update"], random_seed=fit["seed"])
    args.output.write_text(json.dumps(report,indent=2)+"\n")
if __name__=="__main__":
    main()
