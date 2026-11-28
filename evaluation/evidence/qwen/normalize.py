"""Wrap Qwen's explicit skill tokens for the tester. Never infer an omitted skill."""
import argparse
import json
import re
from pathlib import Path


def skill_list(text, allowed):
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        if not re.fullmatch(r"\[\s*[a-z_]+(?:\s*,\s*[a-z_]+)*\s*\]", text.strip()):
            raise ValueError("Ambiguous response cannot be normalized")
        value = [token.strip() for token in text.strip()[1:-1].split(",")]
        form = "bare_names_list"
    else:
        form = "json_list"
        if isinstance(value, dict):
            if set(value) != {"skills"}:
                raise ValueError("Unexpected keys in response")
            value = value["skills"]
            form = "strict_object"
    if not isinstance(value, list) or any(name not in allowed for name in value) or len(set(value)) != len(value):
        raise ValueError("Unknown or repeated skill")
    return value, form


def main(packet_path, evidence):
    packet = json.loads(packet_path.read_text())
    raw = json.loads((evidence / "text-raw.json").read_text())
    provenance = json.loads((evidence / "provenance.json").read_text())
    if [r["case_id"] for r in raw] != [c["case_id"] for c in packet["cases"]]:
        raise ValueError("Incomplete or mismatched requests")
    forms = {}
    rows = []
    for r in raw:
        skills, form = skill_list(r["raw_text"], packet["skills"])
        forms[r["case_id"]] = form
        rows.append({"case_id":r["case_id"], "plan":{"skills":skills}, "latency_ms":r["latency_ms"]})
    out = {k:provenance[k] for k in ("suite_sha256","model","revision")}
    if out["suite_sha256"] != packet["suite_sha256"]:
        raise ValueError("Packet hash differs from run")
    out["predictions"] = rows
    for name, content in (("submission.json",out), ("normalization.json",forms)):
        with (evidence/name).open("x") as f:
            json.dump(content, f, indent=2)
            f.write("\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet",type=Path)
    parser.add_argument("evidence",type=Path)
    args=parser.parse_args()
    main(args.packet,args.evidence)
