"""Pin an existing direct-policy export and compare its unmodified output on paired reset envelopes."""
import argparse
from hashlib import sha256
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def initial(path):
    with path.open() as journal:
        for line in journal:
            event = json.loads(line)
            if event["type"] == "reset":
                response = event["response"]
                return dict(response["observation"], episode_id=response["episode_id"])
    raise ValueError("Missing reset observation")


def main():
    args = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "weights", "fit_receipt", "journal_a", "journal_b", "output"):
        args.add_argument(key, type=Path)
    args.add_argument("--expected-sha", required=True, help="Independent evaluator's full checkpoint SHA-256")
    args.add_argument("--entry", default="training.pure_vla.participant:PurePolicy",
                      help="Entry point pinned by the existing export lane")
    args.add_argument("--source-repo", type=Path)
    args.add_argument("--code-ref", help="Immutable commit of the exported Python modules")
    a = args.parse_args()
    path = a.weights / "model.pt"
    if digest(path) != a.expected_sha:
        raise ValueError("Checkpoint differs from the evaluator pin")
    entry = json.loads((a.source / "manifest.json").read_text())["entry_point"]
    if entry != a.entry or not entry.startswith("training.pure_vla."):
        raise ValueError("Expected the learning owner's direct participant export")
    os.environ["RC_WEIGHTS_DIR"] = str(a.weights.resolve())
    sys.path.insert(0, str(a.source.resolve()))
    module_name, class_name = entry.split(":")
    mod = importlib.import_module(module_name)
    actor = getattr(mod,class_name)()
    actor.load()
    first, second = initial(a.journal_a), initial(a.journal_b)
    if first["images"] != second["images"] or first["proprio"] != second["proprio"]:
        raise ValueError("Current images and measured starts must match")
    if first["instruction"] == second["instruction"] or first["goal"] == second["goal"]:
        raise ValueError("Both the requested object and goal must change")
    raw = {}
    def observe(name):
        def capture(_layer, _args, result):
            raw[name] = result.detach().float().cpu().numpy()
        return capture

    if hasattr(actor.model, "joints") and hasattr(actor.model, "gripper"):
        hooks = [actor.model.joints.register_forward_hook(observe("joints")),
                 actor.model.gripper.register_forward_hook(observe("gripper"))]
    else:
        hooks = [actor.model.head[-1].register_forward_hook(observe("joint_and_gripper"))]
    results = {}
    try:
        for name, instruction, goal in (("original",first["instruction"],first["goal"]),
                                       ("instruction_swap",second["instruction"],first["goal"]),
                                       ("goal_swap",first["instruction"],second["goal"]),
                                       ("both_swapped",second["instruction"],second["goal"])):
            packet = actor.act(dict(first, instruction=instruction, goal=goal))
            rows = np.array([r["values"] + [r["gripper"]] for r in packet["actions"]])
            logits = (raw["joint_and_gripper"].reshape(6,7) if "joint_and_gripper" in raw else
                      np.column_stack((raw["joints"].reshape(6,6), raw["gripper"].reshape(6))))
            expected = np.column_stack((np.tanh(logits[:, :6]) * .05, 1 / (1 + np.exp(-logits[:, 6]))))
            if rows.shape != (6,7) or not np.allclose(rows, expected, atol=1e-7):
                raise ValueError("Decoded actions are inconsistent with the learned action head")
            results[name] = dict(raw=logits.tolist(), commands=rows.tolist())
    finally:
        for hook in hooks:
            hook.remove()
    reference = np.array(results["original"]["commands"])
    for name,r in results.items():
        gap=np.abs(np.array(r["commands"])-reference)
        r["max_joint_change_rad"]=float(gap[:,:6].max())
        r["max_aperture_change"]=float(gap[:,6].max())
    module_path=Path(mod.__file__)
    model_path=Path(sys.modules[actor.model.__class__.__module__].__file__)
    if (a.source_repo is None) != (a.code_ref is None):
        raise ValueError("Both the source checkout and Git commit must be supplied")
    if a.source_repo is not None:
        if len(a.code_ref) != 40:
            raise ValueError("Require the full source commit")
        for p in (module_path, model_path):
            rel=p.relative_to(a.source.resolve()).as_posix()
            committed = subprocess.check_output(["git","-C",str(a.source_repo),"show",f"{a.code_ref}:{rel}"])
            if p.read_bytes() != committed:
                raise ValueError(f"Exported source differs from {a.code_ref}: {rel}")
    report=dict(entry=entry,code_ref=a.code_ref,checkpoint_sha256=digest(path),fit_receipt_sha256=digest(a.fit_receipt),
                code={str(p.relative_to(a.source.resolve())):digest(p) for p in
                      (module_path,model_path,a.source.resolve()/"manifest.json")},
                torch=torch.__version__,device=str(next(actor.model.parameters()).device),
                state_mean=actor.model.state_mean.tolist(),state_scale=actor.model.state_scale.tolist(),
                results=results)
    a.output.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:r["max_joint_change_rad"] for k,r in results.items()}))
if __name__=="__main__":
    main()
