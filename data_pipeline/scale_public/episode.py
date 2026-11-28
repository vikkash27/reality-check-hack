"""Use the stock teacher at every real decision boundary, and replay every admitted command."""

import importlib.util
import json
import os
import subprocess
import sys
import tarfile
import time
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

from .decisions import decisions
from .protocol import stock


@cache
def runtime():
    mod = stock()
    mod.verify_inputs()
    return mod, *mod.runtime()


RETRY = "c0e6445480d16ca1310c7e282e6b905e0245e746"


@cache
def retry_teacher():
    # The export changes just the entrypoint and this overlay on the verified base.
    path = Path(os.environ["SCALE_STOCK_DIR"]) / "verified_reacquire.py"
    expected = subprocess.check_output(
        ["git", "show", RETRY + ":verified_reacquire.py"]
    )
    if expected != path.read_bytes():
        raise ValueError("Wrong retry teacher bytes")
    spec = importlib.util.spec_from_file_location("verified_reacquire", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.VerifiedPolicy


def one(case, root):
    start = time.monotonic()
    root = Path(root)
    key = str(case["seed"])
    result = root / "ledger" / (key + ".json")
    if result.exists():
        return json.loads(result.read_text())
    mod, eng, cls = runtime()
    with TemporaryDirectory(dir=root / "staging") as tmp:
        folder = Path(tmp)
        env = mod.make_env(eng, case)
        try:
            retry = (
                case["family"] == "bolt"
                and case["split"] == "train"
                and case["ordinal"] >= 32
            )
            policy = retry_teacher()() if retry else cls()
            policy.load()
            meta = mod.record(eng, policy, env, case, folder)
            meta.update(
                teacher=RETRY if retry else mod.TEACHER,
                teacher_base=mod.TEACHER,
                retry_evidence=policy.diagnostics().get("verification", []),
                clutter_assets={
                    name: env._parts[name].part.part_id for name in env.active_clutter
                },
                decoys_clear=bool(env.last_eval.decoys_clear),
                goals_released=[bool(g.released) for g in env.last_eval.goals],
                decoy_violations=list(env.last_eval.violations)
                if hasattr(env.last_eval, "violations")
                else [],
                final_stage=policy.diagnostics().get("stage"),
            )
        except mod.LayoutRejected as exc:
            meta = dict(**case, success=False, steps=0, rejection=str(exc))
        finally:
            env.close()
        meta["admitted"] = False
        if meta["success"] and meta["decoys_clear"] and not meta["protective_stop"]:
            env = mod.make_env(eng, case)
            try:
                mod.verify(eng, env, case, folder, meta)
            finally:
                env.close()
            meta["replayed"] = meta["admitted"] = True
        if meta["steps"]:
            meta["decision_pairs"] = decisions(
                folder, meta, root / "events" / (key + ".tar")
            )
        meta["seconds"] = round(time.monotonic() - start, 4)
        mod.write(folder / "episode.json", meta)
        if meta["admitted"]:
            archive = root / "staging" / (key + ".partial")
            with tarfile.open(archive, "w") as tar:
                for path in sorted(folder.iterdir()):
                    tar.add(path, str(case["seed"]) + "/" + path.name)
            os.replace(archive, root / "pending" / (key + ".tar"))
        os.replace(folder / "episode.json", result)
    return meta
