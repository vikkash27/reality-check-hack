"""Use the stock teacher at every real decision boundary, and replay every admitted command."""

import json
import os
import tarfile
import time
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

from .protocol import stock


@cache
def runtime():
    mod = stock()
    mod.verify_inputs()
    return mod, *mod.runtime()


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
            policy = cls()
            policy.load()
            meta = mod.record(eng, policy, env, case, folder)
            meta.update(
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
