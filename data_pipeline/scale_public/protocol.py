"""Independent stock draws. Allocation and variation are fixed before seeing outcomes."""

import importlib.util
import json
import os
import sys
from functools import cache
from pathlib import Path

STOCK = "03d8ec54292b89913c1c707f3738b4cf98b6d554"
PACK = "60b22acaa2deda6b93b18d8af04e178f62a7c561"
FAMILIES = ("bolt", "washer", "fixture")
QUOTAS = dict(zip(FAMILIES, (334, 333, 333)))
TRAIN_START = 23681000
ROOMS = ("office", "workshop", "industrial_bay", "real_cell")


@cache
def hard_cases():
    return json.loads(Path(__file__).with_name("hard_cases.json").read_text())


def case(family, ordinal, split="train"):
    if split not in ("train", "validation") or not 0 <= ordinal < 10000:
        raise ValueError("Outside the declared collection panel")
    i = FAMILIES.index(family)
    seed = TRAIN_START + 50000 * i + 2 * ordinal + (i == 1)
    if split == "validation":
        seed += 200000
    # Alternate fixture task variants; bolt and washer variants require even and odd.
    if family == "fixture":
        seed += ordinal % 2
    stratum = {}
    if split == "train" and 32 <= ordinal < 32 + 8 * 160 and ordinal % 8 == 0:
        seed, requested = hard_cases()[family][(ordinal - 32) // 8]
        stratum["requested_stress"] = requested
    task = "bolt_and_nut_to_fixture" if family == "fixture" else "bolt_to_tray"
    parent = f"{task}:{seed}"
    return dict(
        **stratum,
        family=family,
        ordinal=ordinal,
        seed=seed,
        task=task,
        parent=parent,
        scene_group=parent,
        room=ROOMS[(ordinal + i) % 4],
        split=split,
        variant="clean",
        dx_m=(0.003, -0.003)[ordinal // 9 % 2] if ordinal % 9 == 8 else 0.0,
    )


def stock():
    """Import the sibling protocol from a git archive of its pinned revision."""
    root = Path(os.environ["SCALE_STOCK_DIR"])
    for name in ("collect", "protocol"):
        import hashlib
        import subprocess

        path = "data_pipeline/public_curriculum/" + name + ".py"
        expected = subprocess.check_output(["git", "show", STOCK + ":" + path])
        if (
            hashlib.sha256(expected).digest()
            != hashlib.sha256((root / path).read_bytes()).digest()
        ):
            raise ValueError("Stock implementation mismatch: " + path)
    spec = importlib.util.spec_from_file_location(
        "scale_stock.collect", root / "data_pipeline/public_curriculum/collect.py"
    )
    import types

    pkg = types.ModuleType("scale_stock")
    pkg.__path__ = [str(root / "data_pipeline/public_curriculum")]
    sys.modules["scale_stock"] = pkg
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def require_active(root):
    if (root / "COLLECTION_STOPPED.json").exists():
        raise SystemExit(
            "Collection was stopped by its owner at the frozen 300. See stopped/fit-300.json."
        )
