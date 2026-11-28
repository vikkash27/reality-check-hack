"""Shared seed exclusions for simulator training data."""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EVAL_CONFIG = REPO / "configs" / "evaluation.json"


def check_seed(seed: int, config_path: Path = EVAL_CONFIG) -> None:
    """Refuse evaluation-bank seeds and seeds below the generation start."""
    config = json.loads(config_path.read_text())
    banks = {name: set(v["seeds"]) for name, v in config.items() if isinstance(v, dict) and "seeds" in v}
    hits = sorted(name for name, seeds in banks.items() if seed in seeds)
    if hits:
        raise ValueError(f"seed {seed} is in evaluation bank(s) {hits}")
    reserved = config.get("composition_suite", {}).get("reserved_seed_range")
    if reserved and reserved[0] <= seed <= reserved[1]:
        raise ValueError(f"seed {seed} is reserved for playground evaluation")
    start = config.get("generation", {}).get("suggested_seed_start")
    if start is not None and seed < start:
        raise ValueError(f"generation seeds start at {start}; got {seed}")
