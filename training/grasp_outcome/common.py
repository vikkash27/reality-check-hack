"""Frozen identity, wire-packet integrity and layout selection."""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROTOCOL = json.loads((HERE / "protocol.json").read_text())
BRANCHES = {"transfer", "retry", "recovery_hold"}
ROLES = ("wrist", "left", "right")


def encoded(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def cases(split):
    for i, seed in enumerate(PROTOCOL["parents"][split]):
        room = PROTOCOL["rooms"][(i // 2) % len(PROTOCOL["rooms"])]
        for condition in PROTOCOL["conditions"]:
            yield seed, room, condition


def acquired(touching, target, rise):
    return target in touching and rise >= 0.030
