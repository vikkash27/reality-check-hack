"""Validate blinded pair identities, then calculate family- and parent-balanced endpoints."""

import json
import sys
from itertools import product
from math import comb
from pathlib import Path
from statistics import mean

from panel import FAMILIES, ROOMS

ARMS = ("run88", "incumbent")


def quantile(values, q):
    ordered = sorted(values)
    x = (len(ordered) - 1) * q
    left = int(x)
    return ordered[left] + (x - left) * (
        ordered[min(left + 1, len(ordered) - 1)] - ordered[left]
    )


def paired_interval(deltas):
    means = [mean(draw) for draw in product(deltas, repeat=len(deltas))]
    return [quantile(means, 0.025), quantile(means, 0.975)]


def exact_interval(k, n):
    def root(j, target):
        lo, hi = 0.0, 1.0
        for _ in range(64):
            mid = (lo + hi) / 2
            cdf = sum(comb(n, i) * mid**i * (1 - mid) ** (n - i) for i in range(j + 1))
            if cdf > target:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    return [root(k - 1, 0.975) if k else 0.0, root(k, 0.025) if k < n else 1.0]


def validate(rows, commitments):
    seen, reset_owners = {}, {}
    for row in rows:
        arm, p, v = row["arm"], row["p"], row["v"]
        key = (arm, p, v)
        if key in seen or arm not in ARMS:
            raise ValueError("duplicate or unexpected participant")
        seen[key] = row
        assert row["parent"] == commitments[p]
        assert (row["room"], row["family"]) == (ROOMS[p // 4], FAMILIES[p % 4])
        assert row["steps"] == 1200 or row["success"] or row["protective_stop"]
        assert 0 < row["steps"] <= 1200 and row["act_s"] < 60
        assert all(row["semantic_checks"].values())
        assert row["semantic_checks"].keys() >= {
            "positive",
            "wrong_destination_rejected",
            "decoy_rule_fires",
        }
        if row["family"] == "order":
            assert row["semantic_checks"]["reversed_order_rejected"]
        assert row["initial_met"] == (["piece_b"] if row["family"] == "partial" else [])
        for name in ("images", "goal"):
            assert set(row["reset"][name]) == {"wrist", "left", "right"}
            assert all(len(h) == 64 for h in row["reset"][name].values())
        for name in (
            "terminal_command_sha256",
            "terminal_state",
            "applied_sha256",
            "responses_sha256",
        ):
            assert len(bytes.fromhex(row[name])) == 32
        if row["success"]:
            assert (
                all(
                    g["met"]
                    and g["pose_ok"]
                    and g["at_rest"]
                    and g["released"]
                    and not g["wrong_seat"]
                    for g in row["final"]
                )
                and row["order_ok"]
            )
        assert row["strict"] == bool(
            row["success"]
            and not row["disturbed"]
            and not row["violations"]
            and not row["partial_lost"]
        )
        assert reset_owners.setdefault(row["reset"]["physics"], p) == p
    expected = {
        (arm, p, v)
        for arm in ARMS
        for p in range(16)
        for v in range(2 if p % 4 == 2 else 1)
    }
    if seen.keys() != expected:
        raise ValueError("missing or unexpected case")
    for _, p, v in expected:
        a, b = [seen[arm, p, v] for arm in ARMS]
        for key in ("reset", "instruction", "initial_met", "case", "parent"):
            if a[key] != b[key]:
                raise ValueError(f"unmatched {key}")
        if v:
            twin = seen[a["arm"], p, 0]
            assert a["instruction"] == twin["instruction"]
            assert a["case"] != twin["case"]
            for field in ("physics", "images", "proprio"):
                assert a["reset"][field] == twin["reset"][field]
            assert a["reset"]["goal"] != twin["reset"]["goal"]


def summarize(rows):
    out = {}
    for family in FAMILIES:
        selected = [r for r in rows if r["family"] == family]
        parents = sorted({r["parent"] for r in selected})
        family_result = {"parents": len(parents)}
        means = {}
        for arm in ARMS:
            cases = [r for r in selected if r["arm"] == arm]
            groups = [[r for r in cases if r["parent"] == p] for p in parents]
            means[arm] = [mean(r["score"] for r in g) for g in groups]
            successes = sum(all(r["strict"] for r in g) for g in groups)
            family_result[arm] = {
                "cases": len(cases),
                "strict": sum(r["strict"] for r in cases),
                "stock_success": sum(r["success"] for r in cases),
                "all_siblings_success": successes,
                "all_siblings_exact95": exact_interval(successes, len(groups)),
                "mean_score": mean(means[arm]),
                "holds": sum(r["hold_only"] for r in cases),
                "stops": sum(bool(r["protective_stop"]) for r in cases),
                "decoy_touch": sum(
                    bool(set(r["decoys"]) & set(r["touch"])) for r in cases
                ),
                "decoy_disturbed": sum(bool(r["disturbed"]) for r in cases),
                "wrong_seat": sum(bool(r["wrong_seats"]) for r in cases),
                "partial_lost": sum(r["partial_lost"] for r in cases),
            }
        deltas = [b - a for a, b in zip(means["run88"], means["incumbent"])]
        out[family] = dict(
            **family_result,
            paired_score_delta=mean(deltas),
            paired_bootstrap95=paired_interval(deltas),
            paired_strict_rate_delta=(
                family_result["incumbent"]["strict"] - family_result["run88"]["strict"]
            )
            / family_result["run88"]["cases"],
        )
    return out


if __name__ == "__main__":
    rows = [json.loads(s) for s in Path(sys.argv[1]).read_text().splitlines()]
    commitments = json.loads(Path(__file__).with_name("commitments.json").read_text())
    validate(rows, commitments["A"]["parent_commitments"])
    print(json.dumps(summarize(rows), indent=2))
