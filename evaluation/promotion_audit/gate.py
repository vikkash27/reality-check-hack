"""Paired promotion gate that keeps within-case score information.

Each arm is a list of per-case records: case, reset, placed, score, action, stop.
Placement count is the primary key. Ties fall through to paired score deltas, so a
ceiling (12/12 vs 12/12) or a floor still separates arms by precision. A causal
control (zero, random, mean-feature) only counts as beaten when the candidate both
changes executed actions and wins on paired outcomes.
"""
from itertools import product
from math import comb


def index(arm):
    out = {r["case"]: r for r in arm}
    if len(out) != len(arm):
        raise ValueError("duplicate case id")
    return out


def pair(candidate, control):
    a, b = index(candidate), index(control)
    if a.keys() != b.keys():
        raise ValueError(f"unpaired cases: {sorted(a.keys() ^ b.keys())}")
    bad = [c for c in a if a[c]["reset"] != b[c]["reset"]]
    if bad:
        raise ValueError(f"reset hash mismatch: {bad}")
    return [(a[c], b[c]) for c in sorted(a)]


def mcnemar(wins, losses):
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def sign_flip(deltas, limit=16):
    """Exact two-sided paired permutation p-value on the mean score delta."""
    d = [x for x in deltas if x != 0]
    if not d:
        return 1.0
    if len(d) > limit:
        d = sorted(d, key=abs, reverse=True)[:limit]
    observed = abs(sum(d))
    hits = sum(abs(sum(s * x for s, x in zip(signs, d))) >= observed - 1e-12
               for signs in product((1, -1), repeat=len(d)))
    return hits / 2 ** len(d)


def compare(candidate, control):
    pairs = pair(candidate, control)
    wins = sum(a["placed"] and not b["placed"] for a, b in pairs)
    losses = sum(b["placed"] and not a["placed"] for a, b in pairs)
    deltas = [a["score"] - b["score"] for a, b in pairs]
    return dict(
        n=len(pairs),
        placed=(sum(a["placed"] for a, _ in pairs), sum(b["placed"] for _, b in pairs)),
        placement_wins=wins, placement_losses=losses, mcnemar_p=mcnemar(wins, losses),
        mean_score_delta=sum(deltas) / len(deltas),
        both_placed_delta=[round(a["score"] - b["score"], 3) for a, b in pairs if a["placed"] and b["placed"]],
        score_wins=sum(x > 0 for x in deltas), score_losses=sum(x < 0 for x in deltas),
        sign_flip_p=sign_flip(deltas),
        actions_changed=sum(a["action"] != b["action"] for a, b in pairs),
        added_stops=sum(bool(a.get("stop")) and not b.get("stop") for a, b in pairs),
    )


def outcome(c, alpha=0.1):
    """+1 better, -1 worse, 0 unresolved. Count losses reject; wins need paired evidence.

    Ties in placement fall through to the paired within-case score test, so 12/12 vs 12/12
    is still separable by precision and 11/12 vs 11/12 by which cases moved."""
    up, down = c["placed"]
    if up < down:
        return -1
    if up > down:
        return 1 if min(c["mcnemar_p"], c["sign_flip_p"]) <= alpha else 0
    if c["sign_flip_p"] <= alpha:
        return 1 if c["mean_score_delta"] > 0 else -1
    return 0


def gate(candidate, incumbent, baselines=(), causal=()):
    """baselines: {name: arm} the candidate must beat. causal: {name: arm} ablations."""
    report = dict(vs={}, reasons=[])
    for role, arms in (("incumbent", {"incumbent": incumbent}), ("baseline", dict(baselines)),
                       ("causal", dict(causal))):
        for name, arm in arms.items():
            c = compare(candidate, arm)
            c["role"], c["outcome"] = role, outcome(c)
            report["vs"][name] = c
            if c["added_stops"]:
                report["reasons"].append(f"{name}: {c['added_stops']} added protective stops")
            if role == "causal" and c["actions_changed"] == 0:
                report["reasons"].append(f"{name}: identical executed actions, no causal evidence")
            elif c["outcome"] < 0:
                report["reasons"].append(f"{name}: candidate worse ({role})")
            elif c["outcome"] == 0:
                report["reasons"].append(f"{name}: no paired evidence candidate is better ({role})")
    report["promote"] = not report["reasons"]
    return report
