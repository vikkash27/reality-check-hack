"""Schedule unique reset IDs across local workers; apply upload backpressure before dispatch."""

import argparse
import fcntl
import json
import time
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

from .episode import one
from .protocol import FAMILIES, QUOTAS, case


def pending_bytes(root):
    size = 0
    for path in (root / "pending").glob("*.tar"):
        try:
            size += path.stat().st_size
        except FileNotFoundError:
            pass
    return size


def collect(root, workers):
    assigned = defaultdict(set)
    accepted = Counter()
    for path in (root / "ledger").glob("*.json"):
        m = json.loads(path.read_text())
        group = m["split"], m["family"]
        assigned[group].add(m["ordinal"])
        accepted[group] += m["admitted"]
    plan = {
        (s, f): QUOTAS[f] if s == "train" else 4
        for s in ("train", "validation")
        for f in FAMILIES
    }
    flights = {}
    external = set()
    reservation = root / "cloud/pilot05/leases.json"
    leases = (
        [
            r
            for _, items in json.loads(reservation.read_text())["jobs"]
            for r in items
            if "recover_trajectory" not in r
        ]
        if reservation.exists()
        else []
    )
    with ProcessPoolExecutor(workers, max_tasks_per_child=12) as pool:
        while True:
            for path in (root / "cloud").glob("*/*.ready.json"):
                if path.name in external:
                    continue
                for m in json.loads(path.read_text())["receipt"]["attempts"]:
                    group = m["split"], m["family"]
                    if m["ordinal"] not in assigned[group]:
                        assigned[group].add(m["ordinal"])
                        accepted[group] += m["admitted"]
                external.add(path.name)
            remaining = Counter()
            if not (reservation.parent / "closed.json").exists():
                remaining.update(
                    (r["split"], r["family"])
                    for r in leases
                    if r["ordinal"] not in assigned[r["split"], r["family"]]
                )
            while len(flights) < workers and pending_bytes(root) < 430 * 1024**2:
                offered = accepted + Counter(flights.values())
                eligible = [g for g in plan if offered[g] + remaining[g] < plan[g]]
                if not eligible:
                    break
                group = min(eligible, key=lambda g: (offered[g], g))
                i = 0
                while i in assigned[group]:
                    i += 1
                assigned[group].add(i)
                item = case(group[1], i, group[0])
                flights[pool.submit(one, item, root)] = group
            if not flights:
                if all(accepted[g] == target for g, target in plan.items()):
                    return
                time.sleep(1)
                continue
            for job in wait(flights, return_when=FIRST_COMPLETED).done:
                group = flights.pop(job)
                m = job.result()
                accepted[group] += m["admitted"]
                print(
                    m["seed"],
                    *group,
                    m["success"],
                    round(m["seconds"], 1),
                    dict(accepted),
                    flush=True,
                )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=6)
    a = p.parse_args()
    from .protocol import require_active

    require_active(a.root)
    with (a.root / "collector.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        collect(a.root, a.workers)


if __name__ == "__main__":
    main()
