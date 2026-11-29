"""Local reservations for B's $285 v1 envelope; $65 is allocated separately to v0."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path

LIMIT_USD = 285.
# Official modal.com/pricing, checked 2026-11-29. No paid region/nonpreemptible.
H100_SECOND = .001097
CPU_SECOND = .0000131
GIB_SECOND = .00000222
PROFILES = {
    'watch': dict(gpus=0, cpus=1, gib=2, timeout=10800),
    'export': dict(gpus=0, cpus=4, gib=8, timeout=600),
    'prepare': dict(gpus=0, cpus=2, gib=4, timeout=600),
    'freeze': dict(gpus=0, cpus=16, gib=16, timeout=1800, retries=2),
    'segment-smoke': dict(gpus=4, cpus=16, gib=128, timeout=900),
    'pose-smoke': dict(gpus=1, cpus=16, gib=64, timeout=900),
    'segment': dict(gpus=4, cpus=16, gib=128, timeout=5400),
    'pose': dict(gpus=1, cpus=16, gib=64, timeout=5400),
}


def reservation(profile):
    row = PROFILES[profile]
    # Include maximum 900s container startup plus120s drain beyond function timeout.
    return round((1+row.get('retries',0)) * (row['timeout'] + 1020) * (row['gpus'] * H100_SECOND +
                 row['cpus'] * CPU_SECOND + row['gib'] * GIB_SECOND) * 1.25, 4)


def reserve(path, job_id, profile, *, deadline_utc):
    path = Path(path)
    deadline = datetime.fromisoformat(deadline_utc.replace('Z', '+00:00'))
    if deadline.tzinfo is None:
        raise ValueError('Deadline must include UTC offset')
    now = datetime.now(timezone.utc)
    if (deadline - now).total_seconds() < PROFILES[profile]['timeout'] + 1020:
        raise ValueError('Insufficient deadline headroom for bounded job')
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = Path(str(path) + '.lock')
    lock.mkdir()  # fail closed if another launch or stale lock needs investigation
    try:
        ledger = json.loads(path.read_text()) if path.exists() else {
            'schema': 'modular-training-budget-v1', 'allocation_usd': LIMIT_USD,
            'build_storage_reserve_usd': 25., 'jobs': []}
        if any(row['job_id'] == job_id for row in ledger['jobs']):
            raise ValueError('Job ID already reserved; retries need a fresh ID and reservation')
        cost = reservation(profile)
        total = ledger['build_storage_reserve_usd'] + sum(row['reservation_usd'] for row in ledger['jobs']) + cost
        if total > min(LIMIT_USD, ledger['allocation_usd']):
            raise ValueError(f'Additional B allocation would exceed ${LIMIT_USD}: ${total:.2f}')
        ledger['jobs'].append(dict(job_id=job_id, profile=profile, reservation_usd=cost,
                                  created_at=now.isoformat(), deadline_utc=deadline.isoformat()))
        ledger['reserved_total_usd'] = round(total, 4)
        temporary = path.with_suffix('.partial')
        with temporary.open('w') as stream:
            json.dump(ledger, stream, indent=2); stream.flush(); os.fsync(stream.fileno())
        temporary.replace(path)
        return ledger
    finally:
        lock.rmdir()


def artifact_path(path, *, root=Path('/data')):
    """Retain stable mount spelling while rejecting traversal and symlink escape."""
    path = Path(os.path.abspath(str(path)))
    root = Path(root).absolute()
    if (not path.is_relative_to(root) or path == root or
            not path.resolve().is_relative_to(root.resolve())):
        raise ValueError('All immutable artifacts must live below the assigned Volume root')
    return path
