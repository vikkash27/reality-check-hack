"""Reserve bounded CPU retries and preserve committed label shards."""
import asyncio
import fcntl
import json
import math
from pathlib import Path
import uuid


RENDER_TIMEOUT_S = 1800
RENDER_RETRIES = 2
A_PRIOR_RESERVATION_USD = 73.19
A_CEILING_USD = 100.0
COORDINATOR_TIMEOUT_S = 10800


def reserve_wave_budget(ledger_path, run_id, jobs, approved_usd, *, audit_jobs=0):
    """Reserve all three attempts before dispatch under the inclusive A ceiling."""
    if min(jobs, audit_jobs) < 0 or jobs + audit_jobs < 1 or not math.isfinite(approved_usd) or approved_usd <= 0:
        raise ValueError('A positive explicit CPU budget and job count are required')
    worker_hourly = 2 * .04730 + 4 * .008
    compute = (jobs * RENDER_TIMEOUT_S * (RENDER_RETRIES + 1) + audit_jobs * 900) / 3600 * worker_hourly
    # Three hours cover sequential retries and $4 covers incremental startup/storage.
    reservation = compute + COORDINATOR_TIMEOUT_S / 3600 * (.04730 + 2 * .008) + 4
    if reservation > approved_usd:
        raise ValueError(f'Worst-case reservation ${reservation:.2f} exceeds approved ${approved_usd:.2f}')
    ledger_path = Path(ledger_path)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else {
            'schema': 'a-cpu-reservations-v1', 'prior_reserved_usd': A_PRIOR_RESERVATION_USD,
            'ceiling_usd': A_CEILING_USD, 'reservations': {}}
        if run_id in ledger['reservations']:
            raise FileExistsError(f'Run already reserved: {run_id}')
        total = ledger['prior_reserved_usd'] + sum(r['reservation_usd'] for r in ledger['reservations'].values())
        if total + reservation > A_CEILING_USD:
            raise ValueError(f'Inclusive A reservation ${total + reservation:.2f} exceeds $100')
        record = dict(jobs=jobs, audit_jobs=audit_jobs, render_timeout_s=RENDER_TIMEOUT_S,
                      automatic_retries=RENDER_RETRIES, maximum_attempts=RENDER_RETRIES + 1,
                      compute_reservation_usd=compute, reservation_usd=reservation,
                      approved_usd=approved_usd, inclusive_reserved_usd=total + reservation)
        ledger['reservations'][run_id] = record
        temporary = ledger_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(ledger, indent=2, allow_nan=False) + '\n')
        temporary.replace(ledger_path)
    return record


def prepare_render_retry(directory, call_id, quarantine_root):
    """Only the same durable call may quarantine its own interrupted attempt."""
    directory = Path(directory)
    if (directory / 'manifest.json').is_file():
        raise FileExistsError(f'Completed immutable shard must be reused: {directory}')
    directory.parent.mkdir(parents=True, exist_ok=True)
    owner = directory.parent / f'.{directory.name}.render-call'
    try:
        with owner.open('x') as handle:
            handle.write(call_id)
    except FileExistsError:
        if owner.read_text() != call_id:
            raise FileExistsError(f'Shard belongs to another active call: {directory}')
    candidates = [directory, Path(str(directory) + '.lock')]
    candidates += list(directory.parent.glob(f'.{directory.name}.partial-*'))
    for candidate in candidates:
        if candidate.exists():
            quarantine = Path(quarantine_root) / uuid.uuid4().hex / candidate.name
            quarantine.parent.mkdir(parents=True, exist_ok=True)
            candidate.rename(quarantine)
    return owner


async def commit_metadata(commit):
    """Bound metadata publication to three idempotent commit attempts."""
    for attempt in range(3):
        try:
            await commit()
            return
        except Exception:
            if attempt == 2:
                raise
            await asyncio.sleep(2 ** attempt)
