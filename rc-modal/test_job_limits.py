"""CPU-only regressions for future A dispatch accounting and retry ownership."""
from concurrent.futures import ThreadPoolExecutor
import asyncio
import json
from pathlib import Path
import tempfile
import unittest

from unittest.mock import AsyncMock, patch
from rcgen.job_limits import prepare_render_retry, reserve_wave_budget, commit_metadata


class JobLimitsTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.ledger = self.root / 'ledger.json'

    def test_reserves_three_attempts_and_prior_spend(self):
        result = reserve_wave_budget(self.ledger, 'wave-one', 24, 10)
        self.assertEqual(result['render_timeout_s'], 1800)
        self.assertEqual(result['maximum_attempts'], 3)
        self.assertAlmostEqual(result['compute_reservation_usd'], 24 * .5 * 3 * .1266)
        self.assertAlmostEqual(result['inclusive_reserved_usd'], 73.19 + result['reservation_usd'])

    def test_repair_includes_read_only_audit_cost(self):
        result = reserve_wave_budget(self.ledger, 'repair', 9, 7, audit_jobs=32)
        self.assertAlmostEqual(result['reservation_usd'], 6.9118)
        self.assertAlmostEqual(result['inclusive_reserved_usd'], 80.1018)

    def test_metadata_commit_retries_twice_then_succeeds(self):
        commit = AsyncMock(side_effect=[RuntimeError('transient'), RuntimeError('transient'), None])
        with patch('rcgen.job_limits.asyncio.sleep', new=AsyncMock()):
            asyncio.run(commit_metadata(commit))
        self.assertEqual(commit.await_count, 3)

    def test_metadata_commit_failure_is_bounded(self):
        commit = AsyncMock(side_effect=RuntimeError('persistent'))
        with patch('rcgen.job_limits.asyncio.sleep', new=AsyncMock()):
            with self.assertRaisesRegex(RuntimeError, 'persistent'):
                asyncio.run(commit_metadata(commit))
        self.assertEqual(commit.await_count, 3)

    def test_requires_explicit_budget(self):
        for approved in (0, -1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                reserve_wave_budget(self.ledger, 'wave-one', 24, approved)
        self.assertFalse(self.ledger.exists())

    def test_rejects_over_approved_or_inclusive_budget(self):
        with self.assertRaises(ValueError):
            reserve_wave_budget(self.ledger, 'too-cheap', 24, 1)
        with self.assertRaises(ValueError):
            reserve_wave_budget(self.ledger, 'too-large', 497, 200)
        self.assertFalse(self.ledger.exists())

    def test_duplicate_run_cannot_dispatch_again(self):
        reserve_wave_budget(self.ledger, 'wave-one', 24, 10)
        with self.assertRaises(FileExistsError):
            reserve_wave_budget(self.ledger, 'wave-one', 24, 10)

    def test_concurrent_reservations_cannot_overspend(self):
        def reserve(run):
            try:
                reserve_wave_budget(self.ledger, run, 60, 20)
                return True
            except ValueError:
                return False
        with ThreadPoolExecutor(max_workers=2) as pool:
            accepted = list(pool.map(reserve, ('wave-one', 'wave-two')))
        self.assertEqual(sum(accepted), 1)
        ledger = json.loads(self.ledger.read_text())
        self.assertEqual(len(ledger['reservations']), 1)

    def test_same_call_quarantines_interrupted_attempt(self):
        directory = self.root / 'task' / '0000100'
        quarantine = self.root / 'quarantine'
        prepare_render_retry(directory, 'fc-own', quarantine)
        partial = directory.parent / '.0000100.partial-abcd'
        partial.mkdir()
        (partial / 'retained.png').write_bytes(b'partial')
        Path(str(directory) + '.lock').mkdir()
        prepare_render_retry(directory, 'fc-own', quarantine)
        self.assertFalse(partial.exists())
        self.assertEqual(len(list(quarantine.glob('*/.0000100.partial-abcd/retained.png'))), 1)

    def test_competing_call_cannot_move_live_partial(self):
        directory = self.root / 'task' / '0000100'
        prepare_render_retry(directory, 'fc-own', self.root / 'quarantine')
        partial = directory.parent / '.0000100.partial-abcd'
        partial.mkdir()
        with self.assertRaises(FileExistsError):
            prepare_render_retry(directory, 'fc-other', self.root / 'quarantine')
        self.assertTrue(partial.exists())

    def test_completed_shard_is_preserved(self):
        directory = self.root / 'task' / '0000100'
        directory.mkdir(parents=True)
        (directory / 'manifest.json').write_text('{}')
        with self.assertRaises(FileExistsError):
            prepare_render_retry(directory, 'fc-own', self.root / 'quarantine')
        self.assertEqual((directory / 'manifest.json').read_text(), '{}')


if __name__ == '__main__':
    unittest.main()
