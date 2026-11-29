"""Production admission and allocation rejection tests; these are not GPU results."""
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from data_pipeline.modular_perception.capture import PACK_REVISION
from training.modular_perception.certify import approved_shards, freeze
from training.modular_perception.launch import PROFILES, reserve, reservation, artifact_path, reserve_runtime_extension


class Admission(unittest.TestCase):
    def test_old_pilot_rejected_before_reading(self):
        with self.assertRaisesRegex(ValueError, 'never a pilot'):
            list(approved_shards(dict(schema='modular-production-approval-v1',
                 status='APPROVED', production_run_id='label-pilot-20261129b')))

    def test_unapproved_rejected_before_reading(self):
        with self.assertRaisesRegex(ValueError, 'explicitly approve'):
            list(approved_shards(dict(status='PENDING')))

    def test_no_cross_run_sources(self):
        approval = dict(schema='modular-production-approval-v1', status='APPROVED',
                        production_run_id='new-production', run_root='/data/frames/new-production',
                        participant_revision=PACK_REVISION, label_writer_sha256='a'*64,
                        shards=[dict(path='/data/frames/old-production/shard', manifest_sha256='b'*64)])
        with self.assertRaisesRegex(ValueError, 'escapes production'):
            list(approved_shards(approval))

    def test_smaller_tranche_cannot_be_certified(self):
        with self.assertRaisesRegex(ValueError, '10000'):
            freeze('/nonexistent-approval', '/unused', minimum_images=9999)

    def test_wrong_writer_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            shard = Path(tmp)/'frames/new/shard'; shard.mkdir(parents=True)
            raw = b'{}'; (shard/'manifest.json').write_bytes(raw)
            approval = dict(schema='modular-production-approval-v1', status='APPROVED',
                production_run_id='new', run_root=str(shard.parent), participant_revision=PACK_REVISION,
                label_writer_sha256='a'*64, shards=[dict(path=str(shard), manifest_sha256=sha256(raw).hexdigest())])
            with patch('training.modular_perception.certify.verify_shard', return_value=({'label_writer_sha256':'c'*64}, [])):
                with self.assertRaisesRegex(ValueError, 'unapproved writer'):
                    list(approved_shards(approval, volume_root=Path(tmp)))


class MountPaths(unittest.TestCase):
    def test_modal_symlink_mount_keeps_logical_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            actual = Path(tmp)/'actual'; actual.mkdir()
            mount = Path(tmp)/'data'; mount.symlink_to(actual, target_is_directory=True)
            self.assertEqual(artifact_path(mount/'datasets/v1', root=mount), mount/'datasets/v1')
            (actual/'escape').symlink_to(Path(tmp).parent, target_is_directory=True)
            with self.assertRaises(ValueError):
                artifact_path(mount/'escape/other', root=mount)
            with self.assertRaises(ValueError):
                artifact_path(mount/'../other', root=mount)


class Allocation(unittest.TestCase):
    def test_full_plan_has_headroom(self):
        self.assertLess(sum(reservation(p) for p in PROFILES) + 25, 350)

    def test_duplicate_or_over_budget_launch_denied(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'ledger.json'
            deadline = (datetime.now(timezone.utc)+timedelta(hours=4)).isoformat()
            reserve(path, 'first', 'segment', deadline_utc=deadline)
            with self.assertRaisesRegex(ValueError, 'already reserved'):
                reserve(path, 'first', 'segment', deadline_utc=deadline)
            ledger = json.loads(path.read_text()); ledger['allocation_usd'] = 30
            path.write_text(json.dumps(ledger))
            with self.assertRaisesRegex(ValueError, 'exceed'):
                reserve(path, 'second', 'segment', deadline_utc=deadline)

    def test_productive_runtime_extension_is_funded_before_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'ledger.json'
            deadline=(datetime.now(timezone.utc)+timedelta(hours=12)).isoformat()
            original=reserve(path,'seg','segment',deadline_utc=deadline)
            extended,authorization=reserve_runtime_extension(path,'seg',7200)
            self.assertGreater(extended['reserved_total_usd'],original['reserved_total_usd'])
            self.assertEqual(authorization['funded_seconds'],7200)
            unchanged=path.read_bytes()
            with self.assertRaisesRegex(ValueError,'increase previously funded'):
                reserve_runtime_extension(path,'seg',7200)
            self.assertEqual(path.read_bytes(),unchanged)
            ledger=json.loads(path.read_text());ledger['allocation_usd']=extended['reserved_total_usd']
            path.write_text(json.dumps(ledger))
            with self.assertRaisesRegex(ValueError,'allocation increase'):
                reserve_runtime_extension(path,'seg',21600)

    def test_deadline_is_real_guard(self):
        with self.assertRaisesRegex(ValueError, 'deadline headroom'):
            reserve('/unused/ledger', 'late', 'segment', deadline_utc='2000-01-01T00:00:00Z')


if __name__ == '__main__':
    unittest.main()
