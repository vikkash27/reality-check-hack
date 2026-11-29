import importlib.util
from pathlib import Path
import unittest
try:
    import torch
except ImportError:
    torch=None

spec=importlib.util.spec_from_file_location('transfer',Path(__file__).parents[1]/'training/modular_perception/pose_transfer.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

@unittest.skipIf(torch is None,'torch not installed')
class TransferTests(unittest.TestCase):
    def test_legacy_hidden_channels_and_scores_preserved(self):
        old={'model.23.cv4.0.0.conv.weight':torch.randn(42,32,3,3),
             'model.23.cv4.0.1.conv.weight':torch.randn(42,42,3,3),
             'model.23.cv4.0.1.bn.running_mean':torch.randn(42),
             'model.23.cv4.0.2.weight':torch.randn(42,42,1,1),
             'model.23.cv3.0.2.weight':torch.randn(1,128,1,1),
             'model.0.conv.weight':torch.randn(16,3,3,3)}
        shapes=[(54,32,3,3),(54,54,3,3),(54,),(54,54,1,1),(4,128,1,1),(16,3,3,3)]
        target={k:torch.randn(shape) for k,shape in zip(old,shapes)}
        result,receipt=module.transfer_state(old,target)
        for key,value in old.items():
            self.assertTrue(torch.equal(result[key][tuple(slice(n) for n in value.shape)],value))
        self.assertEqual(receipt['source_elements'],sum(t.numel() for t in old.values()))
        self.assertTrue(torch.equal(result['model.23.cv3.0.2.weight'][1:],target['model.23.cv3.0.2.weight'][1:]))
        self.assertEqual(torch.count_nonzero(result['model.23.cv4.0.2.weight'][:42,42:]),0)
        self.assertTrue(torch.equal(result['model.23.cv4.0.2.weight'][42:],target['model.23.cv4.0.2.weight'][42:]))

    def test_unreviewed_shape_change_fails_closed(self):
        with self.assertRaises(ValueError):
            module.transfer_state({'model.0.weight':torch.zeros(2,2)}, {'model.0.weight':torch.zeros(3,3)})

    def test_missing_key_fails_closed(self):
        with self.assertRaises(ValueError):module.transfer_state({}, {'key':torch.zeros(1)})

    def test_shrink_fails_closed(self):
        with self.assertRaises(ValueError):
            module.transfer_state({'model.23.cv4.0.weight':torch.zeros(54)}, {'model.23.cv4.0.weight':torch.zeros(42)})


# File-system lineage tests do not require Ultralytics or a GPU.
class FineTuneLineageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import sys
        sys.path.insert(0,str(Path(__file__).parents[1]))
        from training.modular_perception import pose_finetune
        cls.finetune=pose_finetune

    def test_latest_checkpoint_requires_exact_completed_journal_hash(self):
        import json,tempfile
        from hashlib import sha256
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'weights').mkdir()
            (root/'weights/epoch0.pt').write_bytes(b'completed')
            (root/'weights/epoch1.pt').write_bytes(b'not-matching')
            rows=[dict(epoch=1,checkpoint_sha256=sha256(b'completed').hexdigest()),
                  dict(epoch=2,checkpoint_sha256='f'*64)]
            (root/'epoch_metrics.jsonl').write_text('\n'.join(json.dumps(row) for row in rows))
            result=self.finetune.latest_immutable(root)
            self.assertEqual(result['epoch'],1)
            self.assertEqual(result['sha256'],rows[0]['checkpoint_sha256'])

    def test_no_checkpoint_fails_without_scratch_fallback(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'epoch_metrics.jsonl').write_text('')
            with self.assertRaises(RuntimeError):self.finetune.latest_immutable(root)

    def test_dispatch_requires_lead_budget_and_release_pin(self):
        with self.assertRaises(ValueError):self.finetune.validate_config({})
        config=dict(job_id=self.finetune.RECOVERY_JOB,admission_queue_name=self.finetune.RECOVERY_QUEUE,gpu_type='H100',
                    admission_owner='01a2251b-7ca9-73c3-ad5d-f86c77297864',budget_reserved_usd=10,
                    release_sha256='f'*64,epochs=30,batch=16,preflight_call_id='fc-receipt',
                    checkpoint_pin=dict(epoch=6,path='/models/source/weights/epoch5.pt',sha256='e'*64))
        self.assertEqual(self.finetune.validate_config(config),config)
        self.assertEqual(self.finetune.validate_config({**config, 'preflight_call_id': None}, require_preflight=False)['job_id'],self.finetune.RECOVERY_JOB)
        with self.assertRaises(ValueError):self.finetune.validate_config({**config, 'checkpoint_pin': {}})
        with self.assertRaises(ValueError):self.finetune.validate_config({**config, 'gpu_type': 'A10G'})
        config['budget_reserved_usd']=20
        with self.assertRaises(ValueError):self.finetune.validate_config(config)

if __name__=='__main__':unittest.main()
