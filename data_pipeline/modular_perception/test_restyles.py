"""Restyle admission rejects leakage, moved geometry and paid-action provenance."""
import copy
from pathlib import Path
import tempfile
import unittest
import numpy as np
from PIL import Image
from .restyles import checksum, validate_restyle


class RestyleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'manifest.json').write_text('{}')
        Image.new('RGB', (640, 360), color='grey').save(self.root / 'rgb.png')
        self.mask = np.zeros((360, 640), dtype=np.uint16)
        self.mask[20:100, 40:120] = 1
        Image.fromarray(self.mask).save(self.root / 'mask.png')
        self.record = dict(parent_id='parent', split='train')
        self.frame = dict(split='train', image='rgb.png', instance_mask='mask.png',
                          role='current', view='left', keypoints={'xy': [[50., 50.]] * 14})
        self.meta = dict(schema='modular-perception-external-restyle-v1', origin='teammate',
                         producer='Teammate A', provider='flux', model='FLUX appearance revision abc',
                         parent_id='parent', split='train',
                         source_manifest_sha256=checksum(self.root / 'manifest.json'),
                         source_image_sha256=checksum(self.root / 'rgb.png'),
                         image_sha256=checksum(self.root / 'rgb.png'),
                         geometry_review=dict(status='PASS', reviewer='Reviewer B',
                            image_sha256=checksum(self.root / 'rgb.png'),
                            instance_mask='mask.png', instance_mask_sha256=checksum(self.root / 'mask.png'),
                            keypoints_xy=[[50., 50.]] * 14))

    def admit(self, meta=None, record=None):
        return validate_restyle(self.root, record or self.record, self.frame,
                                self.root / 'rgb.png', meta or self.meta, evidence_root=self.root)

    def test_reviewed_geometry_and_lineage_pass(self):
        self.assertEqual(self.admit()['parent_id'], 'parent')

    def test_test_or_val_cannot_be_augmented(self):
        with self.assertRaises(ValueError):
            self.admit(record=dict(parent_id='parent', split='val'))

    def test_wrong_parent_and_action_model_rejected(self):
        for field, value in [('parent_id', 'other'), ('model', 'FLUX.3 Action')]:
            meta=copy.deepcopy(self.meta); meta[field]=value
            with self.assertRaises(ValueError): self.admit(meta)

    def test_missing_independent_review_rejected(self):
        meta=copy.deepcopy(self.meta); meta['geometry_review']['reviewer']='Teammate A'
        with self.assertRaises(ValueError): self.admit(meta)

    def test_moved_boundary_and_landmark_rejected(self):
        altered=self.mask.copy(); altered[50, 50]=0
        Image.fromarray(altered).save(self.root / 'altered.png')
        meta=copy.deepcopy(self.meta)
        meta['geometry_review'].update(instance_mask='altered.png',
                                        instance_mask_sha256=checksum(self.root / 'altered.png'))
        with self.assertRaises(ValueError): self.admit(meta)
        meta=copy.deepcopy(self.meta); meta['geometry_review']['keypoints_xy'][0]=[53., 50.]
        with self.assertRaises(ValueError): self.admit(meta)


if __name__ == '__main__':
    unittest.main()
