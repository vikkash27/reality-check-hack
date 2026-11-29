"""Admission gates that guard the asynchronous training handoff."""
import unittest
from .eligibility import make_allowlist, validate_run_id


class EligibilityTests(unittest.TestCase):
    def row(self, parent='one', split='train', images=150):
        return dict(output='/data/frames/labels-corrected-test/eval/task/1000000',
                    parent_ids=[parent], images=images, counts={split: images},
                    rooms={'lab': 25}, manifest_sha256='a' * 64, hashes_verified=904)

    def test_old_output_excluded(self):
        for run in ['label-pilot-20261129b', '../labels-corrected-test', 'old']:
            with self.assertRaises(ValueError):
                validate_run_id(run)
        row = self.row()
        row['output'] = row['output'].replace('labels-corrected-test', 'label-pilot-20261129b')
        with self.assertRaises(ValueError):
            make_allowlist([row], 'labels-corrected-test')

    def test_duplicate_parents_rejected(self):
        with self.assertRaises(ValueError):
            make_allowlist([self.row(), self.row()], 'labels-corrected-test')

    def test_validation_required_at_threshold(self):
        train = self.row(images=10050)
        self.assertFalse(make_allowlist([train], 'labels-corrected-test')['eligible'])
        val = self.row(parent='two', split='val')
        self.assertTrue(make_allowlist([train, val], 'labels-corrected-test')['eligible'])


if __name__ == '__main__':
    unittest.main()
