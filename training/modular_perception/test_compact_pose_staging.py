"""Expanded host classes must retain their declared keypoint slots and wire shape."""
import unittest

from training.modular_perception.compact_pose_staging import validate_label


class CompactPoseWireTests(unittest.TestCase):
    def row(self, class_id, slot):
        values = [class_id, .5, .5, .2, .2] + [0.] * 54
        values[5 + 3 * slot:8 + 3 * slot] = [.3, .4, 2]
        return ' '.join(map(str, values)).encode()

    def test_each_host_uses_its_own_slot(self):
        expected = [(0, 0, 'fixture'), (1, 14, 'bolt_post'),
                    (2, 16, 'nut_support'), (3, 17, 'washer_support')]
        for class_id, slot, name in expected:
            self.assertEqual(validate_label(self.row(class_id, slot)), {name: 1})

    def test_wrong_host_slot_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'another physical host'):
            validate_label(self.row(1, 16))

    def test_legacy_shape_is_rejected(self):
        with self.assertRaisesRegex(ValueError, '59 finite'):
            validate_label(b'0 .5 .5 .2 .2 ' + b'0 ' * 42)

    def test_nonfinite_value_is_rejected(self):
        with self.assertRaisesRegex(ValueError, '59 finite'):
            validate_label(self.row(0, 0).replace(b'0.5', b'nan', 1))

    def test_duplicate_host_row_is_rejected(self):
        row = self.row(2, 16)
        with self.assertRaisesRegex(ValueError, 'Duplicate host'):
            validate_label(row + b'\n' + row)


if __name__ == '__main__':
    unittest.main()
