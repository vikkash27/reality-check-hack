"""Regression guards for manual dataset assignments and grouped source views."""
import copy
import unittest

from training.modular_perception.parent_split import assign_parent


class ParentSplitGuardTests(unittest.TestCase):
    def fixture(self, room='office', task='familiar'):
        record = dict(parent_id='parent', task_id=task, episode=dict(room=room),
                      seed=100000, profile='eval', split='val',
                      frames=[dict(parent_id='parent', split='val', role=role, view=view)
                              for role in ('current', 'goal')
                              for view in ('wrist', 'left', 'right')])
        manifest = dict(parents=dict(parent='val'), held_out_rooms=['office'],
                        held_out_tasks=['unseen_combo'], parent_metadata={
                            'parent': dict(task_id=task, room=room, seed=100000,
                                           profile='eval', source_split='val')})
        return record, manifest

    def test_office_assignment_alone_cannot_enter_training(self):
        record, manifest = self.fixture()
        manifest['parents']['parent'] = 'train'
        with self.assertRaisesRegex(ValueError, 'cannot enter training'):
            assign_parent(record, manifest)

    def test_combo_assignment_alone_cannot_enter_training(self):
        record, manifest = self.fixture(room='workshop', task='unseen_combo')
        manifest['parents']['parent'] = 'train'
        with self.assertRaisesRegex(ValueError, 'cannot enter training'):
            assign_parent(record, manifest)

    def test_reserve_retains_whole_parent(self):
        record, manifest = self.fixture()
        manifest['parents']['parent'] = 'reserve'
        self.assertEqual(assign_parent(record, manifest), 'reserve')
        partial = copy.deepcopy(record)
        partial['frames'].pop()
        with self.assertRaisesRegex(ValueError, 'six views'):
            assign_parent(partial, manifest)

    def test_record_identity_cannot_be_changed_to_fit_assignment(self):
        record, manifest = self.fixture()
        record['split'] = 'train'
        manifest['parents']['parent'] = 'train'
        with self.assertRaisesRegex(ValueError, 'identity differs'):
            assign_parent(record, manifest)


if __name__ == '__main__':
    unittest.main()
