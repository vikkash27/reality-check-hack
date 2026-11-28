"""SDK regression checks for review markers, retries and human edits.

Run in the optional Encord environment with:
python -m unittest evaluation.encord_review.test_encord_agent
"""

import json
import unittest
from types import SimpleNamespace

from evaluation.encord_review import encord_agent as agent

try:
    from encord.objects import LabelRowV2
    from encord.objects.ontology_structure import OntologyStructure
    from encord.orm.storage import CustomerProvidedVideoMetadata
except ImportError:
    LabelRowV2 = None


@unittest.skipIf(LabelRowV2 is None, "Install encord==0.2.3 for SDK regression checks")
class AgentTests(unittest.TestCase):
    def setUp(self):
        definitions = [
            ("Observed event", "radio", agent.EVENTS),
            ("First observable failure", "radio", agent.FAILURES),
            ("Evidence visibility", "radio", agent.VISIBILITY),
            ("Camera evidence", "checklist", agent.CAMERAS),
            ("Confidence", "radio", agent.CONFIDENCE),
            ("Observation note", "text", {}),
        ]
        classes = []
        for number, (name, kind, choices) in enumerate(definitions, 1):
            attribute = {
                "id": "1",
                "featureNodeHash": f"attribute{number}",
                "name": "Frame · " + name,
                "type": kind,
                "required": False,
                "dynamic": False,
            }
            if choices:
                attribute["options"] = [
                    {
                        "id": str(i),
                        "featureNodeHash": f"option{number}-{i}",
                        "label": label,
                        "value": key,
                    }
                    for i, (key, label) in enumerate(choices.items(), 1)
                ]
            classes.append(
                {
                    "id": str(number),
                    "featureNodeHash": f"class{number}",
                    "attributes": [attribute],
                }
            )
        self.ontology = OntologyStructure.from_dict(
            {"objects": [], "classifications": classes}
        )
        self.row = LabelRowV2.from_media_metadata(
            SimpleNamespace(structure=self.ontology),
            CustomerProvidedVideoMetadata(
                fps=20,
                duration=5,
                width=1920,
                height=400,
                file_size=1000,
                mime_type="video/mp4",
            ),
        )
        self.clip = {
            "clip_id": "R-4f2a",
            "sha256": "a" * 64,
            "frame_count": 100,
            "events": [
                {
                    "start_frame": 0,
                    "end_frame": 20,
                    "event": "acquired",
                    "first_failure": "none_observed",
                    "assessment": "visible",
                    "camera_roles": ["wrist"],
                    "confidence": "high",
                    "note": "Visible grasp",
                },
                {
                    "start_frame": 10,
                    "end_frame": 20,
                    "event": "rim_rest",
                    "first_failure": "rim_landing",
                    "assessment": "uncertain",
                    "camera_roles": ["left"],
                    "confidence": "low",
                    "note": "Possible rim rest",
                },
            ],
        }

    def add(self):
        return agent.add_predictions(self.row, self.ontology, self.clip, "test-vision")

    def test_overlapping_windows_preserved_at_one_review_marker(self):
        self.assertEqual(self.add(), 6)
        instances = {
            c.classification_name: c for c in self.row.get_classification_instances()
        }
        note = json.loads(instances["Frame · Observation note"].get_answer())
        self.assertEqual(note["proposals"], self.clip["events"])
        self.assertEqual(note["review_marker_frame"], 20)
        self.assertEqual(
            instances["Frame · Observed event"].get_answer().label,
            "Resting on pocket rim",
        )
        self.assertEqual(instances["Frame · Confidence"].get_answer().label, "Low")
        self.assertEqual(
            len(self.row.get_frame_view(20).get_classification_instances()), 6
        )
        self.assertEqual(
            len(self.row.get_frame_view(19).get_classification_instances()), 0
        )

    def test_exact_retry_does_not_duplicate(self):
        self.add()
        before = {
            c.classification_hash: agent.signature(c)
            for c in self.row.get_classification_instances()
        }
        self.add()
        self.assertEqual(
            before,
            {
                c.classification_hash: agent.signature(c)
                for c in self.row.get_classification_instances()
            },
        )

    def test_changed_prediction_cannot_replace_existing_labels(self):
        self.add()
        self.clip["events"][0]["note"] = "Changed inference"
        with self.assertRaisesRegex(ValueError, "Existing labels require human review"):
            self.add()

    def test_human_edit_cannot_be_overwritten(self):
        self.add()
        self.row.get_classification_instances()[0].manual_annotation = True
        with self.assertRaisesRegex(ValueError, "edited"):
            self.add()

    def test_origin_flags_survive_sdk_serialization(self):
        self.add()
        before = {
            c.classification_hash: agent.signature(c)
            for c in self.row.get_classification_instances()
        }
        serialized = self.row.to_encord_dict()
        for classification in serialized["classification_answers"].values():
            self.assertFalse(classification["manualAnnotation"])
            self.assertFalse(classification["classifications"][0]["manualAnnotation"])
        self.row.from_labels_dict(serialized)
        self.assertEqual(
            before,
            {
                c.classification_hash: agent.signature(c)
                for c in self.row.get_classification_instances()
            },
        )

    def test_origin_recovery_requires_explicit_flag_and_exact_content(self):
        self.add()
        for instance in self.row.get_classification_instances():
            instance.manual_annotation = True
            for answer in instance.get_all_static_answers():
                answer.is_manual_annotation = True
        with self.assertRaises(ValueError):
            self.add()
        agent.add_predictions(
            self.row, self.ontology, self.clip, "test-vision", repair_origin=True
        )
        self.assertTrue(
            all(
                not c.manual_annotation for c in self.row.get_classification_instances()
            )
        )
        self.clip["events"][0]["note"] = "Changed"
        with self.assertRaises(ValueError):
            agent.add_predictions(
                self.row, self.ontology, self.clip, "test-vision", repair_origin=True
            )

    def test_frame_count_mismatch_is_rejected_before_writes(self):
        self.clip["frame_count"] = 101
        with self.assertRaisesRegex(ValueError, "frame count"):
            self.add()
        self.assertEqual(self.row.get_classification_instances(), [])


if __name__ == "__main__":
    unittest.main()
