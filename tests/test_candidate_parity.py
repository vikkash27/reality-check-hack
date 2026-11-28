from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools.candidate_parity import gate


class CandidateParityTests(unittest.TestCase):
    def test_inventory_identifies_changes_including_non_python_assets(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "manifest.json").write_text("{}")
            (root / "right.jpg").write_bytes(b"before")
            expected = gate.inventory(root)
            (root / "right.jpg").write_bytes(b"after")
            (root / "manifest.json").unlink()
            (root / ".hidden").write_bytes(b"extra")
            with self.assertRaisesRegex(ValueError, r"missing=.*manifest.json.*extra=.*hidden.*changed=.*right.jpg"):
                gate.compare("participant", gate.inventory(root), expected)

    def test_rejects_symlink_instead_of_hashing_its_target(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "asset").write_text("asset")
            (root / "alias").symlink_to(root / "asset")
            with self.assertRaisesRegex(ValueError, "Unexpected file type"):
                gate.inventory(root)

    def test_failed_build_leaves_no_candidate(self):
        # Unit suite also runs in shallow clones without the frozen release refs.
        with TemporaryDirectory() as temp:
            root = Path(temp)
            output = root / "candidate"
            with patch.object(gate, "archive", side_effect=ValueError("missing release")):
                with self.assertRaisesRegex(ValueError, "missing release"):
                    gate.build(output, root / "weights")
            self.assertEqual(list(root.iterdir()), [])
            output.mkdir()
            with self.assertRaises(FileExistsError):
                gate.build(output, root / "weights")

    def test_identity_uses_the_runtime_canonical_format(self):
        self.assertEqual(gate.identity({"b": "2", "a": "1"}), gate.digest(b'{"a":"1","b":"2"}'))

    def test_measured_replay_rejects_first_command_or_terminal_drift(self):
        import json
        import shutil
        from tools.candidate_parity.compare import measure

        evidence = Path(gate.__file__).parent / "evidence/replay"
        self.assertEqual(len(measure(evidence)["cases"]), 8)
        for event_name in ("first", "journal"):
            with self.subTest(event=event_name), TemporaryDirectory() as temp:
                replica = Path(temp) / "replay"
                shutil.copytree(evidence, replica)
                path = replica / "events.jsonl"
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                record = next(data for key, data in rows if key == event_name)
                if event_name == "first":
                    record["action"]["actions"][0]["gripper"] = 0.5
                else:
                    record["last_engine_state_hash"] = "0" * 64
                path.write_text("".join(json.dumps(row) + "\n" for row in rows))
                with self.assertRaisesRegex(ValueError, "first command chunk|terminal physics"):
                    measure(replica)
