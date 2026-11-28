import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from evaluation.playground_policy import check_tracked_files, export_source
from evaluation.playground_recordings import Recordings


class RecordingTests(unittest.TestCase):
    def test_frame_lookup_is_bounded_to_recorded_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "data-v1"
            store = Recordings(root)
            key = "bolt_to_tray_s10004_clean"
            directory = root / key
            images = directory / "images" / "wrist"
            images.mkdir(parents=True)
            (directory / "episode.json").write_text("{}")
            (images / "0000.jpg").write_bytes(b"jpeg")
            self.assertEqual(store.jpeg(key, "wrist", "0"), b"jpeg")
            for camera, step in (("../", "0"), ("wrist", "../0"), ("wrist", "１")):
                with self.assertRaises(ValueError):
                    store.jpeg(key, camera, step)
            with self.assertRaises(ValueError):
                store.jpeg("../" + key, "wrist", "0")
            outside = Path(temporary) / "private"
            outside.write_bytes(b"private")
            (images / "0001.jpg").symlink_to(outside)
            with self.assertRaises(ValueError):
                store.jpeg(key, "wrist", "1")

    def test_frame_labels_preserve_recovery_and_injection(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = Recordings(temporary)
            key = "bolt_to_tray_s10004_missed_grasp_retry"
            directory = Path(temporary) / key
            directory.mkdir()
            (directory / "episode.json").write_text("{}")
            row = {"step":0,"stage":"retry","segment":"recovery","injected":False,"imitation_ok":True,
                   "proprio":{"gripper":.07},"sent_action":[0]*6+[1]}
            (directory / "steps.jsonl").write_text(json.dumps(row) + "\n")
            label = store.labels(key)[0]
            self.assertEqual((label["injected"], label["imitation_ok"], label["gripper_sent"]), (False, True, 1))

    def test_policy_archive_excludes_untracked_bytecode_but_detects_tracked_edits(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "repo"
            subprocess.run(["git", "init", "-q", source], check=True)
            module = source / "policy.py"
            module.write_text("value = 1\n")
            subprocess.run(["git", "-C", source, "add", "policy.py"], check=True)
            subprocess.run(["git", "-C", source, "-c", "user.name=Test", "-c", "user.email=test@localhost",
                            "commit", "-qm", "fixture"], check=True)
            (source / "__pycache__").mkdir()
            (source / "__pycache__/policy.pyc").write_bytes(b"untracked")
            check_tracked_files(source, "HEAD")
            exported = export_source(source, "HEAD", Path(temporary) / "exports")
            self.assertEqual({p.name for p in exported.iterdir()}, {"policy.py"})
            module.write_text("value = 2\n")
            with self.assertRaises(SystemExit):
                check_tracked_files(source, "HEAD")
