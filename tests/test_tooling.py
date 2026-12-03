"""Regression checks for imports and the explicit ALL PASS gate."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from tools.import_participant_pack import import_pack
from tools.preflight import inspect, source_files
from tools.run_checks import check_default_fixture_entry, is_full_pass, smoke, stage_sources

ROOT = Path(__file__).resolve().parents[1]


class CheckGateTests(unittest.TestCase):
    def test_contract_only_exit_zero_is_not_success(self):
        self.assertFalse(is_full_pass(0, "15 passed\nCONTRACT ONLY: missing model\n"))
        self.assertFalse(is_full_pass(1, "ALL PASS\n"))
        self.assertTrue(is_full_pass(0, "load and act ran\nALL PASS\n"))

    def test_changed_entry_needs_actual_snapshot(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "manifest.json").write_text(json.dumps({"entry_point": "policy.other:OtherPolicy"}))
            with self.assertRaisesRegex(ValueError, "pass --weights"):
                check_default_fixture_entry(root)

    def test_late_sdk_header_preserves_only_the_successful_probe_verdict(self):
        probe = "PASS a failed load() stays not-ready and exposes only a bounded error\n"
        trailer = "[rc_sdk] load() FAILED; full diagnostic follows:\n"
        self.assertTrue(is_full_pass(0, probe + "ALL PASS\n" + trailer))
        self.assertFalse(is_full_pass(2, probe + "ALL PASS\n" + trailer))
        self.assertFalse(is_full_pass(0, probe + "CONTRACT ONLY: load skipped\n" + trailer))
        self.assertFalse(is_full_pass(0, probe + "ALL PASS\nFAILED: other error\n" + trailer))
        self.assertFalse(is_full_pass(0, "ALL PASS\n" + trailer))

    def test_smoke_uses_only_stdout_and_preserves_selftest_exit(self):
        for returncode, stdout, stderr, expected in (
            (0, "ALL PASS\n", "diagnostic\n", 0),
            (0, "CONTRACT ONLY: load skipped\n", "ALL PASS\n", 1),
            (2, "ALL PASS\n", "", 2),
        ):
            result = subprocess.CompletedProcess([], returncode, stdout, stderr)
            with self.subTest(result=result), patch("tools.run_checks.stage_sources"), \
                    patch("tools.run_checks.subprocess.run", return_value=result), \
                    redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(smoke(Path("/unused")), expected)

    def test_practice_rejects_invalid_budget_even_for_dry_run(self):
        for option in (["--act-budget", "nan"], ["--act-budget", "-1"], ["--max-steps", "0"]):
            with self.subTest(option=option):
                result = subprocess.run([sys.executable, "tools/practice.py", "--weights", "/unused",
                                         "--dry-run", *option], cwd=ROOT, text=True, capture_output=True)
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)


@unittest.skipUnless(shutil.which("git"), "Git is needed to test Git-aware source selection")
class SourceSnapshotTests(unittest.TestCase):
    def test_untracked_code_is_checked_and_ignored_secrets_are_not_copied(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "repo"
            root.mkdir()
            subprocess.run(["git", "init", "-q", str(root)], check=True, capture_output=True)
            (root / ".gitignore").write_text(".env\n*.key\n.local/\n")
            (root / "tracked.py").write_text("original = True\n")
            subprocess.run(["git", "-C", str(root), "add", ".gitignore", "tracked.py"], check=True)
            (root / "tracked.py").write_text("current = True\n")
            (root / "new_backend.py").write_text("new = True\n")
            (root / "unexpected.so").write_bytes(b"not deployable")
            (root / ".env").write_text("LOCAL_SECRET=example\n")
            (root / "local.key").write_text("local only\n")
            files, _ = source_files(root)
            names = {p.name for p in files}
            self.assertIn("new_backend.py", names)
            self.assertNotIn(".env", names)
            self.assertNotIn("local.key", names)
            errors, *_ = inspect(root)
            self.assertTrue(any("unexpected.so" in error for error in errors))
            snapshot = Path(temporary) / "snapshot"
            stage_sources(root, snapshot)
            self.assertEqual((snapshot / "tracked.py").read_text(), "current = True\n")
            self.assertTrue((snapshot / "new_backend.py").is_file())
            self.assertFalse((snapshot / ".env").exists())
            self.assertFalse((snapshot / "local.key").exists())


class PackImportTests(unittest.TestCase):
    def fixture(self, root: Path, extra: str | None = None) -> Path:
        archive = root / "input.zip"
        with zipfile.ZipFile(archive, "w") as target:
            target.writestr("reality-check-practice/PUBLISHED_FROM", "test-source\n")
            target.writestr("reality-check-practice/README.md", "reference\n")
            target.writestr("reality-check-practice/engine/model.xml", "<arm/>\n")
            if extra:
                target.writestr(extra, "bad")
        (root / "configs").mkdir()
        (root / "configs/participant_pack.json").write_text(json.dumps({
            "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
            "archive_root": "reality-check-practice",
            "published_from": "test-source",
            "import_destination": ".local/contestant-pack",
            "reference_files": {"README.md": hashlib.sha256(b"reference\n").hexdigest()},
        }))
        return archive

    def test_import_is_verified_and_idempotent(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = self.fixture(root)
            first = import_pack(archive, root)
            self.assertEqual((first / "README.md").read_text(), "reference\n")
            (first / ".venv").mkdir()
            (first / ".venv/local-cache").write_text("generated locally")
            self.assertEqual(import_pack(archive, root), first)

    def test_modified_simulator_asset_is_detected_and_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = self.fixture(root)
            imported = import_pack(archive, root)
            asset = imported / "engine/model.xml"
            asset.write_text("<changed/>\n")
            with self.assertRaisesRegex(ValueError, "engine/model.xml"):
                import_pack(archive, root)
            self.assertEqual(asset.read_text(), "<changed/>\n")

    def test_wrong_archive_is_rejected_before_extraction(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = self.fixture(root)
            with archive.open("ab") as file:
                file.write(b"changed")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                import_pack(archive, root)
            self.assertFalse((root / ".local/contestant-pack").exists())

    def test_traversal_is_rejected_without_partial_import(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = self.fixture(root, "reality-check-practice/../../outside")
            with self.assertRaisesRegex(ValueError, "Unsafe"):
                import_pack(archive, root)
            self.assertFalse((root / ".local/contestant-pack").exists())
            self.assertFalse((root / "outside").exists())

    def test_existing_unmanaged_directory_is_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = self.fixture(root)
            destination = root / ".local/contestant-pack"
            destination.mkdir(parents=True)
            (destination / "work.txt").write_text("keep")
            with self.assertRaisesRegex(ValueError, "already exists"):
                import_pack(archive, root)
            self.assertEqual((destination / "work.txt").read_text(), "keep")


if __name__ == "__main__":
    unittest.main()
