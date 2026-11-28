"""Docker-free regressions for selecting immutable local practice candidates."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(shutil.which("git") and shutil.which("bash"), "Git and Bash are required")
class DesktopCandidateTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.workspace = Path(self.temporary.name).resolve()
        self.team = self.workspace / "team"
        self.team.mkdir()
        (self.team / "tools").mkdir()
        shutil.copy2(ROOT / "tools/practice_desktop.sh", self.team / "tools/practice_desktop.sh")
        (self.team / "infra/practice").mkdir(parents=True)
        (self.team / "infra/practice/Dockerfile").write_text("FROM trusted-team-runner\n")
        (self.team / ".gitignore").write_text(".local/\n")
        (self.team / "manifest.json").write_text('{"entry_point":"team:Policy"}\n')
        (self.team / "team.py").write_text("revision = 'team'\n")
        self.git(self.team, "init", "-q")
        self.commit(self.team)
        pack = self.team / ".local/contestant-pack"
        pack.mkdir(parents=True)
        (pack / "PUBLISHED_FROM").write_text("a" * 40 + "\n")
        self.weights = self.workspace / "weights"
        self.weights.mkdir()
        self.source = self.workspace / "candidate with spaces"
        self.source.mkdir()
        self.git(self.source, "init", "-q")
        (self.source / "candidate").mkdir()
        (self.source / "candidate/manifest.json").write_text('{"entry_point":"candidate:Policy"}\n')
        (self.source / "candidate/candidate.py").write_text("revision = 'first'\n")
        (self.source / "private.txt").write_text("outside the policy subtree\n")
        (self.source / "Dockerfile").write_text("FROM unexpected-source-image\n")
        self.first = self.commit(self.source)
        (self.source / "candidate/candidate.py").write_text("revision = 'second'\n")
        self.second = self.commit(self.source)
        self.bin = self.workspace / "bin"
        self.bin.mkdir()
        self.docker_log = self.workspace / "docker.jsonl"
        fake_docker = self.bin / "docker"
        fake_docker.write_text(
            f"#!{sys.executable}\n"
            "import json, os, sys\n"
            "with open(os.environ['DESKTOP_TEST_DOCKER_LOG'], 'a') as stream:\n"
            "    stream.write(json.dumps(sys.argv[1:]) + '\\n')\n"
            "if sys.argv[1] == 'run':\n"
            "    print(json.dumps({'practice': 'stubbed'}))\n"
        )
        fake_docker.chmod(0o755)

    def git(self, repo, *arguments):
        result = subprocess.run(["git", "-C", str(repo), *arguments], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result.stdout.strip()

    def commit(self, repo):
        self.git(repo, "add", ".")
        self.git(repo, "-c", "user.name=Desktop Test", "-c", "user.email=test@example.invalid",
                 "commit", "-qm", "test fixture")
        return self.git(repo, "rev-parse", "HEAD")

    def launch(self, *arguments):
        environment = dict(os.environ)
        environment["PATH"] = str(self.bin) + os.pathsep + environment["PATH"]
        environment["DESKTOP_TEST_DOCKER_LOG"] = str(self.docker_log)
        return subprocess.run(
            ["bash", str(self.team / "tools/practice_desktop.sh"), str(self.weights), *arguments],
            cwd=self.team, env=environment, capture_output=True, text=True,
        )

    def bundle(self):
        directories = list((self.team / ".local/runs").glob("practice-*"))
        self.assertEqual(len(directories), 1)
        return directories[0]

    def assert_rejected_before_docker(self, *arguments):
        result = self.launch(*arguments)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertFalse(self.docker_log.exists(), result.stdout + result.stderr)

    def test_default_keeps_team_commit_and_forwards_official_options(self):
        result = self.launch("--engine", "http://127.0.0.1:18090", "--seeds", "0", "--max-steps", "16")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        bundle = self.bundle()
        self.assertEqual(self.git(bundle / "policy", "rev-parse", "HEAD"), self.git(self.team, "rev-parse", "HEAD"))
        self.assertEqual(json.loads((bundle / "report.json").read_text()), {"practice": "stubbed"})
        calls = [json.loads(line) for line in self.docker_log.read_text().splitlines()]
        self.assertEqual([call[0] for call in calls], ["build", "run"])
        self.assertIn(str(self.team / "infra/practice/Dockerfile"), calls[0])
        self.assertEqual(calls[1][-6:], ["--engine", "http://127.0.0.1:18090", "--seeds", "0", "--max-steps", "16"])

    def test_explicit_old_subtree_ignores_working_changes_and_preserves_provenance(self):
        (self.source / "candidate/candidate.py").write_text("uncommitted = True\n")
        result = self.launch("--policy-repo", str(self.source), "--policy-revision", self.first,
                             "--policy-subdir", "candidate", "--tasks", "bolt_to_tray")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        bundle = self.bundle()
        staged = bundle / "policy"
        self.assertEqual((staged / "candidate.py").read_text(), "revision = 'first'\n")
        self.assertTrue((staged / "manifest.json").is_file())
        self.assertFalse((staged / "candidate").exists())
        self.assertFalse((staged / "private.txt").exists())
        provenance = json.loads((bundle / "source.json").read_text())
        self.assertEqual(provenance["source_commit"], self.first)
        self.assertEqual(provenance["source_tree"], self.git(self.source, "rev-parse", self.first + "^{tree}"))
        selected_tree = self.git(self.source, "rev-parse", self.first + ":candidate")
        self.assertEqual(provenance["policy_tree"], selected_tree)
        self.assertEqual(provenance["policy_subdir"], "candidate")
        self.assertEqual(provenance["staged_commit"], self.git(staged, "rev-parse", "HEAD"))
        self.assertEqual(provenance["staged_tree"], selected_tree)
        calls = [json.loads(line) for line in self.docker_log.read_text().splitlines()]
        self.assertIn(str(self.team / "infra/practice/Dockerfile"), calls[0])
        self.assertNotIn(str(self.source / "Dockerfile"), calls[0])

    def test_dirty_default_checkout_requires_explicit_revision(self):
        (self.team / "team.py").write_text("uncommitted = True\n")
        self.assert_rejected_before_docker()

    def test_invalid_reference_is_rejected_before_docker(self):
        self.assert_rejected_before_docker("--policy-repo", str(self.source),
                                           "--policy-revision", "missing-candidate", "--policy-subdir", "candidate")

    def test_unsafe_or_non_directory_subtrees_are_rejected_before_docker(self):
        for subdir in ("../candidate", "/candidate", ".git", "candidate/../candidate", "private.txt", "absent"):
            with self.subTest(subdir=subdir):
                self.assert_rejected_before_docker("--policy-repo", str(self.source),
                                                   "--policy-revision", self.first, "--policy-subdir", subdir)

    def test_forwarded_options_cannot_replace_provenance_paths(self):
        for option in ("--repo", "--repo=/other", "--weights-dir", "--release", "--work-dir",
                       "--rep", "--weights-d", "--work-d"):
            with self.subTest(option=option):
                self.assert_rejected_before_docker(option, "/other")

    def test_selected_root_requires_its_own_manifest(self):
        self.assert_rejected_before_docker("--policy-repo", str(self.source), "--policy-revision", self.first)


if __name__ == "__main__":
    unittest.main()
