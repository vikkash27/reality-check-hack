"""Contract and process-boundary regressions for the local benchmark console."""
import http.client
import json
import subprocess
import tempfile
import threading
import time
import unittest
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import Mock, patch

from evaluation.bench_server import BenchHandler, BenchStore, launch_command, release_configuration, write_json


class BenchStoreTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name).resolve()
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        subprocess.run(["git", "-C", str(self.root), "-c", "user.name=Test", "-c", "user.email=test@localhost",
                        "commit", "--allow-empty", "-qm", "baseline"], check=True)
        self.store = BenchStore(self.root)

    def tearDown(self):
        self.temporary.cleanup()

    def test_pin_commit_persist_worker_and_reject_parallel_job(self):
        process = Mock(pid=42)
        process.poll.return_value = None
        with patch("evaluation.bench_server.subprocess.check_output", return_value="a" * 40), \
                patch("evaluation.bench_server.subprocess.Popen", return_value=process) as launch:
            run = self.store.start({"suite": "smoke", "candidate": "vision_ik"})
            with self.assertRaisesRegex(RuntimeError, "already running"):
                self.store.start({"suite": "quick", "candidate": "hold"})
        self.assertEqual(run["status"], "running")
        self.assertEqual(len(run["source_commit"]), 40)
        self.assertTrue(launch.call_args.kwargs["start_new_session"])
        self.assertEqual(self.store.state()["busy"], True)
        self.assertEqual(launch.call_args.args[0][-2:], ["--worker", run["id"]])

    def test_commands_select_exact_candidate_and_expected_scenario_limits(self):
        record = {"candidate": "vision_ik", "suite": "smoke", "source_commit": "a" * 40,
                  "engine": "http://127.0.0.1:18091"}
        command = launch_command(self.root, record, self.root / "weights", self.root / "run")
        self.assertIn("evaluation/challengers/vision_ik", command)
        self.assertEqual(command[command.index("--policy-revision") + 1], "a" * 40)
        self.assertEqual(command[-2:], ["--max-steps", "16"])
        record.update(candidate="hold", suite="public")
        command = launch_command(self.root, record, self.root / "weights", self.root / "run")
        self.assertNotIn("--policy-subdir", command)
        self.assertNotIn("--max-steps", command)
        record["candidate"] = "; touch /tmp/arbitrary"
        with self.assertRaises(ValueError):
            launch_command(self.root, record, self.root / "weights", self.root / "run")

    def test_restart_recovers_dead_worker_and_imports_official_report(self):
        identifier = "b" * 32
        directory = self.store.job_path(identifier)
        directory.mkdir()
        write_json(directory / "run.json", {"id": identifier, "status": "running", "created_epoch": time.time() - 30,
                                             "suite": "smoke", "worker_pid": None})
        old = self.root / ".local/runs/practice-existing"
        old.mkdir(parents=True)
        report = {"total": 3, "episodes": [{"task": "bolt_to_tray", "seed": 0}],
                  "provenance": {"git_sha": "c" * 40}}
        write_json(old / "report.json", report)
        state = BenchStore(self.root).state()
        self.assertFalse(state["busy"])
        self.assertEqual(state["runs"][0]["status"], "interrupted")
        self.assertEqual(state["runs"][1]["report"], report)
        self.assertEqual(state["runs"][1]["source_commit"], "c" * 40)

    def test_operator_configured_release_paths_stay_outside_browser_input(self):
        weights = self.root / "complete snapshot"
        weights.mkdir()
        release = release_configuration(self.root, "HEAD", weights, ".")
        configured = BenchStore(self.root, release=release)
        self.assertIn("release", [candidate["id"] for candidate in configured.state()["candidates"]])
        record = {"candidate": "release", "suite": "public", "source_commit": release["revision"],
                  "engine": configured.engine, "release": release}
        command = launch_command(self.root, record, weights, self.root / "run")
        self.assertEqual(command[command.index("--policy-repo") + 1], str(self.root))
        self.assertEqual(command[1], str(weights))
        with self.assertRaises(ValueError):
            configured.start({"suite": "public", "candidate": "release", "repository": "/tmp/injected"})
        with self.assertRaises(ValueError):
            self.store.start({"suite": "public", "candidate": "release"})

    def test_pressure_screen_invokes_bounded_suite_and_displays_partial_progress(self):
        record = {"candidate": "hold", "suite": "pressure_screen", "source_commit": "a" * 40,
                  "engine": self.store.engine, "id": "a" * 32, "status": "running"}
        directory = self.store.job_path(record["id"])
        (directory / "stress").mkdir(parents=True)
        command = launch_command(self.root, record, self.root / "weights", directory)
        self.assertIn("evaluation.stress_suite", command)
        self.assertIn("--screen", command)
        write_json(directory / "stress/summary.json", {"episodes": [{"seed": 1}], "completed_cases": 1})
        result = self.store.view(record, directory)
        self.assertEqual(result["progress"], {"completed": 1, "total": 4})

    def test_restart_keeps_live_detached_worker_busy(self):
        directory = self.store.job_path("c" * 32)
        directory.mkdir()
        write_json(directory / "run.json", {"id": "c" * 32, "status": "running", "created_epoch": time.time() - 30,
                                             "suite": "smoke", "worker_pid": 12345})
        with patch.object(BenchStore, "pid_alive", return_value=True):
            self.assertTrue(BenchStore(self.root).state()["busy"])

    def test_worker_executes_real_launcher_contract_and_saves_outcome(self):
        identifier = "d" * 32
        directory = self.store.job_path(identifier)
        directory.mkdir()
        record = {"id": identifier, "status": "running", "candidate": "hold", "suite": "smoke",
                  "source_commit": "e" * 40, "engine": self.store.engine}
        write_json(directory / "run.json", record)

        def simulate(command, **kwargs):
            self.assertEqual(command[0], str(self.root / "tools/practice_desktop.sh"))
            kwargs["stdout"].write(b'{"total":0,"episodes":[{"task":"bolt_to_tray"}]}')
            return subprocess.CompletedProcess(command, 0)

        with patch("evaluation.bench_server.subprocess.run", side_effect=simulate):
            self.store.worker(identifier)
        saved = json.loads((directory / "run.json").read_text())
        self.assertEqual(saved["status"], "completed")
        self.assertEqual(saved["exit_code"], 0)
        self.assertEqual(json.loads((directory / "weights/policy_config.json").read_text())["backend"], "hold")

    def test_worker_keeps_failure_evidence(self):
        identifier = "f" * 32
        directory = self.store.job_path(identifier)
        directory.mkdir()
        fixture = self.root / "evaluation/fixtures/vision_ik_snapshot/README.md"
        fixture.parent.mkdir(parents=True)
        fixture.write_text("Weight-free camera controller fixture.\n")
        write_json(directory / "run.json", {"id": identifier, "status": "running", "candidate": "vision_ik",
                                             "suite": "smoke", "source_commit": "e" * 40, "engine": self.store.engine})
        with patch("evaluation.bench_server.subprocess.run", return_value=subprocess.CompletedProcess([], 12)):
            self.store.worker(identifier)
        record = json.loads((directory / "run.json").read_text())
        self.assertEqual(record["status"], "failed")
        self.assertIn("12", record["error"])
        self.assertTrue((directory / "practice.log").exists())

    def test_vision_fixture_is_nonempty_and_readable_by_image_user(self):
        identifier = "1" * 32
        directory = self.store.job_path(identifier)
        directory.mkdir()
        fixture = self.root / "evaluation/fixtures/vision_ik_snapshot/README.md"
        fixture.parent.mkdir(parents=True)
        fixture.write_text("Model-free controller metadata.\n")
        write_json(directory / "run.json", {"id": identifier, "status": "running", "candidate": "vision_ik",
                                             "suite": "smoke", "source_commit": "a" * 40, "engine": self.store.engine})
        with patch("evaluation.bench_server.subprocess.run", return_value=subprocess.CompletedProcess([], 1)):
            self.store.worker(identifier)
        self.assertEqual((directory / "weights/README.md").read_bytes(), fixture.read_bytes())
        self.assertEqual((directory / "weights/README.md").stat().st_mode & 0o777, 0o444)

    def test_running_job_progress_reads_completed_official_journals(self):
        identifier = "2" * 32
        directory = self.store.job_path(identifier)
        directory.mkdir()
        source = self.root / ".local/runs/practice-progress"
        (source / "journals").mkdir(parents=True)
        (source / "journals/episode-1.jsonl").write_text('{"type":"episode_end"}\n')
        (source / "journals/episode-2.jsonl").write_text('{"type":"step"}\n')
        (directory / "practice.log").write_text(f"Practice output: {source}\n")
        view = self.store.view({"id": identifier, "suite": "public", "status": "running"}, directory)
        self.assertEqual(view["progress"], {"completed": 1, "total": 2})


class BenchHTTPTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.store = BenchStore(self.temporary.name)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), partial(BenchHandler, store=self.store))
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.host = f"127.0.0.1:{self.server.server_address[1]}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.temporary.cleanup()

    def request(self, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_address[1])
        request_headers = {"Host": self.host, "Origin": f"http://{self.host}", "Content-Type": "application/json"}
        request_headers.update(headers or {})
        connection.request(method, path, body=body, headers=request_headers)
        response = connection.getresponse()
        value = json.loads(response.read())
        status = response.status
        connection.close()
        return status, value

    def test_state_available_and_cross_origin_requests_cannot_launch(self):
        self.assertEqual(self.request("GET", "/api/state")[0], 200)
        with patch.object(self.store, "start") as start:
            for headers in ({"Host": "attacker.example"}, {"Origin": "https://attacker.example"}, {"Origin": ""}):
                status, _ = self.request("POST", "/api/runs", '{"suite":"smoke","candidate":"hold"}', headers)
                self.assertEqual(status, 403)
            start.assert_not_called()

    def test_strict_request_contract_and_successful_start(self):
        for body in ('{"suite":"smoke","candidate":"hold","command":"oops"}',
                     '{"suite":"smoke","candidate":"hold","suite":"public"}',
                     '{"suite":"oops","candidate":"hold"}', '[]', "{" ):
            self.assertEqual(self.request("POST", "/api/runs", body)[0], 400)
        with patch.object(self.store, "start", return_value={"id": "test", "status": "running"}):
            status, value = self.request("POST", "/api/runs", '{"suite":"smoke","candidate":"hold"}')
        self.assertEqual(status, 202)
        self.assertEqual(value["run"]["id"], "test")


if __name__ == "__main__":
    unittest.main()
