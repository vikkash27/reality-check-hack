import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest


CLI = Path(__file__).resolve().parents[1] / "tools/projectsim_assets.py"
TOKEN = "kps_fixture"
STAMP = "2026-11-28T00:00:00Z"
USD = b'#usda 1.0\ndef Xform "block" {}\n'


class ProjectSimAssetsTests(unittest.TestCase):
    def setUp(self):
        self.hits = []
        self.failure = None
        test = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reply(self, body, status=200, length=None):
                if isinstance(body, dict):
                    body = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(body) if length is None else length))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                test.hits.append((self.path, self.headers.get("Authorization")))
                if self.path == "/v1/jobs/job_1":
                    self.reply({"id": "job_1", "status": "complete", "created_at": STAMP,
                                "resource": {"type": "asset", "id": "asset_1"}})
                elif self.path == "/v1/jobs/job_failed":
                    self.reply({"detail": "Generation failed " + "a" * 260
                                + " https://storage.example/file?sig=secret"}, 403)
                elif self.path == "/v1/assets/asset_1":
                    paths = ["block.usd", "Textures/albedo.png"]
                    if test.failure == "traversal":
                        paths[1] = "../escape"
                    if test.failure == "pending":
                        paths = []
                    self.reply({
                        "id": "asset_1", "kind": "procedural_generation", "created_at": STAMP,
                        "effective_params": {}, "job": {
                            "job_id": "job_1",
                            "status": "running" if test.failure == "pending" else "complete",
                        },
                        "files": [
                            {"kind": kind, "path": path, "expires_at": STAMP,
                             "url": f"{test.base}/storage/{index}?sig=secret"}
                            for index, (kind, path) in enumerate(zip(("usd", "texture"), paths))
                        ],
                    })
                elif self.path == "/storage/0?sig=secret":
                    self.reply(USD)
                elif self.path == "/storage/1?sig=secret":
                    if test.failure == "truncated":
                        self.reply(b"png", length=100)
                    elif test.failure == "expired":
                        self.reply(b"<Signature>secret</Signature>", 403)
                    else:
                        self.reply(b"png")
                else:
                    self.reply(b"", 404)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{server.server_port}"
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.destination = Path(directory.name) / "asset"

    def command(self, *args, token=TOKEN):
        env = dict(os.environ)
        env.pop("PROJECTSIM_TOKEN", None)
        if token:
            env["PROJECTSIM_TOKEN"] = token
        return subprocess.run(
            [sys.executable, str(CLI), "--api-base", self.base, *map(str, args)],
            capture_output=True, text=True, env=env, timeout=10,
        )

    def test_preview_job_and_complete_package(self):
        preview = self.command("preview", token=None)
        self.assertEqual(preview.returncode, 0, preview.stderr)
        self.assertEqual(preview.stdout, self.command("preview").stdout)
        sample = json.loads(preview.stdout)
        self.assertEqual(sample["method"], "POST")
        self.assertEqual(sample["url"], "https://api.projectsim.ai/v1/variation-sets/procedural")
        self.assertEqual(sample["body"]["count"], 10)
        self.assertIn("Idempotency-Key", sample["headers"])
        self.assertIn("exceeds pilot cap", sample["credit_note"])
        measured = self.command("preview-measured", "--photo-upload-id", "upl_photo",
                                "--capture-upload-id", "upl_capture", token=None)
        self.assertEqual(measured.returncode, 0, measured.stderr)
        request = json.loads(measured.stdout)
        self.assertEqual(request["url"], "https://api.projectsim.ai/v1/assets/measured")
        self.assertEqual(request["body"], {"inputs": {
            "images": [{"upload_id": "upl_photo"}],
            "capture": [{"upload_id": "upl_capture"}],
        }})
        self.assertIn("6 credits reserved", request["credit_note"])
        self.assertEqual(self.hits, [])
        job = self.command("job", "job_1")
        self.assertEqual(job.returncode, 0, job.stderr)
        self.assertEqual(json.loads(job.stdout)["resource"]["id"], "asset_1")
        result = self.command("download", "asset_1", self.destination)
        self.assertEqual(result.returncode, 0, result.stderr)
        provenance = (self.destination / "projectsim-provenance.json").read_text()
        self.assertEqual(json.loads(provenance), json.loads(result.stdout))
        self.assertEqual(json.loads(provenance)["files"][0]["sha256"], hashlib.sha256(USD).hexdigest())
        self.assertEqual((self.destination / "block.usd").read_bytes(), USD)
        self.assertEqual((self.destination / "Textures/albedo.png").read_bytes(), b"png")
        self.assertNotIn("secret", provenance)
        self.assertEqual(self.hits, [
            ("/v1/jobs/job_1", f"Bearer {TOKEN}"),
            ("/v1/assets/asset_1", f"Bearer {TOKEN}"),
            ("/storage/0?sig=secret", None), ("/storage/1?sig=secret", None),
        ])
        self.assertEqual(self.command("download", "asset_1", self.destination).returncode, 1)
        self.assertEqual((self.destination / "block.usd").read_bytes(), USD)

    def test_incomplete_packages_leave_no_files(self):
        for failure in ("pending", "traversal", "truncated", "expired"):
            with self.subTest(failure=failure):
                self.failure = failure
                result = self.command("download", "asset_1", self.destination)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertNotIn("secret", result.stderr)
                self.assertEqual(list(self.destination.parent.iterdir()), [])

    def test_api_failure_is_clipped_and_missing_token_makes_no_request(self):
        missing = self.command("job", "job_1", token=None)
        self.assertEqual(missing.returncode, 1)
        self.assertEqual(self.hits, [])
        error = self.command("job", "job_failed")
        self.assertEqual(error.returncode, 1)
        self.assertIn("HTTP 403: Generation failed", error.stderr)
        self.assertTrue(error.stderr.endswith("…\n"))
        self.assertNotIn("secret", error.stderr)
        self.assertLess(len(error.stderr), 270)
