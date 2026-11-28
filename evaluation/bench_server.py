"""Serve the loopback benchmark console and launch pinned local practice jobs."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
TASKS = "bolt_to_tray,bolt_and_nut_to_fixture"
SUITES = [
    {"id": "smoke", "name": "Environment smoke", "description": "Two public cases capped at 16 steps.", "cases": 2},
    {"id": "public", "name": "Full public episodes", "description": "Seed zero on both public tasks, with full episodes.", "cases": 2},
    {"id": "quick", "name": "Quick comparison bank", "description": "Seeds zero through three on both public tasks.", "cases": 8},
    {"id": "pressure_screen", "name": "Pressure screen", "description": "Four difficult public diagnostic cases.", "cases": 4},
    {"id": "pressure", "name": "Pressure suite", "description": "64 reproducible public diagnostic cases.", "cases": 64},
]
GRASP_ONLY_COMMIT = "9e4192158ff564f372e09e57379057ffc400d86c"
CANDIDATES = [{"id": "hold", "name": "Hold plumbing check"}, {"id": "vision_ik", "name": "Original grasp-only prototype"}]
JOB_ID = re.compile(r"[a-f0-9]{32}\Z")
NATIVE_PAIRED = {"id": "paired", "name": "Frozen Run 88 comparison",
                 "description": "Both public tasks at seed 872410, with full episodes.", "cases": 2}


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def engine_url(value):
    parsed = urlparse(value)
    if (parsed.scheme != "http" or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}
            or parsed.username or parsed.password or parsed.path not in {"", "/"} or parsed.query or parsed.fragment):
        raise ValueError("The benchmark engine must be a loopback HTTP URL.")
    return value.rstrip("/")


def release_configuration(repository, revision, weights, subdir=".", weights_revision=None):
    repository = Path(repository).resolve()
    weights = Path(weights).resolve()
    if not weights.is_dir():
        raise ValueError("The candidate weights directory must exist.")
    commit = subprocess.check_output(["git", "-C", str(repository), "rev-parse", "--verify", "--end-of-options",
                                      f"{revision}^{{commit}}"], text=True).strip()
    if Path(subdir).is_absolute() or ".." in Path(subdir).parts or ".git" in Path(subdir).parts:
        raise ValueError("The candidate subdirectory must stay within its repository.")
    release = {"repository": str(repository), "revision": commit, "weights": str(weights), "subdir": subdir}
    if weights_revision:
        release["weights_revision"] = weights_revision
    return release


def launch_command(root, record, weights, output):
    if record["candidate"] not in {item["id"] for item in CANDIDATES} | {"release"}:
        raise ValueError("Unknown candidate.")
    suites = SUITES[:3] + [NATIVE_PAIRED] if record.get("native_pack") else SUITES
    if record["suite"] not in {item["id"] for item in suites}:
        raise ValueError("Unknown suite.")
    revision = record["source_commit"]
    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("A full pinned source commit is required.")
    engine = engine_url(record["engine"])
    release = record.get("release") if record["candidate"] == "release" else None
    if record["candidate"] == "release" and (not isinstance(release, dict) or release.get("revision") != revision):
        raise ValueError("The release candidate needs an operator-configured pinned checkout.")
    if record.get("native_pack"):
        subdir = (release or {}).get("subdir", ".")
        if record["candidate"] == "vision_ik":
            subdir = "evaluation/challengers/vision_ik"
        command = [
            sys.executable, "-m", "evaluation.native_practice", "--engine", engine,
            "--repo", (release or {}).get("repository", str(root)), "--revision", revision,
            "--subdir", subdir, "--pack", record["native_pack"], "--weights", str(weights),
            "--output", str(output / "native"), "--label", record["title"],
            "--seeds", {"quick": "0-3", "paired": "872410"}.get(record["suite"], "0"),
        ]
        if record["suite"] == "smoke":
            command += ["--max-steps", "16"]
        if release and release.get("weights_revision"):
            command += ["--weights-revision", release["weights_revision"]]
        return command
    if record["suite"] in {"pressure", "pressure_screen"}:
        command = [sys.executable, "-m", "evaluation.stress_suite", "run", "--engine", engine,
                   "--candidate", record["candidate"], "--revision", revision, "--weights", str(weights),
                   "--output", str(output / "stress")]
        if release:
            command += ["--policy-repo", release["repository"], "--policy-subdir", release["subdir"]]
        if record["suite"] == "pressure_screen":
            command += ["--screen"]
        return command
    command = [str(root / "tools/practice_desktop.sh"), str(weights), "--policy-revision", revision]
    if release:
        command += ["--policy-repo", release["repository"], "--policy-subdir", release["subdir"]]
    if record["candidate"] == "vision_ik":
        command += ["--policy-subdir", "evaluation/challengers/vision_ik"]
    command += ["--engine", engine, "--tasks", TASKS, "--seeds", "0-3" if record["suite"] == "quick" else "0"]
    if record["suite"] == "smoke":
        command += ["--max-steps", "16"]
    return command


class BenchStore:
    def __init__(self, root=ROOT, engine="http://127.0.0.1:18091", release=None, native_pack=None):
        self.root = Path(root).resolve()
        self.directory = self.root / ".local/bench"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.engine = engine_url(engine)
        self.release = release
        self.native_pack = str(native_pack.resolve()) if native_pack else None
        self.suites = SUITES[:3] + [NATIVE_PAIRED] if native_pack else SUITES
        self.candidates = CANDIDATES + ([{"id": "release", "name": f"Team release · {release['revision'][:8]}"}] if release else [])
        self.lock = threading.Lock()
        self.children = {}

    def job_path(self, identifier):
        if not JOB_ID.fullmatch(identifier):
            raise ValueError("Invalid run identifier.")
        return self.directory / identifier

    def view(self, record, directory):
        result = dict(record)
        report = read_json(directory / "report.json")
        if record.get("suite") in {"pressure", "pressure_screen"}:
            report = read_json(directory / "stress/summary.json") or report
        report = report if isinstance(report, dict) else None
        result["report"] = report
        total = next((suite["cases"] for suite in self.suites if suite["id"] == record.get("suite")), 0)
        result["progress"] = {"completed": len((report or {}).get("episodes", [])), "total": total}
        result["report_url"] = f"/api/runs/{record['id']}/report" if report else None
        try:
            with (directory / "practice.log").open("rb") as stream:
                stream.seek(max(0, (directory / "practice.log").stat().st_size - 16000))
                result["log_tail"] = stream.read().decode("utf-8", errors="replace")
        except OSError:
            result["log_tail"] = ""
        if not report and record.get("status") == "running":
            source = self.find_launcher_source(directory / "practice.log")
            if source:
                result["source"] = read_json(source / "source.json")
                completed = 0
                for journal in (source / "journals").glob("episode-*.jsonl"):
                    try:
                        with journal.open("rb") as stream:
                            stream.seek(max(0, journal.stat().st_size - 4096))
                            final = json.loads(stream.read().splitlines()[-1])
                        completed += final.get("type") == "episode_end"
                    except (OSError, ValueError, IndexError):
                        continue
                result["progress"]["completed"] = completed
        return result

    def records(self):
        records = []
        for path in sorted(self.directory.glob("*/run.json"), key=lambda item: item.stat().st_mtime, reverse=True):
            record = read_json(path)
            if not isinstance(record, dict) or not JOB_ID.fullmatch(str(record.get("id", ""))):
                continue
            if record.get("status") == "running":
                pid = record.get("worker_pid")
                process = self.children.get(record["id"])
                alive = process.poll() is None if process else self.pid_alive(pid)
                if not alive and time.time() - record.get("created_epoch", 0) > 10:
                    record.update(status="interrupted", finished_at=now(), error="The worker stopped before saving a final result. Logs are preserved.")
                    write_json(path, record)
            records.append(self.view(record, path.parent))
        return records

    @staticmethod
    def pid_alive(pid):
        if type(pid) is not int or pid <= 0:
            return False
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    def imported(self, job_directories=()):
        records = []
        paths = sorted((self.root / ".local/runs").glob("practice-*/report.json"), key=lambda item: item.stat().st_mtime, reverse=True)
        for path in paths[:50]:
            if str(path.parent) in job_directories:
                continue
            report = read_json(path)
            if not isinstance(report, dict) or not isinstance(report.get("episodes"), list):
                continue
            source = read_json(path.parent / "source.json") or {}
            label = source.get("policy_subdir", ".").split("/")[-1]
            policy_sha = (report.get("provenance") or {}).get("git_sha") or "unknown"
            episodes = report["episodes"]
            title = f"{label if label != '.' else 'Practice'} · {policy_sha[:8]} · {len(episodes)} cases"
            records.append({"id": "import-" + path.parent.name, "title": title, "status": "imported", "suite": "saved_public",
                            "candidate": "saved", "created_at": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
                            "source_commit": (report.get("provenance") or {}).get("git_sha"),
                            "source": source, "report": report,
                            "report_url": f"/api/runs/import-{path.parent.name}/report",
                            "progress": {"completed": len(report["episodes"]), "total": len(report["episodes"])}, "log_tail": ""})
        return records

    def state(self):
        from evaluation.practice_artifacts import runs as artifact_runs

        with self.lock:
            jobs = self.records()
            staged = {job.get("launcher_run_dir") for job in jobs}
            job_ids = {job["id"] for job in jobs}
            archived = [run for run in artifact_runs(self.root) if run["id"] not in job_ids]
            indexed = {run["report"]["label"] for run in archived if "label" in run["report"]}
            imported = [run for run in self.imported(staged) if run["report"].get("label") not in indexed]
            return {"suites": self.suites, "candidates": self.candidates, "runs": jobs + archived + imported,
                    "busy": any(job["status"] == "running" for job in jobs), "engine": self.engine,
                    "execution": "Mac native" if self.native_pack else "Local Docker"}

    def start(self, request):
        if (not isinstance(request, dict) or set(request) != {"suite", "candidate"}
                or request["suite"] not in [suite["id"] for suite in self.suites]
                or request["candidate"] not in [candidate["id"] for candidate in self.candidates]):
            raise ValueError("Choose an available suite and candidate.")
        with self.lock, (self.directory / ".start.lock").open("a") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX)
            if any(record["status"] == "running" for record in self.records()):
                raise RuntimeError("A local benchmark is already running.")
            revision = subprocess.check_output(["git", "-C", str(self.root), "rev-parse", "HEAD"], text=True).strip()
            launcher_revision = revision
            if request["candidate"] == "release":
                revision = self.release["revision"]
            elif request["candidate"] == "vision_ik":
                revision = GRASP_ONLY_COMMIT
            identifier = uuid.uuid4().hex
            directory = self.job_path(identifier)
            directory.mkdir()
            record = {"id": identifier, **request, "status": "running", "created_at": now(), "created_epoch": time.time(),
                      "source_commit": revision, "launcher_commit": launcher_revision,
                      "engine": self.engine, "worker_pid": None, "error": None}
            if request["candidate"] == "release":
                record["release"] = self.release
            if self.native_pack:
                record.update(native_pack=self.native_pack, title=next(
                    candidate["name"] for candidate in self.candidates if candidate["id"] == request["candidate"]))
            write_json(directory / "run.json", record)
            with (directory / "worker.log").open("ab") as log:
                try:
                    process = subprocess.Popen([sys.executable, "-m", "evaluation.bench_server", "--worker", identifier],
                                               cwd=self.root, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                               start_new_session=True)
                except OSError as exc:
                    record.update(status="failed", error=str(exc), finished_at=now())
                    write_json(directory / "run.json", record)
                    raise RuntimeError("The local worker could not start.") from exc
            self.children[identifier] = process
            return self.view(record, directory)

    def worker(self, identifier):
        directory = self.job_path(identifier)
        record = read_json(directory / "run.json")
        if not isinstance(record, dict) or record.get("id") != identifier or record.get("status") != "running":
            raise ValueError("The selected job is unavailable.")
        record["worker_pid"] = os.getpid()
        write_json(directory / "run.json", record)
        try:
            weights = directory / "weights"
            weights.mkdir()
            weights.chmod(0o755)
            if record["candidate"] == "hold":
                from scripts.make_smoke_weights import write_smoke_config
                write_smoke_config(weights)
            elif record["candidate"] == "vision_ik":
                (weights / "README.md").write_bytes((self.root / "evaluation/fixtures/vision_ik_snapshot/README.md").read_bytes())
                (weights / "README.md").chmod(0o444)
            elif record["candidate"] == "release":
                weights = Path(record["release"]["weights"])
            command = launch_command(self.root, record, weights, directory)
            record["command"] = command
            write_json(directory / "run.json", record)
            with (directory / "report.json").open("wb") as stdout, (directory / "practice.log").open("wb") as stderr:
                completed = subprocess.run(command, cwd=self.root, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr, check=False)
            if record["suite"] in {"pressure", "pressure_screen"}:
                report = read_json(directory / "stress/summary.json")
                if isinstance(report, dict):
                    write_json(directory / "report.json", report)
            report = read_json(directory / "report.json")
            if completed.returncode or not isinstance(report, dict) or not isinstance(report.get("episodes"), list):
                raise ValueError(f"Practice exited {completed.returncode}. Inspect the saved log for details.")
            if record.get("native_pack"):
                from evaluation.practice_artifacts import install
                from evaluation.native_practice import file_hash

                folder = directory / "native"
                install(identifier, record["title"], report, {"report_sha256": file_hash(folder / "report.json")},
                        folder / "journals", self.root)
                write_json(directory / "report.json", report)
            source = self.find_launcher_source(directory / "practice.log")
            if source:
                record["launcher_run_dir"] = str(source)
                record["source"] = read_json(source / "source.json")
            record.update(status="completed", exit_code=completed.returncode)
        except Exception as exc:
            record.update(status="failed", error=str(exc))
        record["finished_at"] = now()
        write_json(directory / "run.json", record)

    def find_launcher_source(self, log):
        try:
            with log.open(encoding="utf-8", errors="replace") as stream:
                text = stream.read(8192)
        except OSError:
            return None
        match = re.search(r"^Practice output: (.+)$", text, re.MULTILINE)
        if match:
            path = Path(match.group(1)).resolve()
            if path.is_relative_to(self.root / ".local/runs"):
                return path
        return None


class BenchHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, store, **kwargs):
        self.store = store
        super().__init__(*args, directory=str(store.root / "evaluation/bench_site"), **kwargs)

    def trusted_request(self, require_origin=False):
        port = self.server.server_address[1]
        allowed = {f"127.0.0.1:{port}", f"localhost:{port}"}
        host = self.headers.get("Host", "").lower()
        origin = self.headers.get("Origin")
        return host in allowed and (origin == f"http://{host}" if require_origin or origin else True)

    def json_response(self, status, body):
        raw = json.dumps(body, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if not self.trusted_request():
            self.json_response(403, {"error": "Use this console from its loopback origin."})
        elif self.path == "/api/planners/washer-review.rrd":
            recording = self.store.root / ".local/planner-reviews/neon-paired-placement.rrd"
            if not recording.is_file():
                self.json_response(404, {"error": "The paired Rerun recording has not been generated here."})
                return
            with recording.open("rb") as stream:
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Disposition", 'attachment; filename="neon-paired-placement.rrd"')
                self.send_header("Content-Length", str(os.fstat(stream.fileno()).st_size))
                self.end_headers()
                shutil.copyfileobj(stream, self.wfile)
        elif self.path == "/api/planners/available":
            self.json_response(200, {"available": True, "washer_review":
                                     (self.store.root / ".local/planner-reviews/neon-paired-placement.rrd").is_file()})
        elif self.path == "/api/state":
            self.json_response(200, self.store.state())
        elif self.path.startswith("/api/replay/"):
            self.serve_replay()
        elif self.path.startswith("/api/runs/") and self.path.endswith("/report"):
            identifier = self.path[len("/api/runs/"):-len("/report")]
            run = next((run for run in self.store.state()["runs"] if run["id"] == identifier), None)
            if run and run.get("report"):
                self.json_response(200, run["report"])
            else:
                self.json_response(404, {"error": "Report unavailable."})
        else:
            super().do_GET()

    def serve_replay(self):
        from evaluation.practice_artifacts import STORE, artifact

        match = re.fullmatch(r"/api/replay/([a-z0-9-]+)/(episode-[1-9][0-9]*)(?:/((?:goal|[0-9]+)-(?:wrist|left|right))\.jpg)?",
                             urlparse(self.path).path)
        if match:
            identifier, episode, image = match.groups()
            manifest = artifact(self.store.root, identifier)
            replay = (manifest or {}).get("replays", {}).get(episode)
            if replay and not image:
                self.json_response(200, {**replay, "title": manifest["title"],
                                         "protocol": manifest["report"].get("protocol", {})})
                return
            if replay:
                folder = (self.store.root / STORE / identifier).resolve()
                path = (folder / episode / f"{image}.jpg").resolve()
                if path.is_relative_to(folder) and path.is_file():
                    with path.open("rb") as camera:
                        self.send_response(200)
                        self.send_header("Content-Type", "image/jpeg")
                        self.send_header("Content-Length", str(os.fstat(camera.fileno()).st_size))
                        self.send_header("Cache-Control", "private, max-age=3600")
                        self.end_headers()
                        shutil.copyfileobj(camera, self.wfile)
                    return
        self.json_response(404, {"error": "This episode or camera was not captured."})

    def do_POST(self):
        if not self.trusted_request(require_origin=True):
            self.json_response(403, {"error": "Run requests require this console's loopback origin."})
            return
        if self.path == "/api/planners/trial":
            self.run_planner_trial()
            return
        if self.path == "/api/planners/score":
            self.score_planners()
            return
        if self.path != "/api/runs":
            self.json_response(404, {"error": "Unknown endpoint."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 1024 or self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                raise ValueError("Send a JSON suite and candidate, within 1024 bytes.")
            request = json.loads(self.rfile.read(length).decode("utf-8"), object_pairs_hook=unique_fields)
            run = self.store.start(request)
        except (ValueError, UnicodeDecodeError) as exc:
            self.json_response(400, {"error": str(exc)})
        except RuntimeError as exc:
            self.json_response(409, {"error": str(exc)})
        except (OSError, subprocess.CalledProcessError) as exc:
            self.json_response(503, {"error": f"The local environment could not start the run: {exc}"})
        else:
            self.json_response(202, {"run": run})

    def run_planner_trial(self):
        from evaluation.planner_bench import loads
        from evaluation.planner_trial import run_trial

        try:
            length = int(self.headers.get("Content-Length", "0"))
            if self.headers.get_content_type() != "application/json" or not 0 < length <= 1024:
                raise ValueError("Choose a planner, a public task and a seed.")
            result = run_trial(self.store.root, loads(self.rfile.read(length).decode("utf-8")))
        except ValueError as exc:
            self.json_response(400, {"error": str(exc)})
        except BlockingIOError as exc:
            self.json_response(409, {"error": str(exc)})
        except (RuntimeError, OSError) as exc:
            self.json_response(503, {"error": str(exc)})
        else:
            self.json_response(200, result)

    def score_planners(self):
        from evaluation import planner_bench

        try:
            length = int(self.headers.get("Content-Length", "0"))
            if self.headers.get_content_type() != "application/json" or not 0 < length <= 1024 * 1024:
                raise ValueError("Send up to 1 MiB of JSON response files.")
            files = planner_bench.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(files, list) or not 1 <= len(files) <= 12 or not all(isinstance(f, str) for f in files):
                raise ValueError("Choose between one and twelve model response files.")
            result = planner_bench.compare([planner_bench.loads(f) for f in files])
        except (ValueError, RecursionError) as exc:
            self.json_response(400, {"error": str(exc)})
        else:
            self.json_response(200, result)


def unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON fields are unsupported.")
        result[key] = value
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--engine", default=os.environ.get("RC_BENCH_ENGINE", "http://127.0.0.1:18091"))
    parser.add_argument("--candidate-repo", type=Path, help="Local Git checkout for the optional release candidate")
    parser.add_argument("--candidate-revision", help="Git revision pinned when the console starts")
    parser.add_argument("--candidate-weights", type=Path, help="Complete local weights directory for the release")
    parser.add_argument("--candidate-weights-revision", help="Model revision recorded in native reports")
    parser.add_argument("--candidate-subdir", default=".", help="Policy root within the release checkout")
    parser.add_argument("--native-pack", type=Path, help="Imported pack for Mac native public practice instead of Docker")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    release = None
    if any((args.candidate_repo, args.candidate_revision, args.candidate_weights, args.candidate_weights_revision)):
        if not all((args.candidate_repo, args.candidate_revision, args.candidate_weights)):
            parser.error("Supply --candidate-repo, --candidate-revision and --candidate-weights together.")
        release = release_configuration(args.candidate_repo, args.candidate_revision, args.candidate_weights,
                                        args.candidate_subdir, args.candidate_weights_revision)
    if args.native_pack and not (args.native_pack / "PUBLISHED_FROM").is_file():
        parser.error("Supply the root of an imported participant pack.")
    store = BenchStore(engine=args.engine, release=release, native_pack=args.native_pack)
    if args.worker:
        store.worker(args.worker)
        return
    server = ThreadingHTTPServer(("127.0.0.1", args.port), partial(BenchHandler, store=store))
    print(f"Local benchmark console http://127.0.0.1:{server.server_address[1]}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
