"""Loopback-only catalog of stored frozen episodes. No simulator or remote jobs."""

import argparse
import json
import os
import re
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from urllib.parse import quote, urlsplit

from .record import catalog

HERE = Path(__file__).resolve().parent


def serve(root, port, viewer_port):
    indexed = catalog(root)
    viewer = f"http://127.0.0.1:{viewer_port}"
    folder = root / "viewer"
    cache = folder / "cache"
    cache.mkdir(exist_ok=True, parents=True)
    lock = Lock()
    rows = []
    for seed, (ep, _) in indexed.items():
        meta = json.loads((root / "ledger" / f"{seed}.json").read_text())
        rows.append(
            {
                **{k: ep[k] for k in ("seed", "family", "room", "split", "steps")},
                "instruction": meta["instruction"],
                "score": round(meta["score"], 2),
            }
        )
    payload = json.dumps(rows).encode()

    def ensure(seed, thumbnail=None):
        dest = cache / f"{seed}.rrd"
        with lock:
            if not dest.exists() or (thumbnail is not None and not thumbnail.exists()):
                with TemporaryDirectory(dir=cache) as tmp:
                    out = Path(tmp) / f"{seed}.rrd"
                    subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "data_pipeline.scale_public.viewer.record",
                            str(root),
                            str(seed),
                            str(out),
                            *(["--thumbnail", str(thumbnail)] if thumbnail else []),
                        ],
                        check=True,
                        timeout=150,
                    )
                    os.replace(out, dest)
            os.utime(dest)
            files = sorted(cache.glob("*.rrd"), key=lambda p: p.stat().st_mtime_ns)
            used = sum(p.stat().st_size for p in files)
            for file in files:
                if used <= 500 * 1024**2:
                    break
                if file != dest:
                    used -= file.stat().st_size
                    file.unlink()
            return dest

    class Handler(BaseHTTPRequestHandler):
        def do_HEAD(self):
            self.respond(False)

        def do_GET(self):
            self.respond(True)

        def end_headers(self):
            self.send_header("Access-Control-Allow-Origin", viewer)
            self.send_header(
                "Access-Control-Expose-Headers",
                "Content-Length, Content-Range, Accept-Ranges",
            )
            super().end_headers()

        def respond(self, body):
            route = urlsplit(self.path).path
            try:
                if route == "/":
                    return self.buffer(
                        (HERE / "catalog.html").read_bytes(),
                        "text/html; charset=utf-8",
                        body,
                    )
                if route == "/api/episodes":
                    return self.buffer(payload, "application/json", body)
                if m := re.fullmatch(r"/photo/(bolt|washer|fixture)\.jpg", route):
                    thumb = folder / "thumbnails" / (m[1] + ".jpg")
                    if not thumb.is_file():
                        thumb.parent.mkdir(exist_ok=True)
                        sample = next(
                            r["seed"]
                            for r in rows
                            if r["family"] == m[1] and r["split"] == "train"
                        )
                        ensure(sample, thumb)
                    return self.buffer(
                        thumb.read_bytes(),
                        "image/jpeg",
                        body,
                    )
                match = re.fullmatch(r"/(open|recordings)/(\d{1,10})(\.rrd)?", route)
                if not match or int(match[2]) not in indexed:
                    return self.send_error(404)
                seed = int(match[2])
                if match[1] == "open" and not match[3]:
                    location = f"{viewer}/?url=" + quote(
                        f"http://127.0.0.1:{port}/recordings/{seed}.rrd", safe=""
                    )
                    self.send_response(302)
                    self.send_header("Location", location)
                    self.end_headers()
                    return
                if match[1] != "recordings" or not match[3]:
                    return self.send_error(404)
                target = ensure(seed)
                with target.open("rb") as f:
                    size = os.fstat(f.fileno()).st_size
                    start, end = 0, size - 1
                    byte_range = self.headers.get("Range")
                    if byte_range:
                        r = re.fullmatch(r"bytes=(\d*)-(\d*)", byte_range)
                        if not r or not any(r.groups()):
                            return self.send_error(416)
                        if r[1]:
                            start = int(r[1])
                            end = min(size - 1, int(r[2])) if r[2] else size - 1
                        else:
                            start = max(0, size - int(r[2]))
                        if start > end:
                            return self.send_error(416)
                    self.send_response(206 if byte_range else 200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Length", str(end - start + 1))
                    if byte_range:
                        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                    self.end_headers()
                    if body:
                        f.seek(start)
                        remain = end - start + 1
                        while remain:
                            data = f.read(min(1024**2, remain))
                            if not data:
                                break
                            self.wfile.write(data)
                            remain -= len(data)
            except (BrokenPipeError, ConnectionResetError):
                return
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                self.log_error("Recording error: %s", exc)
                self.send_error(
                    503, "Stored recording could not be opened. Retry the link."
                )

        def buffer(self, data, ctype, body):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            if body:
                self.wfile.write(data)

    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--port", type=int, default=8796)
    p.add_argument("--viewer-port", type=int, default=8797)
    a = p.parse_args()
    serve(a.root, a.port, a.viewer_port)
