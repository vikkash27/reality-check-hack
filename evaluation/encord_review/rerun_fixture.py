"""Build and locally serve a synchronized review of the four frozen fixture captures."""
import argparse
import csv
import hashlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import itertools
import json
from pathlib import Path
import re
from urllib.parse import urlsplit
import shutil

from evaluation.rerun_journal import CAMERAS, STEP_SECONDS

SEEDS = (3, 2, 71, 69)
VIEWER = Path(__file__).resolve().parents[1] / "bench_site/review.html"
FIELDS = {"nut_met": "Nut seated", "small_bolt_met": "M16 seated", "violations": "Decoy in bore"}


def read_json(path):
    return json.loads(path.read_text())


def metadata(source, output):
    clips = {c["seed"]: c for c in read_json(source/"clips/clips.json")["clips"]}
    runs = []
    for seed in SEEDS:
        clip = clips[seed]
        raw = read_json(source/f"raw/{seed}/capture.json")
        scorer = read_json(source/f"scorer/{seed}/capture.json")
        for capture in (raw, scorer):
            assert all(capture["match"].values())
            for name in ("initial_state_hash", "action_sha256", "score", "success"):
                assert capture["result"][name] == clip[name]
        for key in ("video", "frame_map"):
            f = source/"clips"/clip[key]
            assert hashlib.sha256(f.read_bytes()).hexdigest() == clip[key+"_sha256"]
            (output/f.name).symlink_to(f.resolve())
        with (source/f"scorer/{seed}/score.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert [int(r["step"]) for r in rows] == list(range(1, raw["result"]["steps"] + 1))
        with (source/"clips"/clip["frame_map"]).open() as f:
            frame_map = list(csv.DictReader(f))
        assert len(frame_map) == len(raw["packets"]) == clip["policy_calls"]
        for i, (r, packet) in enumerate(zip(frame_map, raw["packets"])):
            end = raw["packets"][i+1]["step"] if i+1 < len(frame_map) else len(rows)
            assert tuple(map(int,list(r.values())[:3])) == (packet["step"], end-1, packet["step"])
            assert r["policy_stage"] == packet["stage"]
        intervals = []
        for field, label in FIELDS.items():
            for key, grouped in itertools.groupby(rows, lambda r: r[field]):
                group = list(grouped)
                if key not in ("", "0"):
                    intervals.append({"field":field, "label":label, "first":int(group[0]["step"]),
                                      "last":int(group[-1]["step"]), "value":key})
        runs.append({"seed":seed,"score":clip["score"],"success":clip["success"],"steps":len(rows),
                     "policy_calls":clip["policy_calls"],"instruction":clip["instruction"],
                     "video":clip["video"],"frame_map":clip["frame_map"],"intervals":intervals,
                     "action_sha256":clip["action_sha256"],"suggested_windows":clip["suggested_windows"],
                     "packets":raw["packets"],"rows":rows})
    return runs


def write_recording(source, output, runs):
    import rerun as rr
    import rerun.blueprint as rrb

    rr.init("frozen_fixture_review", spawn=False)
    rr.save(str(output/"fixture-review.rrd"))
    tabs = []
    for run in runs:
        seed = run["seed"]
        prefix = f"fixture/seed_{seed}"
        rows = run["rows"]
        last_stage = None
        for packet in run["packets"]:
            step = packet["step"]
            rr.set_time("step", sequence=step)
            rr.set_time("sim_time", duration=step * STEP_SECONDS)
            for role in CAMERAS:
                jpg = source/f"raw/{seed}"/packet["files"][role]
                rr.log(f"{prefix}/camera/{role}", rr.EncodedImage(contents=jpg.read_bytes(), media_type="image/jpeg"))
            if packet["stage"] != last_stage:
                rr.log(f"{prefix}/events", rr.TextLog(packet["stage"], level="INFO"))
                last_stage = packet["stage"]
        for interval in run["intervals"]:
            first, last = interval["first"], interval["last"]
            transitions = [(first, "begins")]
            if last < len(rows):
                transitions.append((last+1, "ends"))
            for step, description in transitions:
                rr.set_time("step", sequence=step)
                rr.set_time("sim_time", duration=step * STEP_SECONDS)
                rr.log(f"{prefix}/events", rr.TextLog(f"{interval['label']} {description}", level="WARN" if interval["field"]=="violations" else "INFO"))
        steps = [int(r["step"]) for r in rows]
        axes = [rr.TimeColumn("step", sequence=steps), rr.TimeColumn("sim_time", duration=[s*STEP_SECONDS for s in steps])]
        for key in (*FIELDS, "nut_distance_m", "small_bolt_z", "large_bolt_z", "nut_z"):
            subgroup = "flags" if key in FIELDS else "metres"
            values = [int(bool(r[key])) if key=="violations" else float(r[key]) for r in rows]
            rr.send_columns(f"{prefix}/{subgroup}/{key}", indexes=axes, columns=rr.Scalars.columns(scalars=values))
        rr.set_time("step",sequence=len(rows))
        rr.set_time("sim_time",duration=len(rows)*STEP_SECONDS)
        outcome = "complete" if run["success"] else "incomplete"
        rr.log(f"{prefix}/events",rr.TextLog(f"Terminal score {run['score']:.2f}, {outcome}"))
        cameras = rrb.Horizontal(*[rrb.Spatial2DView(origin=f"{prefix}/camera/{role}",name=role) for role in CAMERAS])
        diagnostics = rrb.Tabs(rrb.TimeSeriesView(origin=f"{prefix}/flags",name="Scorer flags"),
                               rrb.TimeSeriesView(origin=f"{prefix}/metres",name="Distance and height (m)"),
                               rrb.TextLogView(origin=f"{prefix}/events",name="Scoring and policy events"))
        tabs.append(rrb.Vertical(cameras, diagnostics, name=f"Seed {seed}", row_shares=[2,1]))
    for failure, companion in ((3, 2), (71, 69)):
        rows = []
        for seed in (failure, companion):
            prefix = f"fixture/seed_{seed}"
            rows.append(rrb.Horizontal(*[
                rrb.Spatial2DView(origin=f"{prefix}/camera/{role}", name=f"{seed} · {role}")
                for role in CAMERAS]))
        tabs.append(rrb.Vertical(*rows, name=f"{failure} vs {companion}"))
    rr.send_blueprint(rrb.Blueprint(rrb.Tabs(*tabs,active_tab=0),rrb.TimePanel(timeline="step",fps=1/STEP_SECONDS)))
    rr.disconnect()


class Handler(SimpleHTTPRequestHandler):
    """Byte ranges let the browser seek through a local clip or a large RRD."""
    def send_head(self):
        requested = urlsplit(self.path).path
        if requested == "/":
            self.path = "/review.html"
            requested = self.path
        files = {"/review.html", "/scoring.json", "/fixture-review.rrd", "/guarded-video-v1.rrd"}
        files.update(f"/fixture-full-v3-{'dev' if seed < 64 else 'fresh'}-{seed:03d}.{suffix}"
                     for seed in SEEDS for suffix in ("mp4", "csv"))
        if requested not in files:
            self.send_error(404)
            return None
        self.byte_count = None
        path = Path(self.translate_path(self.path))
        if path.is_dir():
            self.send_error(404)
            return None
        header = self.headers.get("Range")
        if not header:
            return super().send_head()
        if not path.is_file():
            self.send_error(404)
            return None
        match = re.fullmatch(r"bytes=(\d*)-(\d*)", header)
        size = path.stat().st_size
        if not match or not any(match.groups()) or not size:
            self.send_error(416)
            return None
        lo, hi = match.groups()
        start = int(lo) if lo else max(0,size-int(hi))
        end = min(int(hi),size-1) if lo and hi else size-1
        if start > end:
            self.send_error(416)
            return None
        self.send_response(206)
        self.send_header("Content-Type",self.guess_type(str(path)))
        self.send_header("Content-Range",f"bytes {start}-{end}/{size}")
        self.byte_count = end - start + 1
        self.send_header("Content-Length",str(self.byte_count))
        self.end_headers()
        f=path.open("rb")
        f.seek(start)
        return f

    def end_headers(self):
        if self.headers.get("Origin") == "http://127.0.0.1:8784":
            self.send_header("Access-Control-Allow-Origin","http://127.0.0.1:8784")
            self.send_header("Access-Control-Expose-Headers","Accept-Ranges, Content-Length, Content-Range")
        self.send_header("Accept-Ranges","bytes")
        super().end_headers()

    def copyfile(self, source, destination):
        if self.byte_count is None:
            return super().copyfile(source,destination)
        remaining=self.byte_count
        while remaining:
            data = source.read(min(1024*1024,remaining))
            if not data:
                return
            destination.write(data)
            remaining -= len(data)

    def handle(self):
        try:
            super().handle()
        except (BrokenPipeError,ConnectionResetError):
            pass


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=["build","serve"])
    cli.add_argument("--source",type=Path,default=Path(".local/encord-review/v1"))
    cli.add_argument("--output",type=Path,default=Path(".local/encord-review/v1/review"))
    cli.add_argument("--port",type=int,default=8783)
    args=cli.parse_args()
    output=args.output.resolve()
    if args.action=="build":
        output.mkdir(parents=True,exist_ok=False)
        try:
            runs=metadata(args.source.resolve(),output)
            write_recording(args.source.resolve(),output,runs)
            export=[{k:v for k,v in r.items() if k not in ("packets","rows")} for r in runs]
            (output/"scoring.json").write_text(json.dumps(export,indent=2)+"\n")
            (output/"review.html").symlink_to(VIEWER)
            guarded = Path(".local/fixture-lab/guarded-video-v1.rrd").resolve()
            if guarded.is_file():
                (output/guarded.name).symlink_to(guarded)
        except Exception:
            shutil.rmtree(output)
            raise
    else:
        from functools import partial
        if not (output/"scoring.json").is_file():
            cli.error("Build the local review before serving it")
        server=ThreadingHTTPServer(("127.0.0.1",args.port),partial(Handler,directory=str(output)))
        server.serve_forever()


if __name__=="__main__":
    main()
