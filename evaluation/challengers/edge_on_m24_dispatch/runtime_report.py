"""Collect and verify independent official-process replays separately from native results."""
import argparse
import ast
import json
from pathlib import Path

ARMS = ("shipping", "previous", "candidate")


def collect(root, paired, out):
    sources = json.loads(paired.read_text())["fresh"]["meta"]
    panels = {}
    for study, name, cases in (
        ("known", "runtime2", [(98173044,24),(98173045,24),(98173044,36)]),
        ("replicate", "runtime-fresh", [(seed,size) for seed in range(98178000,98178016)
                                        for size in (24,36)]),
    ):
        details = {}
        records = {}
        for arm in ARMS:
            path = root/name
            lines = (path/(arm+".log")).read_text().splitlines()
            assert "ALL PASS" in lines and (path/(arm+".err")).read_text() == ""
            def value(prefix):
                return next(line[len(prefix):] for line in lines if line.startswith(prefix))
            assert value("SOURCE ") == sources[arm]["source"]
            info = json.loads((path/(arm+".json")).read_text())
            info.update(source=value("SOURCE "), device=value("DEVICE "), ready=ast.literal_eval(value("READY ")),
                        selftest="ALL PASS", loader=[s for s in lines if s.startswith("PASS ")],
                        peaks=json.loads(value("PEAKS ")))
            rows = [json.loads(l[5:]) for l in lines if l.startswith("HTTP ")]
            assert [(r["seed"],r["size"]) for r in rows] == cases
            info.update(rows=rows)
            details[arm] = info
            records[arm] = {(r["seed"],r["size"]):r for r in rows}
        parity = []
        for k in cases:
            s,p,c = (records[arm][k] for arm in ARMS)
            for field in ("reset","state"):
                assert s[field] == c[field] == p[field]
            parity.append(dict(seed=k[0],size=k[1],shipping=c["applied"]==s["applied"],
                               previous=c["applied"]==p["applied"]))
        panels[study] = dict(arms=details, parity=parity)
    out.write_text(json.dumps(panels, indent=2)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("root","paired","out"):
        cli.add_argument(arg, type=Path)
    collect(**vars(cli.parse_args()))
