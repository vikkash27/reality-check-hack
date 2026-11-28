"""Record provider CPU/memory counters or clearly labelled duration-based estimates."""
import argparse
import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

from modal.client import _Client
from modal_proto import api_pb2


async def measure(runs):
    client = await _Client.from_env()
    rates = json.loads(subprocess.check_output(["modal", "billing", "rates", "--json"], text=True))
    cpu_rate = float(rates["cpu_hour_cost_sandbox"])
    mem_rate = float(rates["mem_gib_hour_cost_sandbox"])
    report = dict(source="Modal SandboxList, SandboxGetResourceUsage and modal billing rates --json",
                  measured_at=datetime.now(timezone.utc).isoformat(),
                  hourly_usd=dict(cpu_core=cpu_rate, mem_gib=mem_rate), apps=[])
    for run in runs:
        launch = json.loads((run / "launch.json").read_text())
        app = launch["app"]
        sandboxes = await client.stub.SandboxList(api_pb2.SandboxListRequest(
            app_id=app, include_finished=True, environment_name="main"))
        rows = []
        for sb in sandboxes.sandboxes:
            use = await client.stub.SandboxGetResourceUsage(api_pb2.SandboxGetResourceUsageRequest(sandbox_id=sb.id))
            task = sb.task_info
            assert task.finished_at >= task.started_at > 0, sb.id
            duration = task.finished_at-task.started_at
            cpu = use.cpu_core_nanosecs / 1e9
            mem = use.mem_gib_nanosecs / 1e9
            assert use.gpu_nanosecs == 0
            measured = cpu > 0 and mem > 0
            rows.append(dict(id=sb.id, duration_s=round(duration, 3), metered_core_s=cpu, metered_gib_s=mem,
                             metered_gpu_s=0, cost_basis="provider" if measured else "requested resources x duration",
                             estimated_usd=round(((cpu if measured else launch["cpu"]*duration)*cpu_rate +
                               (mem if measured else launch["memory_mib"]/1024*duration)*mem_rate)/3600, 8)))
        report["apps"].append(dict(app=app, run=launch["run"], sandboxes=rows,
                                   estimated_usd=round(sum(r["estimated_usd"] for r in rows), 6)))
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("output", type=Path)
    cli.add_argument("runs", nargs="+", type=Path)
    args = cli.parse_args()
    report = asyncio.run(measure(args.runs))
    with args.output.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
