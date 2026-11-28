"""Read per-sandbox metering and finished timestamps for this named evidence run."""
import argparse
import asyncio
from datetime import datetime, timezone
from decimal import Decimal
import json
from pathlib import Path
import subprocess

from modal.client import _Client
from modal_proto import api_pb2


async def usage(root):
    launch = json.loads((root / "launch.json").read_text())
    prices = json.loads(subprocess.check_output(["modal", "billing", "rates", "--json"], text=True))
    keys = ("cpu_hour_cost_sandbox", "mem_gib_hour_cost_sandbox", "gpu_hour_cost_rtx6000")
    rates = {key: prices[key] for key in keys}
    client = await _Client.from_env()
    sandboxes = await client.stub.SandboxList(api_pb2.SandboxListRequest(
        app_id=launch["app_id"], include_finished=True, environment_name="main"))
    rows = []
    total = Decimal(0)
    for path in sorted(root.glob("bolt*.json")):
        case = json.loads(path.read_text())
        sandbox_id = case["sandbox_id"]
        sandbox = next(sb for sb in sandboxes.sandboxes if sb.id == sandbox_id)
        measured = await client.stub.SandboxGetResourceUsage(api_pb2.SandboxGetResourceUsageRequest(
            sandbox_id=sandbox_id))
        assert sandbox.task_info.finished_at and measured.gpu_nanosecs and measured.cpu_core_nanosecs
        values = measured.cpu_core_nanosecs, measured.mem_gib_nanosecs, measured.gpu_nanosecs
        cost = sum(Decimal(n) * Decimal(rates[key]) for n, key in zip(values, keys)) / Decimal(3_600_000_000_000)
        total += cost
        rows.append({"sandbox_id": sandbox_id, "task": case["task"], "gpu": measured.gpu_type,
                     "started_utc": datetime.fromtimestamp(sandbox.task_info.started_at, timezone.utc).isoformat(),
                     "finished_utc": datetime.fromtimestamp(sandbox.task_info.finished_at, timezone.utc).isoformat(),
                     "gpu_seconds": measured.gpu_nanosecs / 1e9, "cpu_core_seconds": measured.cpu_core_nanosecs / 1e9,
                     "mem_gib_seconds": measured.mem_gib_nanosecs / 1e9, "estimated_compute_usd": round(float(cost), 8)})
    out = {"source": "Modal SandboxList, SandboxGetResourceUsage and modal billing rates --json",
           "meter_read_utc": datetime.now(timezone.utc).isoformat(),
           "hourly_usd": rates, "sandboxes": rows, "estimated_compute_usd": round(float(total), 8)}
    (root / "usage.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    asyncio.run(usage(parser.parse_args().output))
