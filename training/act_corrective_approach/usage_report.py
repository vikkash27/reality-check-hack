"""Reconcile finished worker receipts against Modal's metered resource usage and rates."""

import argparse
import asyncio
import json
import subprocess
from pathlib import Path

from modal.client import _Client
from modal_proto import api_pb2


async def report(root, rates):
    client = await _Client.from_env()
    units = {
        "cpu_core_s": "cpu_hour_cost_sandbox",
        "gpu_s": "gpu_hour_cost_rtx6000",
        "memory_gib_s": "mem_gib_hour_cost_sandbox",
    }
    rows = []
    for group in ("collect", "fit"):
        for f in sorted((root / group).glob("*.json")):
            receipt = json.loads(f.read_bytes())
            sb = receipt["sandbox"]
            group_rows = await client.stub.SandboxList(
                api_pb2.SandboxListRequest(
                    app_id=receipt["app"],
                    environment_name="main",
                    include_finished=True,
                )
            )
            task = next(e.task_info for e in group_rows.sandboxes if e.id == sb)
            if not task.finished_at:
                raise ValueError(f"Worker still running {sb}")
            m = await client.stub.SandboxGetResourceUsage(
                api_pb2.SandboxGetResourceUsageRequest(sandbox_id=sb)
            )
            row = {
                "stage": group,
                "sandbox": sb,
                "allocation_s": task.finished_at - task.started_at,
                "status": task.result.status,
                "cpu_core_s": m.cpu_core_nanosecs / 1e9,
                "gpu_s": m.gpu_nanosecs / 1e9,
                "memory_gib_s": m.mem_gib_nanosecs / 1e9,
            }
            row["estimated_usd"] = sum(
                row[k] * float(rates[v]) / 3600 for k, v in units.items()
            )
            rows.append(row)
    return {
        "rows": rows,
        "rates_usd_hour": {k: rates[k] for k in units.values()},
        "totals": {k: sum(r[k] for r in rows) for k in (*units, "estimated_usd")},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("evidence", type=Path)
    path = parser.parse_args().evidence
    rates = json.loads(
        subprocess.check_output(["modal", "billing", "rates", "--json"], text=True)
    )
    (path / "usage.json").write_text(
        json.dumps(asyncio.run(report(path, rates)), indent=2) + "\n"
    )
