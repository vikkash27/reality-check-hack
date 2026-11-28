"""Meter all DEX-12 preparation attempts and the single fit at live Modal list rates."""

import argparse
import asyncio
import json
import subprocess
from pathlib import Path

from modal.client import _Client
from modal_proto import api_pb2


async def report(receipts, prices):
    client = await _Client.from_env()
    keys = (
        "gpu_hour_cost_rtx6000",
        "cpu_hour_cost_sandbox",
        "mem_gib_hour_cost_sandbox",
    )
    hourly = {k: float(prices[k]) for k in keys}
    rows = []
    for file in receipts:
        launch = json.loads(file.read_text())
        sandbox = launch["sandbox"]
        msg = await client.stub.SandboxGetResourceUsage(
            api_pb2.SandboxGetResourceUsageRequest(sandbox_id=sandbox)
        )
        seconds = [
            v / 1e9
            for v in (msg.gpu_nanosecs, msg.cpu_core_nanosecs, msg.mem_gib_nanosecs)
        ]
        cost = sum(v * hourly[k] / 3600 for k, v in zip(keys, seconds, strict=True))
        rows.append(
            {
                "run": launch["run"],
                "sandbox": sandbox,
                "stage": launch["stage"],
                "app": launch["app"],
                "gpu_s": seconds[0],
                "cpu_core_s": seconds[1],
                "memory_gib_s": seconds[2],
                "estimated_compute_usd": cost,
            }
        )
    print(
        json.dumps(
            {
                "hourly_usd": hourly,
                "sandboxes": rows,
                "estimated_compute_usd": sum(r["estimated_compute_usd"] for r in rows),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipts", type=Path, nargs="+")
    prices = json.loads(
        subprocess.check_output(["modal", "billing", "rates", "--json"], text=True)
    )
    asyncio.run(report(p.parse_args().receipts, prices))
