"""Read CPU-only resource meters for every sandbox in the diagnostic and retry batches."""

import asyncio
import json
import subprocess
import sys
from pathlib import Path

from modal.client import _Client
from modal.exception import ResourceExhaustedError
from modal_proto import api_pb2


def prices_now():
    prices = json.loads(
        subprocess.check_output(["modal", "billing", "rates", "--json"], text=True)
    )
    return [
        float(prices[k]) for k in ("cpu_hour_cost_sandbox", "mem_gib_hour_cost_sandbox")
    ]


async def measure(root, rates):
    client = await _Client.from_env()
    rows = [
        json.loads(line) for line in (root / "sandboxes.jsonl").read_text().splitlines()
    ]

    async def one(row):
        m = await client.stub.SandboxGetResourceUsage(
            api_pb2.SandboxGetResourceUsageRequest(sandbox_id=row["sandbox"])
        )
        assert not m.gpu_nanosecs
        cpu = m.cpu_core_nanosecs / 1e9
        gib = m.mem_gib_nanosecs / 1e9
        return {
            "sandbox": row["sandbox"],
            "metered_core_s": cpu,
            "metered_gib_s": gib,
            "gpu_s": 0,
            "estimated_usd": (cpu * rates[0] + gib * rates[1]) / 3600,
        }

    detail = []
    for row in rows:
        for delay in (1, 3, 8, 15, 30):
            try:
                detail.append(await one(row))
                break
            except ResourceExhaustedError:
                await asyncio.sleep(delay)
        else:
            raise RuntimeError("Modal did not return a resource meter")
        await asyncio.sleep(0.35)
    return {
        "source": "Modal SandboxGetResourceUsage and modal billing rates",
        "hourly_usd_cpu_gib": rates,
        "sandboxes": detail,
        "missing_meter": sum(r["metered_core_s"] == 0 for r in detail),
        "total_core_s": sum(r["metered_core_s"] for r in detail),
        "total_gib_s": sum(r["metered_gib_s"] for r in detail),
        "estimated_usd": sum(r["estimated_usd"] for r in detail),
    }


if __name__ == "__main__":
    print(json.dumps(asyncio.run(measure(Path(sys.argv[1]), prices_now())), indent=2))
