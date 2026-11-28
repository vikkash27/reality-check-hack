"""Read app-attributed billing and observed sandbox lifetimes for DEX-12."""

import argparse
import asyncio
import json
import subprocess
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path

from modal.client import _Client
from modal_proto import api_pb2


async def report(receipts, prices, billing):
    client = await _Client.from_env()
    hourly = {
        k: Decimal(prices[k])
        for k in (
            "gpu_hour_cost_rtx6000",
            "cpu_hour_cost_sandbox",
            "mem_gib_hour_cost_sandbox",
        )
    }
    rows = []
    total, ceiling = Decimal(0), Decimal(0)
    for file in receipts:
        launch = json.loads(file.read_text())
        summary = await client.stub.SandboxList(
            api_pb2.SandboxListRequest(
                app_id=launch["app"], include_finished=True, environment_name="main"
            )
        )
        sb = next(x for x in summary.sandboxes if x.id == launch["sandbox"])
        duration = sb.task_info.finished_at - sb.task_info.started_at
        if not sb.task_info.finished_at or duration <= 0:
            raise ValueError("Sandbox not finished")
        charges = [r for r in billing if r["object_id"] == launch["app"]]
        if not charges:
            raise ValueError("App charges not yet visible")
        subtotal = sum(Decimal(r["cost"]) for r in charges)
        rate = (
            4 * hourly["cpu_hour_cost_sandbox"]
            + 16 * hourly["mem_gib_hour_cost_sandbox"]
        )
        if launch["stage"] == "fit":
            rate += hourly["gpu_hour_cost_rtx6000"]
        max_cost = rate * Decimal(str(duration)) / 3600
        rows.append(
            {
                "run": launch["run"],
                "app": launch["app"],
                "sandbox": sb.id,
                "started_at": sb.task_info.started_at,
                "finished_at": sb.task_info.finished_at,
                "observed_wall_s": duration,
                "billing_report_rows": charges,
                "reported_cost_usd": str(subtotal),
                "wall_time_at_max_compute_allocation_usd": float(max_cost),
            }
        )
        total += subtotal
        ceiling += max_cost
    print(
        json.dumps(
            {
                "billing_read_utc": datetime.now(UTC).isoformat(),
                "source": "modal billing report --resolution h --show-resources; Modal SandboxList; modal billing rates",
                "hourly_usd": {k: str(v) for k, v in hourly.items()},
                "sandboxes": rows,
                "reported_cost_usd": str(total),
                "wall_time_at_max_compute_allocation_usd": float(ceiling),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipts", type=Path, nargs="+")
    p.add_argument("--day", default="2026-11-28")
    args = p.parse_args()
    prices = json.loads(
        subprocess.check_output(["modal", "billing", "rates", "--json"], text=True)
    )
    end = date.fromisoformat(args.day) + timedelta(days=1)
    billing = json.loads(
        subprocess.check_output(
            [
                "modal",
                "billing",
                "report",
                "--start",
                args.day,
                "--end",
                end.isoformat(),
                "--resolution",
                "h",
                "--show-resources",
                "--json",
            ],
            text=True,
        )
    )
    asyncio.run(report(args.receipts, prices, billing))
