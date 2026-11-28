"""Record actual Modal resource usage for a completed contact sandbox."""
import argparse
import asyncio
import json
from pathlib import Path
import time


async def measure(receipt):
    from modal.client import _Client
    from modal_proto import api_pb2

    record = json.loads(receipt.read_text())
    client = await _Client.from_env()
    response = await client.stub.SandboxList(api_pb2.SandboxListRequest(
        app_id=record["app_id"], environment_name="main", include_finished=True))
    entry = next(e for e in response.sandboxes if e.id == record["sandbox_id"])
    task = entry.task_info
    usage = await client.stub.SandboxGetResourceUsage(api_pb2.SandboxGetResourceUsageRequest(sandbox_id=entry.id))
    result = dict(app_id=record["app_id"], sandbox_id=entry.id, gpu=usage.gpu_type,
                  created_at=entry.created_at, started_at=task.started_at, finished_at=task.finished_at,
                  queue_s=(task.started_at or time.time())-entry.created_at,
                  completed=bool(task.finished_at),
                  gpu_seconds=usage.gpu_nanosecs/1e9, cpu_core_seconds=usage.cpu_core_nanosecs/1e9,
                  memory_gib_seconds=usage.mem_gib_nanosecs/1e9)
    result["estimated_compute_usd"] = (result["gpu_seconds"]*1.95 + result["cpu_core_seconds"]*.1419 + result["memory_gib_seconds"]*.024)/3600
    receipt.with_name("usage.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("receipt", type=Path)
    args = cli.parse_args()
    asyncio.run(measure(args.receipt))
