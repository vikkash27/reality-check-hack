"""Audit Modal allocation and stop this one sandbox before the allocation ceiling."""
import argparse
import asyncio
import json
from pathlib import Path
import time


async def measure(receipt, guard):
    from modal import Sandbox
    from modal.client import _Client
    from modal_proto import api_pb2

    record = json.loads(receipt.read_text())
    if record.get("gpu") != "RTX-PRO-6000" or not record["run"].startswith("nut-perception-"):
        raise ValueError("unexpected receipt")
    client = await _Client.from_env()
    while True:
        response = await client.stub.SandboxList(api_pb2.SandboxListRequest(
            app_id=record["app"], environment_name="main", include_finished=True))
        entry = next(s for s in response.sandboxes if s.id == record["sandbox"])
        task = entry.task_info
        report = dict(sandbox=entry.id, created=entry.created_at, started=task.started_at,
                      finished=task.finished_at, gpu_seconds=0., allocation_seconds=0.)
        if task.started_at:
            report["allocation_seconds"] = (task.finished_at or time.time()) - task.started_at
            usage = await client.stub.SandboxGetResourceUsage(api_pb2.SandboxGetResourceUsageRequest(
                sandbox_id=entry.id))
            report.update(gpu=usage.gpu_type, gpu_seconds=usage.gpu_nanosecs/1e9,
                          cpu_core_seconds=usage.cpu_core_nanosecs/1e9,
                          memory_gib_seconds=usage.mem_gib_nanosecs/1e9)
        report["queue_seconds"] = (task.started_at or time.time()) - entry.created_at
        dest = receipt.with_name("usage.json")
        tmp = dest.with_suffix(".new")
        tmp.write_text(json.dumps(report, indent=2) + "\n")
        tmp.replace(dest)
        if not guard or task.finished_at:
            print(json.dumps(report), flush=True)
            return
        if max(report["gpu_seconds"], report["allocation_seconds"]) > 390:
            sandbox = await Sandbox.from_id.aio(entry.id)
            await sandbox.terminate.aio()
        await asyncio.sleep(5)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("receipt", type=Path)
    cli.add_argument("--guard", action="store_true")
    a = cli.parse_args()
    asyncio.run(measure(a.receipt, a.guard))
