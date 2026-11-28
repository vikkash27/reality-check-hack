"""Read the sandbox resource counters after its worker exits."""

import json
import sys

from modal_proto import api_pb2


def usage(sid):
    import asyncio

    from modal.client import _Client

    async def fetch():
        client = await _Client.from_env()
        return await client.stub.SandboxGetResourceUsage(
            api_pb2.SandboxGetResourceUsageRequest(sandbox_id=sid)
        )

    r = asyncio.run(fetch())
    return {
        "cpu_core_s": r.cpu_core_nanosecs / 1e9,
        "gpu_s": r.gpu_nanosecs / 1e9,
        "memory_gib_s": r.mem_gib_nanosecs / 1e9,
        "gpu": r.gpu_type,
    }


if __name__ == "__main__":
    print(json.dumps(usage(sys.argv[1])))
