"""Measure cold/warm SDK act on six native JPEGs already resident on Modal."""
import argparse
import base64
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import tarfile
import time

import numpy as np
import torch
import zstandard
from .participant import PurePolicy

INDEX = "71cd7d2ebd87ca251868572531126a94360fcae76ddce4dae35bb20819a76077"


def observation(root):
    encoded = (root / f"datasets/scale-public/v1/indexes/{INDEX}.json").read_bytes()
    assert sha256(encoded).hexdigest() == INDEX
    index = json.loads(encoded)
    seed = str(index["selected_train_seeds"][0])
    shard = next(s for s in index["shards"] if any(str(e["seed"]) == seed for e in s["episodes"]))
    data = (root / shard["path"]).read_bytes()
    assert sha256(data).hexdigest() == shard["sha256"]
    with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(data)) as decoded:
        with tarfile.open(fileobj=decoded, mode="r|") as stream:
            for member in stream:
                if member.name == seed + ".tar":
                    raw = stream.extractfile(member).read()
                    break
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as archive:
        def read(name):
            return archive.extractfile(seed + "/" + name).read()
        metadata = json.loads(read("episode.json"))
        with np.load(io.BytesIO(read("trajectory.npz"))) as z:
            q = z["state"][0].tolist()
        obs = dict(instruction=metadata["instruction"], proprio=dict(joint_pos=q[:6], gripper=q[6]))
        for field, prefix in (("images", "0-"), ("goal", "goal-")):
            obs[field] = {c: base64.b64encode(read(prefix + c + ".jpg")).decode("ascii")
                          for c in ("wrist", "left", "right")}
    return obs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    weights = args.checkpoint / "model.pt"
    obs = observation(args.root)
    os.environ["RC_WEIGHTS_DIR"] = str(args.checkpoint)
    start = time.monotonic()
    policy = PurePolicy()
    policy.load()
    torch.cuda.synchronize()
    load = time.monotonic() - start
    times = []
    first = None
    for _ in range(200):
        start = time.monotonic()
        action = policy.act(obs)
        serialized = json.dumps(action, allow_nan=False).encode()
        times.append(time.monotonic() - start)
        if first is None:
            first = serialized
        assert first == serialized
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                          sha256=sha256(weights.read_bytes()).hexdigest(), load_s=load,
                          first_act_s=times[0], warm_act_p50_s=float(np.median(times[1:])),
                          warm_act_p95_s=float(np.quantile(times[1:], .95)),
                          cumulative_200_calls_s=sum(times), requests=200,
                          deterministic=True, camera_decode_and_json_response=True,
                          http_transport_included=False,
                          peak_gpu_bytes=torch.cuda.max_memory_allocated())), flush=True)


if __name__ == "__main__":
    main()
