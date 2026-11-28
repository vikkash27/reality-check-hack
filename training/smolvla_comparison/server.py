"""Private local stdio inference worker for the stock Mac simulator."""

import argparse
import contextlib
import json
import sys
from pathlib import Path

from model import packet_input, predict, restore

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("assets", type=Path)
    p.add_argument("export", type=Path)
    p.add_argument("device")
    args = p.parse_args()
    with contextlib.redirect_stdout(sys.stderr):
        model, stats = restore(args.assets, args.export, args.device)
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        packet = json.loads(line)
        prediction = predict(model, *packet_input(packet), stats)[:6]
        print(json.dumps(prediction.tolist()), flush=True)
