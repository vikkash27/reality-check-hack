"""Render the saved SDK runner journal's native camera images, without rerunning policy or simulation."""
import argparse
import base64
import gzip
from io import BytesIO
import json
from pathlib import Path
from PIL import Image, ImageDraw


def render(case):
    frames=[]
    with gzip.open(case/"journal.jsonl.gz","rt") as journal:
        for line in journal:
            record=json.loads(line)
            if record["type"] not in ("reset","engine_response"):
                continue
            response=record["response"]
            obs=response.get("observation",{})
            if not obs.get("images") or not obs.get("goal"):
                continue
            tile=Image.new("RGB",(600,245),"white")
            ImageDraw.Draw(tile).text((4,1),f"SDK HTTP, step {response['step']} | current / goal | wrist, left, right",fill="black")
            for i,k in enumerate(("images","goal")):
                for j,cam in enumerate(("wrist","left","right")):
                    with Image.open(BytesIO(base64.b64decode(obs[k][cam]))) as img:
                        tile.paste(img.resize((200,112)),(200*j,18+112*i))
            frames.append(tile)
    frames[0].save(case/"six-views-http.gif",save_all=True,append_images=frames[1:],duration=170,loop=0)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("cases",type=Path,nargs="+")
    for case in parser.parse_args().cases:render(case)
