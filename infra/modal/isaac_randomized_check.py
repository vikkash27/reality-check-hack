"""Validate training pairs and export a small human-readable view of actual Isaac output."""
import argparse
from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile


def verify(bundle, destination):
    import numpy as np
    from PIL import Image, ImageDraw
    destination.mkdir(parents=True, exist_ok=False)
    with ZipFile(bundle) as source:
        meta = json.loads(source.read("dataset.json"))
        roles = meta["roles"]
        groups = defaultdict(dict)
        pixel_totals = defaultdict(lambda: [0,0])
        previews = {}
        if roles != ["wrist","left","right"] or meta["size"] != [640,360]:
            raise ValueError("Unexpected observation contract")
        for record in meta["records"]:
            parent, variant = record["parent_id"], record["variant"]
            if variant in groups[parent] or set(record["views"]) != set(roles):
                raise ValueError(f"Duplicate variant or missing role for {parent}")
            frames = {}
            for role in roles:
                view = record["views"][role]
                arrays = []
                for modality in ("rgb","class"):
                    descriptor = view["paths"][modality]
                    filename = descriptor["path"]
                    expected = f"{record['split']}/{parent}/{variant}/{role}_{modality}.png"
                    if filename != expected:
                        raise ValueError(f"Unexpected path {filename}")
                    blob = source.read(filename)
                    if hashlib.sha256(blob).hexdigest() != descriptor["file_sha256"]:
                        raise ValueError(f"Digest mismatch: {filename}")
                    arr = np.asarray(Image.open(io.BytesIO(blob)))
                    size = (360,640,3) if modality=="rgb" else (360,640)
                    if arr.shape != size or arr.dtype != np.uint8:
                        raise ValueError(f"Modality mismatch: {filename}")
                    if modality == "class" and int(arr.max()) >= len(meta["classes"]):
                        raise ValueError(f"Invalid class ID: {filename}")
                    arrays.append(arr)
                    out = destination / filename
                    out.parent.mkdir(parents=True,exist_ok=True)
                    out.write_bytes(blob)
                frames[role] = arrays
                for label,(intersection,union) in view["reference_intersection_union"].items():
                    total = pixel_totals[label]
                    total[0] += intersection
                    total[1] += union
            groups[parent][variant] = record, frames
        if len(groups)!=8:
            raise ValueError("Expected eight distinct poses")
        rows=[]
        for parent,pairs in groups.items():
            if set(pairs)!={"cool","warm"}:
                raise ValueError(f"Incomplete pair {parent}")
            a, af = pairs["warm"]
            b, bf = pairs["cool"]
            if any(a[key]!=b[key] for key in ("split","proprio","cameras","instruction","parent_id","seed")):
                raise ValueError(f"Pose or split changed across appearance pair: {parent}")
            if min(a["appearance"]["table_prims"], b["appearance"]["table_prims"]) < 1:
                raise ValueError(f"No table received seeded material: {parent}")
            for role in roles:
                rgb, mask = af[role]
                rgb2,mask2 = bf[role]
                change = np.abs(rgb.astype(np.int16)-rgb2).mean()
                agreement = np.mean(mask==mask2)
                if change < 2 or agreement < .995:
                    raise ValueError(f"Invalid paired variation: {parent} {role}: {change}, {agreement}")
                rows.append(dict(parent=parent,split=a["split"],role=role,
                                 rgb_mean_absolute_change=float(change),class_agreement=float(agreement)))
            if a["split"] not in previews:
                previews[a["split"]] = (parent,af,bf)
        (destination/"dataset.json").write_bytes(source.read("dataset.json"))
        # Show real views and palette-coloured class masks. Original integer masks stay in each case folder.
        sheet=Image.new("RGB",(720,166*len(previews)*3),"white")
        draw=ImageDraw.Draw(sheet)
        palette=np.array([[20,20,25],[128,132,139],[83,85,93],[245,174,45],[239,216,158],
                          [29,182,190],[240,115,42],[87,110,214],[184,103,208],[163,163,168],
                          [255,95,72],[83,200,147],[148,132,244],[246,186,79]],dtype=np.uint8)
        line=0
        for split,(parent,af,bf) in previews.items():
            for title,frames,mask_mode in (("warm",af,False),("cool",bf,False),("semantic classes",af,True)):
                draw.text((5,line+1),f"{split}  {parent}  /  {title}       wrist  |  left  |  right",fill="black")
                for col,role in enumerate(roles):
                    arr = palette[frames[role][1]] if mask_mode else frames[role][0]
                    sheet.paste(Image.fromarray(arr).resize((240,135)),(240*col,line+23))
                line+=166
        sheet.save(destination/"preview.jpg",quality=90)
        summary = dict(bundle_sha256=hashlib.sha256(bundle.read_bytes()).hexdigest(),parents=len(groups),
                       train_parents=sum(v["warm"][0]["split"]=="train" for v in groups.values()),
                       dev_parents=sum(v["warm"][0]["split"]=="dev" for v in groups.values()),
                       triplets=len(meta["records"]),rgb_files=3*len(meta["records"]),mask_files=3*len(meta["records"]),
                       appearance_pairs=rows,reference_iou={k:i/u for k,(i,u) in pixel_totals.items() if u})
        (destination/"validation.json").write_text(json.dumps(summary,indent=2)+"\n")
        return summary


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle",type=Path)
    parser.add_argument("destination",type=Path)
    args=parser.parse_args()
    print(json.dumps(verify(args.bundle,args.destination),indent=2))
