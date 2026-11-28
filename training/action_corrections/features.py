"""Public-only scene features. No simulator state is used by this module."""
import base64
import io
import re

import numpy as np
from PIL import Image

CAMERAS = ("wrist", "left", "right")
JOBS = ("bolt-tray", "washer-tray", "nut-tray", "nut-pocket")


def context(instruction):
    words=set(re.findall(r"[a-z]+",instruction.lower()))
    requested=words & {"washer","nut","bolt"}
    if len(requested)!=1 or "then" in words:
        raise ValueError("Untrained composed manipulation instruction")
    kind=next(iter(requested))
    seat="pocket" if "pocket" in words else "tray" if "tray" in words else None
    if kind is None or seat is None or f"{kind}-{seat}" not in JOBS:
        raise ValueError("Unsupported learned motor context")
    return f"{kind}-{seat}"


def extract(obs):
    from fixture import perception
    from . import runtime_vision as grounding
    from .runtime_vision import kit_models, tray_from_registration
    from kinematics import rz
    from vision import decode
    from .runtime_vision import side_washer
    from washer_rim import side_prior
    from bolt_transport.pose import estimate

    job=context(obs["instruction"])
    kind,destination=job.split("-")
    inv,camera=grounding.inventory(obs,outlines=kit_models())
    matches=[row for row in inv if row.kind==kind and row.changed>.25]
    if kind=="washer":
        xy,_=side_prior(decode(obs["images"]["right"]),decode(obs["goal"]["right"]),side_washer)
        yaw=0.
        size=33
        if xy is None:
            raise ValueError("Washer observation unavailable")
    elif kind=="bolt":
        part=estimate(obs)
        if part is None:
            raise ValueError("Bolt observation unavailable")
        xy=part.get("xy",part.get("body_xy"))
        if xy is None and matches:
            xy=matches[0].xy
        yaw=part.get("heading",part.get("yaw",0.))
        size=30
    else:
        if not matches:
            raise ValueError("Nut observation unavailable")
        row=max(matches,key=lambda row:row.changed)
        xy=row.xy
        pose=perception._fit(row.pixels,camera,"nut","side",obs)
        yaw=pose["yaw"]
        size=row.size
    tray=tray_from_registration(obs["goal"]["wrist"])
    if tray is None:
        raise ValueError("Goal fixture registration unavailable")
    target=tray[0]
    if destination=="pocket":
        registered=perception._fixture(obs["goal"]["wrist"])
        if registered is None or size not in (24,30,36):
            raise ValueError("Matching pocket unavailable")
        origin,rotation=registered
        y={24:-.0825,30:.0775,36:-.005}[size]
        target=origin+rz(rotation)[:2,:2]@[.07735,y]
    # Low-resolution image moments carry appearance and scene context.
    visuals=[]
    for phase in ("images","goal"):
        for view in CAMERAS:
            with Image.open(io.BytesIO(base64.b64decode(obs[phase][view]))) as im:
                rgb=np.asarray(im.convert("RGB").resize((4,3),Image.Resampling.BOX),float)/255.
            visuals.extend(rgb.reshape(-1))
    numeric=np.r_[np.asarray(xy),target,np.sin(yaw),np.cos(yaw),size/40,
                  obs["proprio"]["joint_pos"],obs["proprio"]["ee_pos"],obs["proprio"]["gripper"]]
    return job,np.r_[numeric,visuals],dict(source_xy=np.asarray(xy).tolist(),target_xy=np.asarray(target).tolist(),yaw=float(yaw),size=int(size))
