"""Fresh layout families for a standalone learned motor primitive."""
from random import Random

PACK = "60b22acaa2deda6b93b18d8af04e178f62a7c561"
SOURCE = "c11228afb56e525935cc41873a57bb8172a947c1"
CALIBRATION = "3aa6a607cc642162ffb4c6c0946070bb4abf1fed"
SPLITS = {"train": (7791100, 32, ("office", "workshop")),
          "dev": (7792100, 8, ("office", "workshop")),
          "final": (7793100, 16, ("real_cell", "industrial_bay"))}
JOBS = ("bolt-tray", "washer-tray", "nut-tray", "nut-pocket")
SEATS = ["tray", "hex_m24", "hex_m30", "hex_m36", "bore_m16", "bore_m24", "bore_m30"]


def cases(split):
    start, count, rooms = SPLITS[split]
    for i in range(count):
        rng = Random(start+i)
        job = JOBS[i%4]
        kind, destination = job.split("-")
        size = 24 if split == "final" and job == "nut-pocket" else 30
        asset = {"bolt":"bolt_m30x100", "washer":"washer_m33", "nut":f"nut_m{size}"}[kind]
        # A bounded translation family, with disjoint samples and rooms at final.
        x = .70+rng.uniform(-.052,.052)
        y = -.27+rng.uniform(-.038,.038)
        yaw = rng.uniform(-70,70) if split!="final" else rng.choice((-1,1))*rng.uniform(75,110)
        target = "tray" if destination=="tray" else f"hex_m{size}"
        text = (f"Put the {kind} in the tray." if kind!="nut" else
                f"Place the M{size} nut into {'the tray' if destination=='tray' else 'its matching hex pocket'}.")
        if split=="final":
            # Candidate gets a composed phrasing absent from adaptive's strict nut grammar.
            candidate_text = f"Carefully carry the {kind} to the {'catch tray' if destination=='tray' else 'its matching hex pocket'} and leave it there."
        else:
            candidate_text = text
        spec = dict(task_id="learned_motion",kind="tabletop",visibility="public",instructions=[text],
            parts=[dict(id="part",part=asset,spawn=dict(xy=[x,y],jitter=[.007,.007],
                  yaw_deg=yaw,yaw_jitter_deg=12,pose="lying"))],goals=[dict(part="part",seat=target)],ordered=False)
        yield dict(seed=start+i,split=split,room=rooms[(i//4+i)%2],job=job,size=size,
                   spec=spec,candidate_instruction=candidate_text)


def novel_cases():
    """A separately declared unseen assembly composition with two requested parts."""
    for i in range(4):
        seed=7794100+i
        rng=Random(seed)
        spec=dict(task_id="learned_novel_composition",kind="tabletop",visibility="public",
            instructions=["Insert the M16 bolt in its matching hole, then put the washer in the tray."],
            parts=[dict(id="part",part="bolt_m16x50",spawn=dict(xy=[.70+rng.uniform(-.025,.025),-.27],
                   jitter=[.006,.006],yaw_deg=rng.uniform(-100,100),pose="lying")),
                   dict(id="second",part="washer_m33",spawn=dict(xy=[.49,-.37],jitter=[.006,.006],pose="lying"))],
            goals=[dict(part="part",seat="bore_m16"),dict(part="second",seat="tray")],ordered=True)
        yield dict(seed=seed,split="novel",room=("office","workshop","real_cell","industrial_bay")[i],
                   job="bolt-hole-then-washer-tray",size=16,spec=spec,candidate_instruction=spec["instructions"][0])


def public_cases():
    # Fresh controls preserve public variants and their complete original instructions.
    for i in range(4):
        task="bolt_and_nut_to_fixture" if i>=2 else "bolt_to_tray"
        seed=7795100+i
        yield dict(seed=seed,split="public",room=("office","workshop","real_cell","industrial_bay")[i],
                   job=task,size=0,spec=task,candidate_instruction=None)
