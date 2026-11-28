"""Extract privileged, pre-contact goal-part offsets for auxiliary training only."""
import argparse
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import io
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
from rc_engine import schema
from rc_engine.tasks.tabletop import TabletopEnv


INDEX = "71cd7d2ebd87ca251868572531126a94360fcae76ddce4dae35bb20819a76077"
PACK = "60b22acaa2deda6b93b18d8af04e178f62a7c561"
VIEWS = ("wrist", "left", "right")


def check(test, message):
    if not test:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as data:
        h = sha256()
        for chunk in iter(lambda: data.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def checked_json(path, expected):
    check(digest(path) == expected, f"File changed: {path}")
    return json.loads(path.read_bytes())


def reset(meta):
    env = TabletopEnv(meta["task"])
    env.configure_episode("three_view", 1200, None)
    env.render = False
    dx = meta["dx_m"]
    if dx:
        # Same rigid translation as the immutable public_curriculum collector.
        draw = env._draw_episode
        def translated(*args):
            ep, layout = draw(*args)
            ep.fixture = replace(ep.fixture, x=ep.fixture.x+dx)
            ep.clutter_pose = {k:(p+[dx,0], yaw) for k,(p,yaw) in ep.clutter_pose.items()}
            layout = {k:replace(v, xy=v.xy+[dx,0], pos=v.pos+[dx,0,0]) for k,v in layout.items()}
            return ep, layout
        env._draw_episode = translated
    try:
        env.reset(meta["seed"], options={"profile":"public", "room":meta["room"]})
        check(env._room_switch.shown == meta["room"], "Native room mismatch")
    except BaseException:
        env.close()
        raise
    return env


def pad_ids(env):
    ids = []
    for end in ("left_pad1", "right_pad1"):
        hits = [i for i in range(env.model.ngeom) if env.model.geom(i).name.endswith(end)]
        check(len(hits) == 1, f"Missing or ambiguous contact pad {end}")
        ids.append(hits[0])
    return ids


def projection(env, position):
    # MuJoCo camera frame is +X right, +Y up, -Z forward. JPEG row increases down.
    pixels = np.zeros((3,2), np.float32)
    visible = np.zeros(3, bool)
    for i, view in enumerate(VIEWS):
        c = env.model.camera(view).id
        xyz = env.data.cam_xmat[c].reshape(3,3).T @ (position - env.data.cam_xpos[c])
        if xyz[2] < -1e-5:
            f = 180.0 / np.tan(np.deg2rad(env.model.cam_fovy[c])/2)
            pixels[i] = [319.5 + f*xyz[0]/(-xyz[2]), 179.5 - f*xyz[1]/(-xyz[2])]
            visible[i] = 0 <= pixels[i,0] < 640 and 0 <= pixels[i,1] < 360
    return pixels, visible


def empty_arrays(frame):
    n = len(frame)
    return dict(frame=frame, offset_xyz=np.zeros((n,3),np.float32), valid=np.zeros(n,bool),
                projection_uv=np.zeros((n,3,2),np.float32), in_frame=np.zeros((n,3),bool),
                target_world_xyz=np.zeros((n,3),np.float32), jaw_world_xyz=np.zeros((n,3),np.float32))


def original_labels(meta, journal, frame, prepared_state):
    out = empty_arrays(frame)
    goals = meta["scene"]["goals"]
    if len(goals) != 1:
        return out, "", "ambiguous_multiple_scored_targets", {}
    target = goals[0]["part"]
    asset = meta["scene"]["parts"][target]["asset"]
    check(asset.startswith("bolt_m"), f"Unexpected scored asset {asset}")
    rows = {int(t):i for i,t in enumerate(frame)}
    env = reset(meta)
    end_reason = "complete"
    nverified = 0
    bitwise_ticks = 0
    max_measurement_error = 0.
    max_target_error = 0.
    max_qtarget_error = 0.
    max_rot_error = 0.
    hash_match = env.state_hash() == meta["initial_hash"]
    try:
        check([g.part for g in env.task.goals] == [target], "Scorer target mismatch")
        check(env.task.part(target).part.part_id == asset, "Scorer asset mismatch")
        check([c.name for c in env.spec.cameras] == list(VIEWS), "Unexpected camera order")
        pads = pad_ids(env)
        initial = env.part_pose(target)[0].copy()
        for name,source in meta["scene"]["parts"].items():
            xyz,rot = env.part_pose(name)
            max_target_error=max(max_target_error,float(np.linalg.norm(xyz-np.asarray(source["xyz"]))))
            max_rot_error=max(max_rot_error,float(np.max(np.abs(rot-np.asarray(source["rot"])))))
        check(max_target_error<=.0001 and max_rot_error<=.002,
              f"Initial position/orientation diverged: {meta['seed']} {max_target_error} m {max_rot_error}")
        require_cameras=meta["scene"]["variation"]["camera_offset"]
        for name,(position,angle) in require_cameras.items():
            p,a=env.episode.camera_offset[name]
            np.testing.assert_allclose(p,position,atol=1e-12,rtol=0)
            np.testing.assert_allclose(a,angle,atol=1e-12,rtol=0)
        for t, requested in enumerate(journal["requested"]):
            check(t == env.step_count and t<len(journal["state"]), "Pre-action tick mismatch")
            raw = env._obs()
            observed = np.r_[raw.joint_pos,raw.gripper]
            err=float(np.max(np.abs(observed-journal["state"][t])))
            if err>1e-5:
                end_reason="native_measured_state_diverged";break
            max_measurement_error=max(max_measurement_error,err)
            qe=float(np.max(np.abs(env.target-journal["target"][t])))
            if qe>1e-7:
                end_reason="native_commanded_target_diverged";break
            max_qtarget_error=max(max_qtarget_error,qe)
            location = env.part_pose(target)[0]
            if target in env._contact_parts():
                end_reason = "target_robot_contact"
                break
            if np.linalg.norm(location-initial) > .002:
                end_reason = "target_moved_over_2mm"
                break
            if t in rows:
                i = rows[t]
                np.testing.assert_allclose(observed,prepared_state[i],rtol=0,atol=1.1e-5)
                jaw = env.data.geom_xpos[pads].mean(0)
                out["offset_xyz"][i] = location - jaw
                out["valid"][i] = True
                out["projection_uv"][i],out["in_frame"][i] = projection(env,location)
                out["target_world_xyz"][i] = location
                out["jaw_world_xyz"][i] = jaw
            # The first close call itself sees an unperturbed pre-action state.
            if requested[6] <= .35:
                end_reason = "first_close_command"
                break
            (cmd,) = schema.parse_action(dict(type="joint_delta",values=requested[:6].tolist(),gripper=float(requested[6])))
            former = env.target.copy()
            env.step(cmd)
            if np.max(np.abs((env.target-former)-journal["action"][t,:6]))>1e-7:
                end_reason="native_applied_command_diverged";break
            bitwise_ticks+=int(env.state_hash()==journal["hashes"][t])
            nverified += 1
    finally:
        env.close()
    return out, target, end_reason, dict(exact_replay_ticks=bitwise_ticks,native_applied_steps=nverified,
            initial_hash_bitwise=hash_match,max_preaction_state_error=max_measurement_error,
            max_initial_position_error_m=max_target_error,max_initial_rotation_matrix_error=max_rot_error,
            max_commanded_target_error_rad=max_qtarget_error)


def write_record(output, rec, arrays, target, reason, verified):
    name = sha256((rec["scene_group"]+rec["trajectory_sha256"]).encode()).hexdigest()+".npz"
    path = output/name
    check(not path.exists(), "Duplicate scene/trajectory key")
    np.savez_compressed(path, **arrays)
    return dict(scene_group=rec["scene_group"],parent=rec.get("parent",rec["scene_group"]),seed=rec["seed"],
                split=rec["split"],family=rec["family"],trajectory_sha256=rec["trajectory_sha256"],
                source_file_sha256=rec["sha256"],file=name,sha256=digest(path),target_id=target,
                windows=len(arrays["frame"]),valid_count=int(arrays["valid"].sum()),mask_reason=reason,
                exact_replay_ticks=verified)


def process_original(volume, prepared, members, output):
    import zstandard
    index_path=volume/f"datasets/scale-public/v1/indexes/{INDEX}.json"
    index=checked_json(index_path,INDEX)
    check(index["pack"]==PACK,"Wrong organiser pack")
    by_seed={r["seed"]:r for r in prepared["records"] if r["seed"] in members}
    check(len(by_seed)==len(members), "Missing retained originals")
    results=[]
    for shard in index["shards"]:
        wanted={str(r["seed"])+".tar":r for r in shard["episodes"] if r["seed"] in by_seed}
        if not wanted:
            continue
        path=volume/shard["path"]
        check(digest(path)==shard["sha256"],"Raw shard identity mismatch")
        with path.open("rb") as blob, zstandard.ZstdDecompressor().stream_reader(blob) as stream:
            with tarfile.open(fileobj=stream,mode="r|") as outer:
                for info in outer:
                    if info.name not in wanted:
                        continue
                    rawrec=wanted.pop(info.name)
                    seed=rawrec["seed"]
                    rec=by_seed[seed]
                    with tarfile.open(fileobj=io.BytesIO(outer.extractfile(info).read()),mode="r:") as ep:
                        def read(k):
                            return ep.extractfile(f"{seed}/{k}").read()
                        meta=json.loads(read("episode.json"))
                        check(all(meta[k] for k in ("admitted","success","replayed","decoys_clear")) and
                              not meta["protective_stop"] and meta["split"]=="train", "Ineligible original trajectory")
                        check(meta["initial_hash"]==rawrec["initial_hash"] and
                              meta["trajectory_sha256"]==rec["trajectory_sha256"]==rawrec["trajectory_sha256"] and
                              meta["scene_group"]==rec["scene_group"], "Source/prepared trajectory mismatch")
                        raw=read("trajectory.npz")
                        check(sha256(raw).hexdigest()==rawrec["trajectory_sha256"],"Wrong native journal")
                    pp=prepared["root"]/rec["file"]
                    check(digest(pp)==rec["sha256"], "Prepared trajectory changed")
                    with np.load(pp,allow_pickle=False) as z, np.load(io.BytesIO(raw),allow_pickle=False) as j:
                        check(str(z["instruction"])==meta["instruction"],"Instructions differ")
                        frame=z["frame"]
                        check(np.array_equal(frame,[c["frame"] for c in meta["calls"]]),"Camera calls misaligned")
                        np.testing.assert_array_equal(z["state"],j["state"][frame].astype(np.float32))
                        arrays,target,reason,n=original_labels(meta,j,frame,z["state"])
                    r=write_record(output,rec,arrays,target,reason,n.get("exact_replay_ticks",0))
                    r.update(n)
                    results.append(r)
        check(not wanted, "Missing original source episodes")
        print("original records",len(results),"valid labels",sum(x["valid_count"] for x in results),flush=True)
    check(len(results)==len(by_seed),"Incomplete outlet")
    return results


def expanded_spec(attempt):
    from rc_engine.tasks.tabletop import TableTask
    target, seat = attempt["target"], attempt["seat"]
    if attempt.get("scene_parts"):
        parts = attempt["scene_parts"]
        goals = [{k:v for k,v in g["goal"].items() if v} for g in attempt["goals"]]
        check(len(goals)==1 and goals[0]["part"]==target, "Ambiguous expanded goal")
        return TableTask.from_json(dict(task_id="expanded_native_mixed",visibility="public",
            instruction=attempt["instruction"],parts=parts,goals=goals,
            decoys=[dict(part=p["id"],not_in=[seat]) for p in parts if p["id"]!=target]))
    # Reconstruct the producer's deterministic two-nut scenario from training/nut_perception/scenes.py.
    check(attempt["family"]=="nut_size_selection" and attempt["size"] in (24,36), "Unsupported scene spec")
    seed=attempt["seed"]
    rng=np.random.default_rng(seed)
    a=np.array([rng.uniform(.71,.83),rng.uniform(-.24,-.14)])
    b=a+(np.array([-.082,-.082]) if seed%3==0 else np.array([-.11,-.095]))+rng.uniform(-.016,.016,2)
    anchors=[a,b] if rng.integers(2) else [b,a]
    parts=[]
    for i,(size,xy) in enumerate(zip((24,36),anchors)):
        parts.append(dict(id=f"m{size}",part=f"nut_m{size}",spawn=dict(xy=xy.tolist(),jitter=[.006,.006],
                         yaw_jitter_deg=60,pose="on_edge" if (seed+2*i)%4==0 else "lying")))
    parts.append(dict(id="decoy",part=("washer_m16","nut_m12","nut_m30")[seed%3],spawn=dict(
                 xy=[rng.uniform(.54,.58),rng.uniform(-.095,-.05)],jitter=[.008,.008],yaw_jitter_deg=60,pose="lying")))
    seats=["tray","hex_m24","hex_m30","hex_m36","bore_m16","bore_m24","bore_m30"]
    return TableTask.from_pack(dict(task_id="lab_gray_selection",kind="tabletop",visibility="public",
            instructions=[attempt["instruction"]],parts=parts,spawn_swap=False,goals=[dict(part=target,seat=seat)],
            decoys=[dict(part=p["id"],not_in=seats) for p in parts if p["id"]!=target]))


def expanded_labels(attempt, rec, frames, states, commands):
    env=TabletopEnv(expanded_spec(attempt))
    out=empty_arrays(frames)
    ti={int(t):i for i,t in enumerate(frames)}
    target=attempt["target"]
    try:
        env.configure_episode("three_view",1200,None)
        env.render=False
        env.reset(attempt["seed"],options={"profile":"public","room":attempt["room"]})
        check([g.part for g in env.task.goals]==[target] and
              [env.task.part(target).part.part_id]==rec["target_assets"], "Native goal identity differs")
        original_poses=(attempt.get("positions") or {k:p["xyz_m"] for k,p in attempt["initial_parts"].items()})
        pose_error=max(float(np.linalg.norm(env.part_pose(k)[0]-np.asarray(p))) for k,p in original_poses.items())
        check(pose_error<=.0001, f"Initial recorded part pose differs >0.1 mm for {rec['parent']}: {pose_error}")
        initial=env.part_pose(target)[0].copy()
        pads=pad_ids(env)
        matching_hash=env.state_hash()==attempt["initial_hash"]
        witness_max_q=0.
        reason="no_further_verified_action"
        consumed=0
        for t in range(max(frames)+1):
            if target in env._contact_parts():
                reason="target_robot_contact";break
            pos=env.part_pose(target)[0]
            if np.linalg.norm(pos-initial)>.002:
                reason="target_moved_over_2mm";break
            if t in ti:
                i=ti[t]
                raw=env._obs()
                err=float(np.max(np.abs(states[i]-np.r_[raw.joint_pos,raw.gripper])))
                if err>1e-6:
                    reason="measured_state_replay_diverged";break
                witness_max_q=max(witness_max_q,err)
                jaw=env.data.geom_xpos[pads].mean(0)
                out["valid"][i]=True
                out["offset_xyz"][i]=pos-jaw
                out["target_world_xyz"][i]=pos
                out["jaw_world_xyz"][i]=jaw
                out["projection_uv"][i],out["in_frame"][i]=projection(env,pos)
            if t not in commands:
                break
            cmd=commands[t]
            if cmd[6]<=.35:
                reason="first_close_command";break
            (action,)=schema.parse_action(dict(type="joint_delta",values=cmd[:6].tolist(),gripper=float(cmd[6])))
            previous=env.target.copy()
            env.step(action)
            if np.max(np.abs(env.target-previous-cmd[:6]))>1e-7:
                reason="applied_command_replay_diverged";break
            consumed+=1
        return out,reason,consumed,matching_hash,witness_max_q,pose_error
    finally:
        env.close()


def process_expanded(volume, prepared_root, source_spec, output):
    spec=json.loads(source_spec.read_bytes())
    prep=json.loads((prepared_root/"manifest.json").read_bytes())
    by_parent={r["parent"]:r for r in prep["records"]}
    results=[]
    for ref in spec["archives"]:
        path=volume/ref["path"]
        check(digest(path)==ref["sha256"] and ref["sha256"] in prep["archives"],"Expanded archive pin differs")
        with tarfile.open(path) as archive:
            manifests=[m for m in archive if m.isfile() and Path(m.name).name=="manifest.json"]
            check(len(manifests)==1,"Ambiguous raw source manifest")
            raw=archive.extractfile(manifests[0]).read()
            check(sha256(raw).hexdigest()==ref["manifest_sha256"],"Source manifest changed")
            manifest=json.loads(raw)
            prefix=Path(manifests[0].name).parent
            def read(name):
                return archive.extractfile(str(prefix/name)).read()
            report=json.loads(read("report.json"))
            check(report["manifest_sha256"]==ref["manifest_sha256"],"Physical report pin differs")
            attempts={a["parent"]:a for a in report["attempts"] if a.get("accepted")}
            grouped={}
            for r in manifest["windows"]:
                grouped.setdefault(r["parent"],[]).append(r)
            for parent,rows in grouped.items():
                rec=by_parent[parent]
                a=attempts[parent]
                check(rec["split"]=="train" and rec["trajectory_sha256"]==a["trajectory_sha256"] and
                      rec["steps_exact"] and a["replayed"] and a["native_success"] and a["physical"]["released"],
                      "Invalid source track")
                f=prepared_root/rec["file"]
                check(digest(f)==rec["sha256"],"Prepared data changed")
                with np.load(f,allow_pickle=False) as z:
                    frame=z["frame"]; state=z["state"]
                commands={}
                for w in sorted(rows,key=lambda r:r["frame"]):
                    blob=read(w["file"])
                    check(sha256(blob).hexdigest()==w["sha256"],"Changed source actions")
                    with np.load(io.BytesIO(blob),allow_pickle=False) as z:
                        for t,cmd in enumerate(z["action"],w["frame"]):
                            check(t not in commands or np.array_equal(commands[t],cmd),"Overlapping source dQ differs")
                            commands[t]=cmd
                out,reason,count,hash_match,err,pose_error=expanded_labels(a,rec,frame,state,commands)
                r=write_record(output,rec,out,a["target"],reason,0)
                r.update(native_applied_steps=count,initial_hash_bitwise=hash_match,max_preaction_state_error=err,max_initial_position_error_m=pose_error)
                results.append(r)
    check(len(results)==len(by_parent), "Incomplete expanded cohort")
    return results


def main(args):
    import os
    check(os.environ.get("RC_SAFETY_STOP")=="enforce", "Use RC_SAFETY_STOP=enforce")
    # PUBLISHED_FROM may live in the separately mounted pack root on Modal.
    import rc_engine
    pf=Path(rc_engine.__file__).resolve().parents[2]/"PUBLISHED_FROM"
    if args.pack:
        pf=args.pack/"PUBLISHED_FROM"
    check(pf.read_text().strip()==PACK,"Wrong engine pack")
    membership=json.loads(args.membership.read_bytes())
    check(membership["index_sha256"]==INDEX, "Wrong membership source index")
    prepared=checked_json(args.prepared/"manifest.json",membership["prepared_sha256"])
    prepared["root"]=args.prepared
    members={r["seed"] for r in membership["records"] if r["role"]=="retained" and r["split"]=="train"}
    check(len(members)==201, "Expected 201 original retained train parents")
    check(not args.output.exists(), "Output already exists")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        output=Path(temp)/"data";output.mkdir()
        if args.expanded_only:
            check(args.expanded and args.expanded_sources, "Expanded mode requires archive and prepared sources")
            results=process_expanded(args.volume,args.expanded,args.expanded_sources,output)
        else:
            results=process_original(args.volume,prepared,members,output)
            if args.expanded or args.expanded_sources:
                check(args.expanded and args.expanded_sources, "Incomplete expanded arguments")
                results.extend(process_expanded(args.volume,args.expanded,args.expanded_sources,output))
        reset_offsets=[]
        for r in results:
            if r["family"]=="bolt" and r["valid_count"]:
                with np.load(output/r["file"],allow_pickle=False) as z:
                    mask=(z["frame"]==0)&z["valid"]
                    if mask.any():
                        reset_offsets.append(z["offset_xyz"][mask][0])
        check(args.expanded_only or len(reset_offsets)==101,"Expected valid frame zero on all original training bolts")
        reset_prior=(dict(frame=0,parents=len(reset_offsets),mean_offset_xyz_m=np.mean(reset_offsets,axis=0,dtype=np.float64).tolist()) if reset_offsets else None)
        summary=dict(frame0_bolt_prior=reset_prior,format="grounding-offset-v1",records=results,
                     native_pack=PACK,index_sha256=INDEX,membership_sha256=digest(args.membership),
                     valid_count=sum(r["valid_count"] for r in results),replay_ticks=sum(r["exact_replay_ticks"] for r in results),
                     family_valid=dict(Counter({f:sum(r["valid_count"] for r in results if r["family"]==f) for f in sorted({r["family"] for r in results})})),
                     axes="MuJoCo world XYZ, metres. Target body origin minus mean of left_pad1 and right_pad1 collision geom centers; no clipping.",
                     camera_order=VIEWS,projection="Geometric projection in 640x360 RGB; occlusion unknown.")
        (output/"manifest.json").write_text(json.dumps(summary,indent=2)+"\n")
        output.rename(args.output)
    print("DONE",len(results),summary["valid_count"],digest(args.output/"manifest.json"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for arg in ("volume","membership","prepared","output"):
        p.add_argument("--"+arg,type=Path,required=True)
    p.add_argument("--pack",type=Path)
    p.add_argument("--expanded",type=Path)
    p.add_argument("--expanded-sources",type=Path)
    p.add_argument("--expanded-only",action="store_true")
    main(p.parse_args())
