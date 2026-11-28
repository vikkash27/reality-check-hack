"""Build synchronized H.264 review videos and the clip-to-policy observation timeline."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


ROLES = ("wrist", "left", "right")
# Inclusive candidate intervals anchored to archived policy diagnostics. Humans may move them.
QUEUE = {
    3: [(90, 150, "identity_at_first_lift"), (294, 504, "identity_after_regrasp"),
        (636, 726, "identity_at_bore")],
    2: [(0, 168, "identity_at_first_lift"), (300, 390, "identity_at_bore")],
    71: [(200, 256, "nut_placement_reference"), (416, 560, "seated_nut_moves_during_bolt_lay_flat")],
    69: [(360, 448, "nut_placement_reference"), (456, 678, "seated_nut_during_bolt_pick_and_orient")],
}
PAIR = {3: 2, 2: 3, 71: 69, 69: 71}


def clip_id(seed):
    return f"fixture-full-v3-{'dev' if seed < 64 else 'fresh'}-{seed:03d}"


def intervals(packets, episode_steps):
    if not packets or packets[0]["step"] != 0:
        raise ValueError("Missing observation at reset")
    for i, packet in enumerate(packets):
        end = packets[i+1]["step"] if i+1 < len(packets) else episode_steps
        if end <= packet["step"] or end > episode_steps:
            raise ValueError("Invalid packet timing")
        yield packet, end


def pack(seed, raw, destination):
    import av
    from PIL import Image, ImageDraw

    root = raw / str(seed)
    record = json.loads((root / "capture.json").read_text())
    if not all(record["match"].values()):
        raise ValueError("Frozen benchmark did not reproduce")
    result = record["result"]
    name = clip_id(seed)
    csvfile = destination / f"{name}.csv"
    video = destination / f"{name}.mp4"
    if video.exists():
        raise FileExistsError(video)
    with av.open(str(video), "w", options={"movflags":"+faststart"}) as container, csvfile.open("w", newline="") as f:
        encoder = container.add_stream("libx264", rate=20)
        encoder.width, encoder.height = 1920, 386
        encoder.pix_fmt = "yuv420p"
        encoder.thread_count = 3
        encoder.options = {"preset":"veryfast", "crf":"18"}
        rows = csv.writer(f)
        rows.writerow(["video_first_frame", "video_last_frame", "source_observation_step", "policy_stage"])
        for packet, end in intervals(record["packets"], result["steps"]):
            step = packet["step"]
            canvas = Image.new("RGB", (1920, 386), (15,19,22))
            draw = ImageDraw.Draw(canvas)
            for column, role in enumerate(ROLES):
                with Image.open(root / packet["files"][role]) as view:
                    if view.size != (640,360):
                        raise ValueError(f"Unexpected native {role} view size")
                    canvas.paste(view, (640*column,26))
                draw.text((640*column+8,5), f"{role.upper()}  |  observation step {step}", fill="white")
            frame = av.VideoFrame.from_image(canvas).reformat(format="yuv420p")
            for index in range(step, end):
                frame.pts = index
                for block in encoder.encode(frame):
                    container.mux(block)
            rows.writerow([step, end-1, step, packet["stage"]])
        for block in encoder.encode():
            container.mux(block)
    with av.open(str(video)) as container:
        encoded = container.streams.video[0]
        stream = dict(nb_frames=sum(1 for _ in container.decode(encoded)), width=encoded.width,
                      height=encoded.height, codec_name=encoded.codec_context.name,
                      r_frame_rate=f"{encoded.average_rate.numerator}/{encoded.average_rate.denominator}")
    if (int(stream["nb_frames"]),stream["r_frame_rate"],stream["codec_name"]) != (result["steps"],"20/1","h264"):
        raise ValueError("Incorrect output video timeline")
    return dict(clip_id=name, seed=seed, split="fixture_development" if seed<64 else "fixture_fresh_evaluation",
                training_eligible=False, companion=clip_id(PAIR[seed]), video=video.name,
                video_sha256=hashlib.sha256(video.read_bytes()).hexdigest(), frame_map=csvfile.name,
                frame_map_sha256=hashlib.sha256(csvfile.read_bytes()).hexdigest(), stream=stream,
                policy_calls=len(record["packets"]), instruction=result["instruction"], score=result["score"],
                success=result["success"], scorer_terminal=result["final"],
                archived_benchmark=record["archive"], archived_sha256=record["archived_sha256"],
                action_sha256=result["action_sha256"], initial_state_hash=result["initial_state_hash"],
                source_match=record["match"], review_status="pending_human_review",
                suggested_windows=[dict(start_frame=a,end_frame=b,question=q) for a,b,q in QUEUE[seed]])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    clips=[]
    for seed in QUEUE:
        clips.append(pack(seed,args.raw,args.out))
        print(clips[-1]["clip_id"],flush=True)
    (args.out / "clips.json").write_text(json.dumps(dict(version=1, clips=clips),indent=2)+"\n")


if __name__=="__main__":
    main()
