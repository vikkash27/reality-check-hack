"""Render paired physical traces at acquisition and the first divergent held-out layout."""

import argparse
import gzip
import json
import os
import subprocess
from pathlib import Path

import numpy as np


def read(path, mode, seed):
    return json.loads(
        gzip.decompress((path / f"{mode}-{seed}" / "trace.json.gz").read_bytes())
    )


def plot(path, output, seeds):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        2, len(seeds), figsize=(5 * len(seeds), 5.6), sharey="row", squeeze=False
    )
    colors = {"teacher": "#232323", "flux": "#1c7293", "state": "#ac5b26"}
    for col, seed in enumerate(seeds):
        teacher = read(path, "teacher", seed)
        events = json.loads((path / f"teacher-{seed}" / "result.json").read_text())
        close = events["first_close"]
        for mode in colors:
            trace = read(path, mode, seed)
            n = min(len(trace), len(teacher))
            ts = np.arange(n)
            actions = np.array([r["applied"] for r in trace[:n]])
            axes[0, col].step(
                ts,
                actions[:, 6],
                where="post",
                label=mode,
                color=colors[mode],
                linestyle="--" if mode == "teacher" else "-",
                alpha=0.85,
            )
            dots = []
            bins = []
            for t in range(0, n - 5, 6):
                a = actions[t : t + 6, :6].flatten()
                b = np.array([v["applied"][:6] for v in teacher[t : t + 6]]).flatten()
                norm = np.linalg.norm(b)
                if norm < 0.005:
                    continue
                denom = np.linalg.norm(a) * norm
                dots.append(float(a @ b / denom) if denom > 1e-10 else 0.0)
                bins.append(t)
            axes[1, col].plot(
                bins, dots, marker=".", markersize=4, lw=1.3, color=colors[mode]
            )
        for axis in axes[:, col]:
            axis.axvline(close, color="#777777", ls=":", lw=1)
            axis.set_xlim(0, close + 88)
            axis.spines[["right", "top"]].set_visible(False)
            axis.grid(axis="y", alpha=0.2)
        axes[0, col].set_title(
            f"{'Seen' if seed in (10004, 10006) else 'Held-out'} layout {seed}"
        )
        axes[1, col].set_xlabel("Simulation step (20 Hz)")
    axes[0, 0].set_ylabel("Commanded opening")
    axes[1, 0].set_ylabel("Joint direction cosine\nvs live teacher chunk")
    axes[0, 0].set_ylim(-0.10, 1.13)
    axes[1, 0].set_ylim(-1.15, 1.15)
    axes[0, 0].legend(frameon=False, loc="best")
    fig.suptitle("Bolt acquisition and lift under closed-loop control", fontsize=15)
    fig.text(
        0.5,
        0.01,
        "Dotted lines mark the teacher’s first close command. Direction is shown for moving six-step teacher chunks.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=[0, 0.05, 1, 0.95])
    fig.savefig(output, dpi=160)
    plt.close(fig)


def video(path, output, seed):
    from PIL import Image, ImageDraw, ImageFont

    labels = [("teacher", "Replayed teacher"), ("flux", "FLUX specialist")]
    fps = 10
    traces = {k: read(path, k, seed) for k, _ in labels}
    sources = {
        k: sorted((int(f.stem), f) for f in (path / f"{k}-{seed}").glob("*.jpg"))
        for k, _ in labels
    }
    if any(not x for x in sources.values()):
        raise ValueError("No physical review frames found")
    width, height = 960, 334
    from matplotlib import font_manager

    font_path = font_manager.findfont("DejaVu Sans")
    main = ImageFont.truetype(font_path, 18)
    small = ImageFont.truetype(font_path, 14)
    cmd = [
        os.environ.get("FFMPEG", "ffmpeg"),
        "-v",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "21",
        "-movflags",
        "+faststart",
        str(output),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for t in range(0, min(len(traces["teacher"]), len(traces["flux"])), 3):
            canvas = Image.new("RGB", (width, height), "#112029")
            draw = ImageDraw.Draw(canvas)
            for col, (k, label) in enumerate(labels):
                shown, frame = max((s, f) for s, f in sources[k] if s <= t)
                with Image.open(frame) as im:
                    canvas.paste(im.convert("RGB").resize((480, 270)), (480 * col, 34))
                draw.text(
                    (480 * col + 9, 7),
                    f"{label}  |  layout {seed}",
                    font=main,
                    fill="white",
                )
                row = traces[k][shown]
                draw.text(
                    (480 * col + 9, 311),
                    f"Step {shown:03}   ·   gripper target {row['applied'][6]:.2f}   ·   measured {row['opening']:.2f}",
                    font=small,
                    fill="white",
                )
            proc.stdin.write(canvas.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Video export failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("seed", type=int)
    a = parser.parse_args()
    plot(a.run, a.output / "grasp-and-lift.png", [10004, 10006, a.seed])
    video(a.run, a.output / "paired-divergence.mp4", a.seed)
