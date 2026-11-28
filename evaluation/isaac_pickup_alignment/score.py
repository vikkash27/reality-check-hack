"""Replay RGB-only policies first, then join predictions to private calibrated labels."""

import argparse
import base64
import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

ROLES = ("wrist", "left", "right")
DOMAINS = ("native", "warm_wood", "warm_slate", "cool_wood", "cool_slate")
HERE = Path(__file__).resolve().parent


def project(point, camera):
    x, y, z = (np.asarray(point) - camera["position"]) @ np.asarray(camera["rotation"])
    f = 180 / np.tan(np.deg2rad(camera["fovy"] / 2))
    return np.array([319.5 - f * x / z, 179.5 + f * y / z])


def jpeg(frame):
    buffer = io.BytesIO()
    Image.fromarray(frame).save(
        buffer,
        format="JPEG",
        quality=90,
        subsampling=0,
        optimize=False,
        progressive=False,
    )
    return base64.b64encode(buffer.getvalue()).decode()


def predict(mode, packets, source, weights):
    cmd = [sys.executable, str(HERE / "infer.py"), mode, str(source), str(weights)]
    text = "".join(json.dumps(packet) + "\n" for packet in packets)
    result = subprocess.run(
        cmd, check=False, input=text, capture_output=True, text=True
    )
    if result.returncode:
        raise RuntimeError(result.stderr[-5000:])
    return [json.loads(line) for line in result.stdout.splitlines()]


def score(args):
    run = args.run
    manifest = json.loads((run / "pack/manifest.json").read_text())
    public = json.loads((run / "public.json").read_text())
    if manifest["split"] != "transfer_only" or manifest["seeds"] != list(
        range(98175000, 98175004)
    ):
        raise ValueError("Unexpected parent split")
    keys, packets = [], []
    archive = ZipFile(run / "isaac/samples.zip") if not args.native_only else None
    domains = DOMAINS if archive else DOMAINS[:1]
    if args.native_brass:
        domains = (*domains, "native_brass")
    photos = {}

    def frame(stem, domain, kind):
        if domain in ("native", "native_brass"):
            path = (
                run / f"{stem}_{domain}.png"
                if kind == "rgb"
                else run / "pack" / ("reference_" + stem + ".png")
            )
            return np.asarray(Image.open(path))
        return np.asarray(
            Image.open(io.BytesIO(archive.read(f"{stem}_{domain}_{kind}.png")))
        )

    for seed in manifest["seeds"]:
        for domain in domains:
            packet = dict(
                public[str(seed)], episode_id="episode", step=0, schema_version=3
            )
            for group, field in (("current", "images"), ("goal", "goal")):
                packet[field] = {}
                for role in ROLES:
                    stem = f"{seed}_{group}_{role}"
                    pixels = frame(stem, domain, "rgb")
                    photos[stem, domain] = pixels
                    packet[field][role] = jpeg(pixels)
            keys.append((seed, domain))
            packets.append(packet)
    predictions = predict("detector", packets, args.source, args.weights)
    # Diagnostic hybrids restore exactly one public role, current and goal together.
    # All other pixels and all proprioception stay fixed at this parent's pose.
    hybrids = []
    hybrid_keys = []
    by_key = dict(zip(keys, packets, strict=True))
    if args.view_swaps:
        for (seed, domain), packet in by_key.items():
            if domain == "native":
                continue
            for role in ROLES:
                mixed = packet.copy()
                for field in ("images", "goal"):
                    mixed[field] = {
                        **packet[field],
                        role: by_key[seed, "native"][field][role],
                    }
                hybrid_keys.append((seed, domain, role))
                hybrids.append(mixed)
    hybrid_results = (
        predict("detector", hybrids, args.source, args.weights) if hybrids else []
    )
    swaps = dict(zip(hybrid_keys, hybrid_results, strict=True))
    act_keys = [i for i, (seed, _) in enumerate(keys) if seed % 2 == 0]
    act = {}
    if args.act_package:
        batch = [packets[i] for i in act_keys]
        results = predict(
            "act", batch, args.act_package / "source", args.act_package / "weights"
        )
        act = dict(zip((keys[i] for i in act_keys), results, strict=True))
    cases = {case["seed"]: case for case in manifest["cases"]}
    rows = []
    for (seed, domain), det, packet in zip(keys, predictions, packets, strict=True):
        case = cases[seed]
        pose = case["poses"]["current"]
        xyz = np.asarray(pose["xyz"])
        xy = det["target_xy_m"]
        idx = manifest["classes"].index(case["target"])
        det["aim_to_body_xy_mm"] = (
            float(np.linalg.norm(xyz[:2] - xy) * 1000) if xy is not None else None
        )
        row = {
            "seed": seed,
            "domain": domain,
            "object": case["target"],
            "prediction": det,
            "views": {},
            "rgb_packet_sha256": hashlib.sha256(
                json.dumps(packet, sort_keys=True).encode()
            ).hexdigest(),
        }
        if args.view_swaps and domain != "native":
            row["native_role_restored"] = {}
            for role in ROLES:
                result = swaps[seed, domain, role]
                target = result["target_xy_m"]
                row["native_role_restored"][role] = {
                    "stage": result["stage"],
                    "aim_to_body_xy_mm": None
                    if target is None
                    else float(1000 * np.linalg.norm(xyz[:2] - target)),
                }
        for group in ("current", "goal"):
            pose = case["poses"][group]
            for role, cam in pose["cameras"].items():
                stem = f"{seed}_{group}_{role}"
                mask = frame(stem, domain, "class") == idx
                ref = frame(stem, "native", "class") == idx
                pixels = photos[stem, domain].astype(float)
                ref_pixels = photos[stem, "native"]
                union = int((ref | mask).sum())
                view = {
                    "visible_px": int(mask.sum()),
                    "native_visible_px": int(ref.sum()),
                    "native_iou": float((ref & mask).sum() / union) if union else None,
                    "body_origin_uv": project(pose["xyz"], cam).tolist(),
                    "rgb_mae": float(np.abs(pixels - ref_pixels).mean()),
                    "target_rgb_mae": float(
                        np.abs(pixels - ref_pixels)[ref & mask].mean()
                    )
                    if (ref & mask).any()
                    else None,
                }
                if ref.any() and mask.any():
                    view["silhouette_centroid_shift_px"] = float(
                        np.linalg.norm(
                            np.argwhere(ref).mean(axis=0)
                            - np.argwhere(mask).mean(axis=0)
                        )
                    )
                if xy is not None and group == "current":
                    # Compare aim points at the true reference height only in the scorer.
                    view["aim_reprojection_error_px"] = float(
                        np.linalg.norm(project([*xy, xyz[2]], cam) - project(xyz, cam))
                    )
                row["views"][f"{group}/{role}"] = view
        if (seed, domain) in act:
            a = act[seed, domain]
            ref = act[seed, "native"]
            similarity = {}
            for role in ROLES:
                x, y = [np.asarray(r["spatial_features"][role]) for r in (a, ref)]
                similarity[role] = float(
                    np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y))
                )
            row["act"] = {
                "feature_shape": a["shape"],
                "spatial_cosine_to_native": similarity,
                "first_action": a["first_action"],
                "max_joint_delta_difference_rad": float(
                    np.max(
                        np.abs(
                            np.subtract(a["first_action"][:6], ref["first_action"][:6])
                        )
                    )
                ),
            }
        rows.append(row)
    if archive:
        archive.close()
    result = {
        "version": 1,
        "seed_unit": "reset parent",
        "split": "transfer_only",
        "rows": rows,
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for r in rows:
        d = r["prediction"]
        print(r["seed"], r["domain"], d["stage"], d["aim_to_body_xy_mm"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "source", "weights", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--act-package", type=Path)
    p.add_argument("--view-swaps", action="store_true")
    p.add_argument("--native-brass", action="store_true")
    p.add_argument("--native-only", action="store_true")
    score(p.parse_args())
