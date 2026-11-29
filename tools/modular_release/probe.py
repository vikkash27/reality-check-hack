"""Exercise exact ONNX bytes and the trained entrant inside the pinned policy image."""

import argparse
import hashlib
import importlib.metadata
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

VIEWS = ("wrist", "left", "right")
SHAPES = {"segment": [(1, 50, 8400), (1, 32, 160, 160)], "pose": [(1, 47, 8400)]}
WEIGHTS = Path("/weights")
SOURCE = Path("/submission")
SAMPLE = Path("/official_samples")


def digest(value):
    return hashlib.sha256(value).hexdigest()


def run_models(models, samples):
    import cv2
    import numpy as np
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    paths = {kind: WEIGHTS / relative for kind, relative in models.items()}
    sessions = {
        kind: ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        for kind, path in paths.items()
    }
    frames = {}
    for group, prefix in (("images", ""), ("goal", "goal-")):
        for role in VIEWS:
            jpeg = (samples / f"{prefix}{role}.jpg").read_bytes()
            image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            if image is None or image.shape != (360, 640, 3):
                raise ValueError(f"{group}.{role} is not a 640x360 JPEG")
            frames[f"{group}.{role}"] = (jpeg, image)

    forwards = {}
    for kind, session in sessions.items():
        inputs = session.get_inputs()
        if len(inputs) != 1 or inputs[0].shape != [1, 3, 640, 640] or inputs[0].type != "tensor(float)":
            raise ValueError(f"{kind} does not accept static NCHW RGB float32")
        forwards[kind] = {}
        for view, (jpeg, bgr) in frames.items():
            padded = cv2.copyMakeBorder(bgr, 140, 140, 0, 0, cv2.BORDER_CONSTANT, value=(114, 114, 114))
            tensor = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255
            start = time.monotonic()
            values = session.run(None, {inputs[0].name: tensor})
            elapsed = time.monotonic() - start
            if [x.shape for x in values] != SHAPES[kind] or any(
                x.dtype != np.float32 or not np.isfinite(x).all() for x in values
            ):
                raise ValueError(f"{kind} gave an unexpected or nonfinite output for {view}")
            forwards[kind][view] = {"jpeg_sha256": digest(jpeg), "seconds": elapsed}
    return forwards


def run_entrant(models, *, optical=False):
    """Observe actual ORT calls made by the candidate's unmodified entry point."""
    import numpy as np
    import onnxruntime as ort
    from rc_runtime import loader

    sys.path.append(str(SOURCE / "scripts"))
    import selftest

    selftest.SAMPLE_DIR = str(SAMPLE)

    expected = {(WEIGHTS / path).resolve(): kind for kind, path in models.items()}
    sessions = {}
    observed = {kind: [] for kind in models}
    original_init = ort.InferenceSession.__init__
    original_run = ort.InferenceSession.run

    def tracked_init(session, path_or_bytes, *args, **kwargs):
        original_init(session, path_or_bytes, *args, **kwargs)
        if isinstance(path_or_bytes, (str, Path)):
            kind = expected.get(Path(path_or_bytes).resolve())
            if kind:
                sessions[session] = kind

    def tracked_run(session, names, inputs, *args, **kwargs):
        start = time.monotonic()
        result = original_run(session, names, inputs, *args, **kwargs)
        kind = sessions.get(session)
        if kind:
            if not result or any(not np.isfinite(value).all() for value in result):
                raise ValueError(f"Entrant received empty or nonfinite output from {kind}")
            observed[kind].append(
                {
                    "seconds": time.monotonic() - start,
                    "providers": session.get_providers(),
                }
            )
        return result

    manifest = json.loads((SOURCE / "manifest.json").read_bytes())
    with (
        patch.object(ort.InferenceSession, "__init__", tracked_init),
        patch.object(ort.InferenceSession, "run", tracked_run),
    ):
        start = time.monotonic()
        policy = loader.resolve_entry(SOURCE, manifest["entry_point"], loader.load_reserved_modules(env={}))
        policy.load()
        load_seconds = time.monotonic() - start
        for calls in observed.values():
            calls.clear()
        start = time.monotonic()
        optical_calls = 0
        if optical:
            provider = policy.perception
            if (type(provider).__module__, type(provider).__name__) != (
                "modular_scripted.optical_perception",
                "OpticalPerception",
            ):
                raise ValueError("Optical entrant did not load its registered RGB provider")
            with patch.object(provider, "predict", wraps=provider.predict) as predict:
                action = policy.act(selftest.sample_observation())
                optical_calls = predict.call_count
            if not optical_calls:
                raise ValueError("Entrant did not run the optical provider on the official sample")
        else:
            action = policy.act(selftest.sample_observation())
        act_seconds = time.monotonic() - start

    if not all(observed.values()):
        raise ValueError(
            f"Entrant's real step-0 act did not run both pinned models: "
            f"{ {kind: len(calls) for kind, calls in observed.items()} }"
        )
    notes = selftest.local_check_action(action)
    if notes or len(json.dumps(action, allow_nan=False).encode()) > 2 * 1024**2:
        raise ValueError(f"Entrant action would exceed the wire limits: {notes}")
    if load_seconds + act_seconds >= 1800 or act_seconds >= 60:
        raise ValueError("Entrant exceeds startup or single-sample /act time gate")
    return {
        "load_seconds": load_seconds,
        "act_seconds": act_seconds,
        "action_type": action["type"],
        "onnx_calls": observed,
        "optical_calls": optical_calls,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", help="kind-to-relative-path JSON")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--optical", action="store_true")
    args = parser.parse_args()
    models = json.loads(args.models)
    versions = {
        name: importlib.metadata.version(name)
        for name in ("numpy", "onnxruntime-gpu", "opencv-contrib-python-headless")
    }
    report = {
        "packages": versions,
        "model_forwards_cpu": run_models(models, SAMPLE) if models else {},
    }
    if not args.pilot:
        report["entrant"] = run_entrant(models, optical=args.optical)
    print("RC_H_PROBE " + json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
