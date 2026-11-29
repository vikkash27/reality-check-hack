"""Local process transport for public trace diagnostics with unchanged policy actions."""

import importlib
import importlib.util
import json
import math
import platform
import socket
import sys
from pathlib import Path


def value(obj, depth=0):
    if obj is None or isinstance(obj, (str, bool, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if hasattr(obj, "tolist") and getattr(obj, "size", 13) <= 12:
        return value(obj.tolist(), depth)
    if depth < 2 and isinstance(obj, (list, tuple)) and len(obj) <= 12:
        return [value(item, depth + 1) for item in obj]
    if depth < 2 and isinstance(obj, dict) and len(obj) <= 16:
        fields = (
            "xy",
            "xyz",
            "center",
            "axis",
            "pose",
            "mode",
            "shape",
            "target",
            "heading",
            "yaw",
            "source_xyz",
            "target_xyz",
            "source_class",
            "target_pose",
            "seat_name",
        )
        return {
            key: value(item, depth + 1) for key, item in obj.items() if key in fields
        }
    return None


def snapshot(obj):
    names = (
        "stage",
        "phase",
        "reason",
        "mode",
        "operation",
        "active_name",
        "fixture",
        "specialized",
        "source_xyz",
        "target_xyz",
        "target_pose",
        "source_class",
        "seat_name",
        "part_pose",
        "xy",
        "side_xy",
        "hole",
        "pocket",
        "tray",
        "place_xy",
        "target",
        "pose",
        "nut_yaw",
        "heading",
        "seat_bias",
        "bound",
        "failed",
        "done",
        "grounding_reason",
    )
    out = {"class": type(obj).__name__, "module": type(obj).__module__}
    for field in names:
        if field in getattr(obj, "__dict__", {}):
            item = value(vars(obj)[field])
            if item is not None:
                out[field] = item
    logical = vars(obj).get("assignment") if hasattr(obj, "__dict__") else None
    if logical:
        for name in (
            "source_class",
            "source_xyz",
            "target_xyz",
            "target_pose",
            "seat_name",
            "evidence",
        ):
            item = value(getattr(logical, name, None))
            if item is not None:
                out[name] = item
    return out


def main():
    spec = importlib.util.spec_from_file_location(
        "coverage_transport", Path(__file__).with_name("coverage_policy.py")
    )
    transport = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(transport)
    fd, entry_point, sdk_path = sys.argv[1:]
    root = str(Path.cwd()) + "/"
    sys.path.insert(0, str(Path.cwd()))
    if sdk_path:
        sys.path.insert(0, sdk_path)
    module, name = entry_point.split(":", 1)
    policy = getattr(importlib.import_module(module), name)()
    policy.load()
    try:
        import cv2
    except ImportError:
        pass
    else:
        cv2.setNumThreads(1)
    runtime = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "diagnostic": "public call profiler",
    }
    with socket.socket(fileno=int(fd)) as conn:
        transport.send(
            conn, {"ready": True, "runtime": runtime}, transport.RESPONSE_LIMIT
        )
        while True:
            try:
                packet = transport.receive(conn, 16 * 1024 * 1024)
            except EOFError:
                return
            calls = []
            entered = {}
            previous = sys.getprofile()

            def trace(frame, event, _result, calls=calls, entered=entered):
                if event not in ("call", "return") or frame.f_code.co_name != "act":
                    return
                file = frame.f_code.co_filename
                if not file.startswith(root):
                    return
                owner = frame.f_locals.get("self")
                if owner is None:
                    return
                if event == "call":
                    row = {
                        "implementation": file.removeprefix(root),
                        "before": snapshot(owner),
                    }
                    calls.append(row)
                    entered[id(frame)] = row
                else:
                    row = entered.pop(id(frame), None)
                    if row is not None:
                        row["after"] = snapshot(owner)

            try:
                sys.setprofile(trace)
                response = policy.act(packet)
            finally:
                sys.setprofile(previous)
            print(
                "RC_PUBLIC_DIAG "
                + json.dumps({"step": packet["step"], "calls": calls}, allow_nan=False),
                flush=True,
            )
            transport.send(conn, response, transport.RESPONSE_LIMIT)


if __name__ == "__main__":
    main()
