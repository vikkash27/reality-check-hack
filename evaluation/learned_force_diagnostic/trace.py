"""Evaluator-only instrumentation. All coordinates are MuJoCo world-frame metres."""

import json
import threading
from contextlib import contextmanager
from urllib.request import Request, urlopen

import mujoco
import numpy as np
from rc_sdk.server import PolicyServer


@contextmanager
def wrapped(policy):
    """Use the unmodified participant SDK /act handler, with loopback-only binding."""

    class LocalServer(PolicyServer):
        def server_bind(self):
            self.server_address = ("127.0.0.1", self.server_address[1])
            super().server_bind()

    server = LocalServer(0, policy)
    server.start_load()
    if not server.ready.wait(90):
        raise RuntimeError("Participant failed to load") from server.load_error
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:

        def request(obs):
            req = Request(
                f"http://127.0.0.1:{server.server_port}/act",
                json.dumps(obs).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urlopen(req, timeout=60) as response:
                body = json.load(response)
                for field in ("step", "episode_id"):
                    header = {"step": "X-RC-Step", "episode_id": "X-RC-Episode-Id"}[
                        field
                    ]
                    assert (
                        response.headers[header] == str(obs[field])
                        and body[field] == obs[field]
                    )
            return body["action"]

        yield request
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def instrument(env):
    """Observe the native safety meter at each live physics substep after its own measurement."""
    model = env.model
    gripper = env._safety.gripper_geom
    meter = env._safety.measure
    step_native = env.step
    events = []
    rows = []
    jaw_ids = [model.geom(f"gripper/{side}_pad1").id for side in ("left", "right")]

    def measure(data):
        measured = meter(data)
        for index in range(data.ncon):
            contact = data.contact[index]
            a, b = map(int, contact.geom)
            if gripper[a] == gripper[b]:
                continue
            pad, other = (a, b) if gripper[a] else (b, a)
            force = np.zeros(6)
            mujoco.mj_contactForce(model, data, index, force)
            if force[0] <= 1e-6:
                continue
            events.append(
                {
                    "t": float(data.time),
                    "gripper": model.body(int(model.geom_bodyid[pad])).name,
                    "other_body": model.body(int(model.geom_bodyid[other])).name,
                    "other_geom": model.geom(other).name,
                    "normal_n": float(force[0]),
                }
            )
        return measured

    def pose():
        midpoint = env.data.geom_xpos[jaw_ids].mean(axis=0)
        parts = {p.name: env.part_pose(p.name)[0].tolist() for p in env.task.parts}
        return {
            "jaw_xyz": midpoint.tolist(),
            "parts_xyz": parts,
            "distance_mm": {
                k: float(np.linalg.norm(midpoint - value) * 1000)
                for k, value in parts.items()
            },
        }

    def step(action):
        before = env.target.copy()
        pre = pose()
        events.clear()
        result = step_native(action)
        by_other = {}
        for event in events:
            key = event["other_geom"], event["other_body"]
            if key not in by_other:
                by_other[key] = dict(event, peak_normal_n=event["normal_n"])
            else:
                by_other[key]["peak_normal_n"] = max(
                    by_other[key]["peak_normal_n"], event["normal_n"]
                )
        rows.append(
            {
                "step": env.step_count,
                "commanded_before": before.tolist(),
                "commanded_after": env.target.tolist(),
                "wire_delta": list(action.values),
                "grip_cmd": action.gripper,
                "grip_measured": result.obs.gripper,
                "scaled": result.limits["speed_scaled"],
                "pre": pre,
                "post": pose(),
                "contacts": list(by_other.values()),
                "state_hash": env.state_hash(),
            }
        )
        return result

    env._safety.measure = measure
    env.step = step
    return rows


def row_action(row):
    return {"type": "joint_delta", "values": row[:6], "gripper": row[6]}


def summarize(rows):
    first = next(
        (dict(step=r["step"], **r["contacts"][0]) for r in rows if r["contacts"]), None
    )
    first_closure = next(
        (
            dict(step=r["step"], command=r["grip_cmd"], **r["pre"])
            for r in rows
            if r["grip_cmd"] < 0.5
        ),
        None,
    )
    first_measured = next(
        (
            dict(step=r["step"], measured=r["grip_measured"], **r["post"])
            for r in rows
            if r["grip_measured"] < 0.5
        ),
        None,
    )
    return {
        "first_gripper_contact": first,
        "first_close_command": first_closure,
        "first_measured_close": first_measured,
    }
