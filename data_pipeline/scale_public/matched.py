"""Training-only counterfactuals. The intervention labels stay outside the student observation."""

import argparse
import base64
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import cv2
import numpy as np

from .decisions import decisions
from .episode import RETRY, retry_teacher, runtime
from .protocol import FAMILIES, case

MECHANISM = "6205106368104bb12b98944781690b1ca6757dcd:training/grasp_outcome/rollout.py"


def panel():
    for n in range(12):
        for i, f in enumerate(FAMILIES):
            item = case(f, n)
            seed = (
                35100000
                + 5000 * i
                + 2 * n
                + int(f == "washer" or (f == "fixture" and n % 2))
            )
            parent = f"decision/{item['task']}:{seed}"
            item.update(seed=seed, parent=parent, scene_group=parent, dx_m=0.0)
            condition = ("miss", "covered_miss", "transport_slip", "release_bias")[
                n % 4
            ]
            yield item, condition


class Intervention:
    def __init__(self, policy, eng, case, condition, alternate):
        self.policy, self.eng, self.case = policy, eng, case
        self.condition, self.alternate = condition, alternate
        self.stage = "detect"
        self.attempts = 0
        self.lift_step = None
        self.slip_start = None
        self.biased = False
        self.branch = None
        self.covered = []
        self.planned = []
        self.changed = []
        ok, jpg = cv2.imencode(".jpg", np.full((360, 640, 3), 82, np.uint8))
        if not ok:
            raise ValueError("Unable to encode coverage intervention")
        self.blank = base64.b64encode(jpg).decode()

    def encode_obs(self, *args):
        packet = self.eng.schema.encode_obs(*args)
        if (
            self.condition == "covered_miss"
            and self.attempts == 1
            and self.stage == "lift"
        ):
            packet["images"] = dict(packet["images"], right=self.blank)
            self.covered.append(packet["step"])
        return packet

    def diagnostics(self):
        return self.policy.diagnostics()

    def act(self, obs):
        previous = self.stage
        command = self.policy.act(obs)
        self.stage = self.diagnostics().get("stage", "unknown").split("/")[-1]
        if previous != self.stage and self.stage == "close":
            self.attempts += 1
        t = obs["step"]
        if self.attempts == 1 and self.stage == "lift" and self.lift_step is None:
            self.lift_step = t
        if (
            self.attempts
            and self.stage in ("transfer", "carry_out", "orient")
            and self.slip_start is None
        ):
            self.slip_start = t
        # The source-verification branch is defined on the tray executors.
        if (
            self.alternate
            and self.branch is None
            and previous == "lift"
            and self.stage in ("retry", "transfer")
        ):
            active = self.policy.original.baseline.executor.active
            choice = "retry" if self.stage == "transfer" else "transfer"
            self.branch = {"step": t, "teacher": self.stage, "alternative": choice}
            active.stage = choice
            self.stage = choice
        actions = []
        for k, action in enumerate(self.eng.schema.parse_action(command)):
            row = np.r_[action.values, action.gripper]
            self.planned.append(row.copy())
            tick = t + k
            if (
                self.condition.endswith("miss")
                and self.attempts == 1
                and (
                    self.stage == "close"
                    or (self.stage == "lift" and tick < self.lift_step + 12)
                )
            ):
                row[6] = 1.0
            if (
                self.condition == "transport_slip"
                and self.slip_start is not None
                and 0 <= tick - self.slip_start < 14
            ):
                row[6] = 1.0
            if (
                self.condition == "release_bias"
                and not self.biased
                and self.stage in ("release", "open", "lower", "insert")
            ):
                row[0] = np.clip(
                    row[0] + (0.04 if self.case["ordinal"] % 8 < 4 else -0.04),
                    -0.05,
                    0.05,
                )
                self.biased = True
            self.changed.append(bool(np.any(row != self.planned[-1])))
            actions.append(
                {
                    "type": "joint_delta",
                    "values": row[:6].tolist(),
                    "gripper": float(row[6]),
                }
            )
        return {"type": "action_chunk", "actions": actions}


def run_pair(plan, root):
    item, condition = plan
    mod, eng, base = runtime()
    arms = [("clean", "clean", False), ("disturbed", condition, False)]
    if item["family"] != "fixture" and condition.endswith("miss"):
        arms.append(("alternate", condition, True))
    resets = set()
    for arm, disturbance, alt in arms:
        key = f"match-{item['seed']}-{arm}"
        ledger = root / "matched" / (key + ".json")
        if ledger.exists():
            resets.add(json.loads(ledger.read_text())["initial_hash"])
            continue
        policy = retry_teacher()() if item["family"] != "fixture" else base()
        policy.load()
        observer = Intervention(policy, eng, item, disturbance, alt)
        schema = SimpleNamespace(
            encode_obs=observer.encode_obs, parse_action=eng.schema.parse_action
        )
        with TemporaryDirectory(dir=root / "staging") as tmp:
            folder = Path(tmp)
            env = mod.make_env(eng, item)
            try:
                meta = mod.record(
                    SimpleNamespace(schema=schema), observer, env, item, folder
                )
                meta["decoys_clear"] = bool(env.last_eval.decoys_clear)
                meta["terminal_positions"] = {
                    part.name: env.part_pose(part.name)[0].tolist()
                    for part in env.task.parts
                }
                if item["family"] != "fixture":
                    target = env.task.goals[0].part
                    tray = env.seats["tray"]
                    meta["terminal_center_to_nearest_inner_edge_m"] = float(
                        min(
                            np.array(tray.half)
                            - abs(tray.local(env.part_pose(target)[0]))
                        )
                    )
            finally:
                env.close()
            replay = mod.make_env(eng, item)
            try:
                journal = mod.verify(eng, replay, item, folder, meta)
            finally:
                replay.close()
            steps = meta["steps"]
            intervention = {
                "arm": arm,
                "condition": disturbance,
                "override": observer.branch,
                "covered_frames": observer.covered,
                "affected_ticks": np.flatnonzero(observer.changed[:steps]).tolist(),
                "source": MECHANISM,
            }
            np.savez_compressed(
                folder / "intervention.npz",
                planned=observer.planned[:steps],
                changed=observer.changed[:steps],
            )
            meta.update(
                intervention=intervention,
                replayed=True,
                teacher=RETRY if item["family"] != "fixture" else mod.TEACHER,
                applied_sha256=hashlib.sha256(journal["action"].tobytes()).hexdigest(),
            )
            decisions(folder, meta, root / "events" / (key + ".tar"))
            mod.write(ledger, meta)
            resets.add(meta["initial_hash"])
            print(
                key,
                disturbance,
                meta["success"],
                len(intervention["affected_ticks"]),
                flush=True,
            )
    if len(resets) != 1:
        raise ValueError("Matched arms did not start on the same reset")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    from .protocol import require_active

    require_active(a.root)
    (a.root / "matched").mkdir(exist_ok=True)
    with ProcessPoolExecutor(1) as pool:
        list(pool.map(partial(run_pair, root=a.root), panel()))
