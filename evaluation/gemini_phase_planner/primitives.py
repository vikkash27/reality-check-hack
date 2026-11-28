"""Small fixed geometric primitive library with observation-only phase-planner hook.

Wraps the frozen 7dc723c tabletop tray executors (BoltTransport / WasherTray)
without changing their grasp/release kinematics, and exposes a fixed skill set:
  - continue: execute pickup (at pre_grasp) or proceed to transfer/place
  - reobserve: move arm to an unobstructed overhead vantage keeping gripper state,
               settle, and emit a fresh 3-view blind observation packet
  - retry: open gripper, retreat to approach height, re-refine on wrist RGB, re-grasp
  - safe_hold: hold current joint target and gripper safely with zero increment
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from bolt_transport.controller import BoltTransport
from challenger import JOINT_LIMITS, chunk
from kinematics import TABLE_Z, servo
from transfer_dispatch.policy import TransferDispatchPolicy
from washer import WasherTray

from evaluation.gemini_phase_planner.interface import (
    DecisionStore,
    ObservationPacket,
    PlannerDecision,
    allowed_skills_for,
)
from evaluation.gemini_phase_planner.perception import save_blind_packet

REOBSERVE_Z_ABOVE_TABLE = 0.34
REOBSERVE_OFFSET_XY = np.array([-0.08, -0.04], dtype=float)
REOBSERVE_XY_LO = np.array([0.44, -0.44], dtype=float)
REOBSERVE_XY_HI = np.array([0.86, -0.06], dtype=float)
REOBSERVE_MAX_INCREMENT_RAD = 0.024
REOBSERVE_NEAR_M = 0.012
REOBSERVE_TIMEOUT_STEPS = 48
MAX_PLANNER_RETRIES = 1
MAX_PLANNER_REOBSERVES = 1


def compute_reobserve_vantage(target_xy: np.ndarray) -> np.ndarray:
    """Compute a safe, collision-free overhead observation vantage near the source."""
    xy = np.clip(np.asarray(target_xy, dtype=float) + REOBSERVE_OFFSET_XY, REOBSERVE_XY_LO, REOBSERVE_XY_HI)
    return np.r_[xy, TABLE_Z + REOBSERVE_Z_ABOVE_TABLE]


class PhasePlannedMixin:
    """Mixin adding AMP-style plan/observe/act/verify checkpoints to BoltTransport / WasherTray."""

    planner_store: DecisionStore | None = None
    planner_case_id: str = "UNSET"
    planner_packets_dir: Path | None = None
    raw_instruction: str | None = None

    def _init_planner_episode(self, obs: dict[str, Any]) -> None:
        self.start_images = dict(obs["images"])
        self.contact_z: float | None = None
        self.planner_retries = 0
        self.planner_reobserves = 0
        self.planner_trace: list[dict[str, Any]] = []
        self.pending_decision: dict[str, Any] | None = None
        self.hold_gripper = float(obs["proprio"]["gripper"])
        self.reobserve_settle = 0
        self.reobserve_vantage: np.ndarray | None = None
        self.pre_grasp_checked = False

    def _query_planner(self, checkpoint: str, obs: dict[str, Any]) -> PlannerDecision | None:
        if self.planner_store is None:
            raise RuntimeError("PhasePlannedMixin requires an explicit DecisionStore; refusing silent fallback")
        decision_index = len(self.planner_trace)
        rise = None
        if self.contact_z is not None:
            rise = float(obs["proprio"]["ee_pos"][2]) - self.contact_z
        skills = allowed_skills_for(
            checkpoint,
            retry_count=self.planner_retries,
            reobserve_count=self.planner_reobserves,
            max_retries=MAX_PLANNER_RETRIES,
            max_reobserves=MAX_PLANNER_REOBSERVES,
        )
        packet = ObservationPacket.from_wire(
            case_id=self.planner_case_id,
            decision_index=decision_index,
            checkpoint=checkpoint,
            obs=obs,
            start_images=self.start_images,
            palm_rise_m=rise,
            retry_count=self.planner_retries,
            reobserve_count=self.planner_reobserves,
            allowed_skills=skills,
            instruction_override=self.raw_instruction or obs["instruction"],
        )
        packet_dir = None
        if self.planner_packets_dir is not None:
            packet_dir = self.planner_packets_dir / f"{self.planner_case_id}_d{decision_index}"
            if not (packet_dir / "packet.json").is_file():
                save_blind_packet(
                    packet_dir,
                    packet,
                    current_images=obs["images"],
                    goal_images=obs["goal"],
                    start_images=self.start_images,
                )
        decision = self.planner_store.get(packet)
        if decision is None:
            self.pending_decision = {
                "case_id": packet.case_id,
                "decision_index": packet.decision_index,
                "checkpoint": packet.checkpoint,
                "step": packet.step,
                "packet_sha256": packet.packet_sha256,
                "allowed_skills": list(packet.allowed_skills),
                "packet_dir": str(packet_dir) if packet_dir is not None else None,
            }
            return None
        self.planner_trace.append({
            "packet": packet.to_dict(),
            "decision": decision.to_dict(),
        })
        return decision

    def _step_reobserve(self, obs: dict[str, Any]) -> dict[str, Any]:
        pose = obs["proprio"]
        measured = np.asarray(pose["ee_pos"], dtype=float)
        if self.reobserve_vantage is None:
            base_xy = self.target if self.target is not None else measured[:2]
            self.reobserve_vantage = compute_reobserve_vantage(base_xy)
        n = 6
        elapsed = obs["step"] - self.stage_step
        near = float(np.linalg.norm(self.reobserve_vantage - measured)) < REOBSERVE_NEAR_M
        if self.reobserve_settle >= 1:
            decision = self._query_planner("post_reobserve", obs)
            if decision is None:
                self.hold_gripper = 0.0
                self.stage = "planner_hold"
                return chunk(np.zeros(6), 0.0, 16)
            self._apply_post_lift_skill(decision.skill, obs["step"])
            return chunk(np.zeros(6), 0.0, n)
        if near or elapsed >= REOBSERVE_TIMEOUT_STEPS:
            self.reobserve_settle = 1
            return chunk(np.zeros(6), 0.0, n)
        delta = servo(self.command, self.reobserve_vantage, self.heading)
        increment = delta / max(n, float(np.max(np.abs(delta))) / REOBSERVE_MAX_INCREMENT_RAD)
        next_command = np.clip(self.command + n * increment, -JOINT_LIMITS, JOINT_LIMITS)
        increment = (next_command - self.command) / n
        self.command = next_command
        return chunk(increment, 0.0, n)

    def _apply_post_lift_skill(self, skill: str, step: int) -> None:
        if skill == "continue":
            self.stage = "transfer"
        elif skill == "reobserve":
            self.planner_reobserves += 1
            self.reobserve_settle = 0
            self.reobserve_vantage = None
            self.stage = "reobserve"
        elif skill == "retry":
            self.planner_retries += 1
            self.retries = 0
            self.stage = "retry"
        elif skill == "safe_hold":
            self.hold_gripper = 0.0
            self.stage = "planner_hold"
        else:
            raise ValueError(f"Unsupported post-lift skill: {skill!r}")
        self.stage_step = step

    def advance(self, obs: dict[str, Any]) -> dict[str, Any]:
        previous = self.stage
        if previous == "planner_hold":
            return chunk(np.zeros(6), self.hold_gripper, 16)
        if previous == "reobserve":
            return self._step_reobserve(obs)
        if previous == "detect" and not getattr(self, "pre_grasp_checked", False):
            self._init_planner_episode(obs)
            self.pre_grasp_checked = True
            decision = self._query_planner("pre_grasp", obs)
            if decision is None or decision.skill == "safe_hold":
                self.hold_gripper = float(obs["proprio"]["gripper"])
                self.stage = "planner_hold"
                self.stage_step = obs["step"]
                return chunk(np.zeros(6), self.hold_gripper, 16)

        result = super().advance(obs)

        if previous == "close":
            self.contact_z = float(obs["proprio"]["ee_pos"][2])
        if previous == "lift" and self.stage in {"transfer", "retry"}:
            checkpoint = "post_lift" if self.planner_retries == 0 else "post_retry_lift"
            decision = self._query_planner(checkpoint, obs)
            if decision is None:
                self.hold_gripper = 0.0
                self.stage = "planner_hold"
                self.stage_step = obs["step"]
                return result
            self._apply_post_lift_skill(decision.skill, obs["step"])
        return result


class PhasePlannedBolt(PhasePlannedMixin, BoltTransport):
    pass


class PhasePlannedWasher(PhasePlannedMixin, WasherTray):
    pass


class GeminiPhasePlannedPolicy(TransferDispatchPolicy):
    """Offline development policy wiring the observation-only planner into the frozen executor."""

    def load(self) -> None:
        super().load()
        decisions_env = os.environ.get("RC_PLANNER_DECISIONS_FILE")
        case_id = os.environ.get("RC_PLANNER_CASE_ID")
        packets_env = os.environ.get("RC_PLANNER_PACKETS_DIR")
        if not decisions_env or not case_id:
            raise RuntimeError(
                "GeminiPhasePlannedPolicy requires explicit offline development env vars "
                "RC_PLANNER_DECISIONS_FILE and RC_PLANNER_CASE_ID."
            )
        store = DecisionStore(Path(decisions_env))
        packets_dir = Path(packets_env) if packets_env else None
        tray = self.original.baseline.executor
        tray.bolt = PhasePlannedBolt()
        tray.washer = PhasePlannedWasher()
        for skill in (tray.bolt, tray.washer):
            skill.load()
            skill.planner_store = store
            skill.planner_case_id = case_id
            skill.planner_packets_dir = packets_dir
        tray.active = tray.washer

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        tray = self.original.baseline.executor
        raw_inst = obs.get("instruction")
        tray.bolt.raw_instruction = raw_inst
        tray.washer.raw_instruction = raw_inst
        return super().act(obs)

    def diagnostics(self) -> dict[str, Any]:
        diag = super().diagnostics()
        if self.goal is None and not self.original.fixture:
            active = self.original.baseline.executor.active
            if active.episode == self.episode:
                diag["planner_trace"] = list(getattr(active, "planner_trace", []))
                diag["pending_decision"] = getattr(active, "pending_decision", None)
                diag["planner_retries"] = int(getattr(active, "planner_retries", 0))
                diag["planner_reobserves"] = int(getattr(active, "planner_reobserves", 0))
        return diag
