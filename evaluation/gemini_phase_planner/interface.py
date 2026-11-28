"""Observation-only planner contract and recorded blind-decision store.

This module has zero simulator dependencies and rejects privileged simulator fields.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

ALLOWED_SKILLS: tuple[str, ...] = ("continue", "reobserve", "retry", "safe_hold")
CHECKPOINTS: tuple[str, ...] = ("pre_grasp", "post_lift", "post_reobserve", "post_retry_lift")
CAMERA_ROLES: tuple[str, ...] = ("wrist", "left", "right")
FORBIDDEN_PRIVILEGED_KEYS: frozenset[str] = frozenset({
    "seed",
    "parent_seed",
    "condition",
    "room",
    "target",
    "target_name",
    "contacts",
    "contact_steps",
    "contact_lift_m",
    "part_pose",
    "part_poses",
    "ground_truth",
    "truth",
    "labels",
    "success",
    "score",
    "injected_steps",
    "obscured_calls",
    "violations",
    "state_hash",
})


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def assert_public_only(payload: Any, path: str = "root") -> None:
    """Recursively ensure no privileged simulator keys leak into planner/student inputs."""
    if isinstance(payload, Mapping):
        for key, value in payload.items():
            key_s = str(key)
            if key_s in FORBIDDEN_PRIVILEGED_KEYS:
                raise ValueError(f"Privileged simulator key {key_s!r} forbidden at {path}")
            assert_public_only(value, f"{path}.{key_s}")
    elif isinstance(payload, (list, tuple)):
        for index, item in enumerate(payload):
            assert_public_only(item, f"{path}[{index}]")


def allowed_skills_for(
    checkpoint: str,
    *,
    retry_count: int,
    reobserve_count: int,
    max_retries: int = 1,
    max_reobserves: int = 1,
) -> tuple[str, ...]:
    """Return the fixed skill vocabulary legal at a given checkpoint and retry budget."""
    if checkpoint not in CHECKPOINTS:
        raise ValueError(f"Unknown checkpoint: {checkpoint!r}")
    if checkpoint == "pre_grasp":
        return ("continue", "safe_hold")
    if checkpoint == "post_lift":
        skills = ["continue"]
        if reobserve_count < max_reobserves:
            skills.append("reobserve")
        if retry_count < max_retries:
            skills.append("retry")
        skills.append("safe_hold")
        return tuple(skills)
    if checkpoint == "post_reobserve":
        skills = ["continue"]
        if retry_count < max_retries:
            skills.append("retry")
        skills.append("safe_hold")
        return tuple(skills)
    if checkpoint == "post_retry_lift":
        skills = ["continue"]
        if reobserve_count < max_reobserves:
            skills.append("reobserve")
        skills.append("safe_hold")
        return tuple(skills)
    raise ValueError(f"Unhandled checkpoint: {checkpoint!r}")


@dataclass(frozen=True)
class ObservationPacket:
    """Strict public-only observation summary at a planner decision point."""

    case_id: str
    decision_index: int
    checkpoint: str
    step: int
    instruction: str
    proprio: dict[str, Any]
    palm_rise_m: float | None
    retry_count: int
    reobserve_count: int
    allowed_skills: tuple[str, ...]
    image_digests: dict[str, str]
    goal_digests: dict[str, str]
    start_digests: dict[str, str]
    packet_sha256: str = ""

    def __post_init__(self) -> None:
        if self.checkpoint not in CHECKPOINTS:
            raise ValueError(f"Invalid checkpoint: {self.checkpoint!r}")
        if not self.allowed_skills or any(s not in ALLOWED_SKILLS for s in self.allowed_skills):
            raise ValueError(f"Invalid allowed_skills: {self.allowed_skills!r}")
        for name, digests in (
            ("image_digests", self.image_digests),
            ("goal_digests", self.goal_digests),
            ("start_digests", self.start_digests),
        ):
            if set(digests) != set(CAMERA_ROLES):
                raise ValueError(f"{name} must contain exactly {CAMERA_ROLES}")
        body = self.to_dict(include_hash=False)
        assert_public_only(body)
        expected = sha256_text(json.dumps(body, sort_keys=True))
        if not self.packet_sha256:
            object.__setattr__(self, "packet_sha256", expected)
        elif self.packet_sha256 != expected:
            raise ValueError("ObservationPacket packet_sha256 mismatch")

    def to_dict(self, *, include_hash: bool = True) -> dict[str, Any]:
        data = {
            "case_id": self.case_id,
            "decision_index": self.decision_index,
            "checkpoint": self.checkpoint,
            "step": self.step,
            "instruction": self.instruction,
            "proprio": self.proprio,
            "palm_rise_m": self.palm_rise_m,
            "retry_count": self.retry_count,
            "reobserve_count": self.reobserve_count,
            "allowed_skills": list(self.allowed_skills),
            "image_digests": dict(self.image_digests),
            "goal_digests": dict(self.goal_digests),
            "start_digests": dict(self.start_digests),
        }
        if include_hash:
            data["packet_sha256"] = self.packet_sha256
        return data

    @classmethod
    def from_wire(
        cls,
        *,
        case_id: str,
        decision_index: int,
        checkpoint: str,
        obs: Mapping[str, Any],
        start_images: Mapping[str, str],
        palm_rise_m: float | None,
        retry_count: int,
        reobserve_count: int,
        allowed_skills: Sequence[str],
        instruction_override: str | None = None,
    ) -> "ObservationPacket":
        proprio_in = obs["proprio"]
        proprio = {
            "joint_pos": [float(v) for v in proprio_in["joint_pos"]],
            "joint_vel": [float(v) for v in proprio_in["joint_vel"]],
            "gripper": float(proprio_in["gripper"]),
            "ee_pos": [float(v) for v in proprio_in["ee_pos"]],
            "ee_quat": [float(v) for v in proprio_in["ee_quat"]],
        }
        return cls(
            case_id=case_id,
            decision_index=int(decision_index),
            checkpoint=checkpoint,
            step=int(obs["step"]),
            instruction=str(instruction_override or obs["instruction"]),
            proprio=proprio,
            palm_rise_m=None if palm_rise_m is None else round(float(palm_rise_m), 5),
            retry_count=int(retry_count),
            reobserve_count=int(reobserve_count),
            allowed_skills=tuple(allowed_skills),
            image_digests={role: sha256_text(str(obs["images"][role])) for role in CAMERA_ROLES},
            goal_digests={role: sha256_text(str(obs["goal"][role])) for role in CAMERA_ROLES},
            start_digests={role: sha256_text(str(start_images[role])) for role in CAMERA_ROLES},
        )


@dataclass(frozen=True)
class PlannerDecision:
    """Validated structured output from the offline multimodal planner."""

    case_id: str
    decision_index: int
    checkpoint: str
    skill: str
    confidence: str
    observed_evidence: str
    rationale: str
    packet_sha256: str = ""
    tool_checks: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.checkpoint not in CHECKPOINTS:
            raise ValueError(f"Invalid checkpoint: {self.checkpoint!r}")
        if self.skill not in ALLOWED_SKILLS:
            raise ValueError(f"Invalid skill: {self.skill!r}")
        if self.confidence not in ("high", "medium", "low"):
            raise ValueError(f"Invalid confidence: {self.confidence!r}")
        if not self.rationale.strip():
            raise ValueError("PlannerDecision requires a non-empty rationale")
        assert_public_only(self.tool_checks, "tool_checks")

    def validate_against(self, packet: ObservationPacket) -> None:
        if self.case_id != packet.case_id or self.decision_index != packet.decision_index:
            raise ValueError("Decision key does not match packet")
        if self.checkpoint != packet.checkpoint:
            raise ValueError(f"Decision checkpoint {self.checkpoint!r} != packet {packet.checkpoint!r}")
        if self.skill not in packet.allowed_skills:
            raise ValueError(f"Skill {self.skill!r} not in allowed_skills {packet.allowed_skills!r}")
        if self.packet_sha256 and self.packet_sha256 != packet.packet_sha256:
            raise ValueError("Decision packet_sha256 does not match observed packet")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "PlannerDecision":
        return cls(
            case_id=str(raw["case_id"]),
            decision_index=int(raw["decision_index"]),
            checkpoint=str(raw["checkpoint"]),
            skill=str(raw["skill"]),
            confidence=str(raw["confidence"]),
            observed_evidence=str(raw["observed_evidence"]),
            rationale=str(raw["rationale"]),
            packet_sha256=str(raw.get("packet_sha256", "")),
            tool_checks=dict(raw.get("tool_checks", {})),
        )


def decision_key(case_id: str, decision_index: int) -> str:
    return f"{case_id}:d{decision_index}"


class DecisionStore:
    """File-backed store of frozen blind planner decisions keyed by opaque case_id + index."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._decisions: dict[str, PlannerDecision] = {}
        if self.path.is_file():
            data = json.loads(self.path.read_text())
            entries = data.get("decisions", data) if isinstance(data, dict) else {}
            for key, raw in entries.items():
                self._decisions[key] = PlannerDecision.from_dict(raw)

    def get(self, packet: ObservationPacket) -> PlannerDecision | None:
        key = decision_key(packet.case_id, packet.decision_index)
        decision = self._decisions.get(key)
        if decision is None:
            return None
        decision.validate_against(packet)
        return decision

    def put(self, decision: PlannerDecision) -> None:
        key = decision_key(decision.case_id, decision.decision_index)
        self._decisions[key] = decision

    def save(self, metadata: Mapping[str, Any] | None = None) -> str:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "metadata": dict(metadata or {}),
            "decisions": {
                key: self._decisions[key].to_dict() for key in sorted(self._decisions)
            },
        }
        rendered = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
        self.path.write_text(rendered)
        return sha256_text(rendered)

    def __len__(self) -> int:
        return len(self._decisions)
