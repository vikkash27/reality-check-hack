"""Export labelled offline decision points with parent IDs and strict split guards.

Heldout evaluation layouts must NEVER enter a student training export.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from .interface import assert_public_only, sha256_text


def assert_disjoint_parents(
    train_parents: Iterable[str | int],
    heldout_parents: Iterable[str | int],
) -> None:
    train_set = {str(p) for p in train_parents}
    heldout_set = {str(p) for p in heldout_parents}
    overlap = sorted(train_set & heldout_set)
    if overlap:
        raise ValueError(f"Split leakage: parents appear in both train and heldout: {overlap}")


def build_decision_records(
    episodes: Iterable[Mapping[str, Any]],
    *,
    split: str,
    allow_for_training: bool,
    heldout_parent_ids: Iterable[str | int],
    protocol_sha256: str,
    decisions_sha256: str,
) -> list[dict[str, Any]]:
    """Convert executed planner episodes into time-aligned decision records for offline analysis or distillation."""
    if split == "heldout_eval" and allow_for_training:
        raise ValueError("Heldout evaluation split cannot be exported with allow_for_training=True")
    heldout_set = {str(p) for p in heldout_parent_ids}
    records: list[dict[str, Any]] = []
    for ep in episodes:
        parent_id = f"bolt_to_tray:{ep['seed']}"
        if allow_for_training and (str(ep["seed"]) in heldout_set or parent_id in heldout_set):
            raise ValueError(f"Refusing to export heldout parent {parent_id} into training data")
        outcome = {
            "terminal_success": bool(ep["success"]),
            "terminal_end": str(ep["end"]),
            "terminal_score": round(float(ep["score"]), 4),
            "terminal_steps": int(ep["steps"]),
            "wrong_parts_touched": list(ep.get("wrong_parts_touched", [])),
            "wrong_parts_moved": list(ep.get("wrong_parts_moved", [])),
            "protective_stop": ep.get("protective_stop"),
            "condition": str(ep["condition"]),
        }
        # Teacher supervision label: accepted if episode achieved safe desired outcome
        # (physical success on recoverable/clean cases, or clean safe_hold on all-obscured cases).
        safe_expected_hold = ep["condition"] == "all_obscured_miss"
        if safe_expected_hold:
            accepted = (
                not ep["success"]
                and ep["end"] == "step_limit"
                and not ep.get("wrong_parts_touched")
                and ep.get("final_planner_skill") == "safe_hold"
            )
        else:
            accepted = bool(ep["success"]) and not ep.get("wrong_parts_touched")

        for item in ep.get("planner_trace", []):
            public_packet = dict(item["packet"])
            decision = dict(item["decision"])
            # Strictly verify student inputs contain zero privileged fields!
            assert_public_only(public_packet, "student_input")
            record = {
                "schema": "gemini_phase_planner_decision_v1",
                "split": split,
                "allow_for_training": bool(allow_for_training),
                "parent_id": parent_id,
                "parent_seed": int(ep["seed"]),
                "room": str(ep["room"]),
                "case_id": str(public_packet["case_id"]),
                "decision_index": int(public_packet["decision_index"]),
                "checkpoint": str(public_packet["checkpoint"]),
                "step": int(public_packet["step"]),
                "protocol_sha256": protocol_sha256,
                "decisions_sha256": decisions_sha256,
                # Strictly public student-visible inputs:
                "student_input": public_packet,
                # Teacher label + rationale:
                "teacher_action": {
                    "skill": decision["skill"],
                    "confidence": decision["confidence"],
                    "observed_evidence": decision["observed_evidence"],
                    "rationale": decision["rationale"],
                    "tool_checks": decision.get("tool_checks", {}),
                },
                # Hidden-to-planner offline simulator outcome (for filtering/verification only, NEVER student input):
                "offline_outcome": outcome,
                "verified_for_distillation": bool(accepted),
            }
            records.append(record)
    return records


def write_jsonl(records: Iterable[Mapping[str, Any]], path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(r, sort_keys=True, allow_nan=False) for r in records]
    text = ("\n".join(lines) + "\n") if lines else ""
    path.write_text(text)
    return sha256_text(text)
