"""Read a content-bound native practice journal from the bespoke candidate evaluator."""

import hashlib
import json
import math
from pathlib import Path

from data_pipeline.sim.seeds import check_seed
from evaluation.rerun_journal import CAMERAS, STEP_SECONDS, parse_episode, read_records

from .store import DIGEST, digest


def review_candidate(enrollment):
    location = Path(enrollment).resolve()
    spec = json.loads(location.read_bytes())
    if (
        spec["schema"] != "bespoke-native-practice/v1"
        or spec["scope"] != "team_practice"
        or spec["split"] not in {"train", "dev"}
        or spec["initialisation"] != "from_scratch"
        or spec["policy"] != "end_to_end_bespoke"
        or spec.get("privileged_policy_inputs") is not False
    ):
        raise ValueError(
            "Expected an enrolled from-scratch candidate on team practice only"
        )
    for key in (
        "journal_sha256",
        "checkpoint_sha256",
        "initial_checkpoint_sha256",
        "reset_sha256",
    ):
        if not DIGEST.fullmatch(spec[key]):
            raise ValueError(f"Invalid {key}")
    check_seed(spec["seed"])
    path = location.parent / spec["journal"]
    if path.resolve() != path or not path.is_relative_to(location.parent):
        raise ValueError("Journal must be local to its enrollment")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != spec["journal_sha256"]:
            raise ValueError("Candidate journal checksum mismatch")
    records = read_records(path)
    if (
        not records
        or records[0].get("protocol") != "native_in_process"
        or records[0].get("type") != "episode_start"
        or records[-1].get("type") != "episode_end"
        or sum(r.get("type") == "episode_start" for r in records) != 1
        or sum(r.get("type") == "episode_end" for r in records) != 1
    ):
        raise ValueError("Expected one completed native practice journal")
    ep = parse_episode(path)
    if ep.seed != spec["seed"] or ep.task_id != spec["family"]:
        raise ValueError("Journal and enrolled parent differ")
    outcome, score = ep.end.get("success"), ep.end.get("score")
    if (
        type(outcome) is not bool
        or type(score) not in (float, int)
        or not math.isfinite(score)
    ):
        raise ValueError("Missing native terminal outcome")
    actions = [
        {"step": r["step"], "action": r["action"], "applied_count": r.get("applied")}
        for r in records
        if r.get("type") == "step"
    ]
    observations = [
        {
            "step": step,
            "simulation_time_s": step * STEP_SECONDS,
            "current_sha256": {
                role: hashlib.sha256(data).hexdigest()
                for role, data in frame.images.items()
            },
            "measured_state": frame.proprio,
        }
        for step, frame in sorted(ep.frames.items())
        if frame.images
    ]
    complete_views = (
        set(ep.goal) == set(CAMERAS)
        and observations
        and bool(ep.instruction)
        and all(
            set(x["current_sha256"]) == set(CAMERAS) and x["measured_state"]
            for x in observations
        )
    )
    gate = (
        "critic_recovery"
        if not outcome and complete_views and actions
        else "manual_review"
    )
    return [
        {
            "episode_hash": spec["journal_sha256"],
            "action_hash": digest(actions) if actions else None,
            "action_hash_encoding": "issued_policy_chunks_with_native_applied_counts",
            "applied_joint_target_increments": None,
            "source_role": "bespoke_candidate",
            "source_privilege": "participant observations; native terminal scorer",
            "source_policy": {
                k: spec[k]
                for k in (
                    "policy",
                    "checkpoint_sha256",
                    "initial_checkpoint_sha256",
                    "initialisation",
                )
            },
            "source_pointer": str(path),
            "split": spec["split"],
            "family": ep.task_id,
            "reset_hash": spec["reset_sha256"],
            "seed": ep.seed,
            "success": outcome,
            "score": score,
            "stage": "completed" if outcome else "unknown",
            "gate": gate,
            "reasons": [
                "candidate_issued_commands_are_not_replay_verified_teacher_actions"
            ],
            "fit_imitation": False,
            "fit_critic": gate == "critic_recovery" and spec["split"] == "train",
            "instruction": ep.instruction or None,
            "observations": observations,
            "goals": {r: hashlib.sha256(b).hexdigest() for r, b in ep.goal.items()},
            "review_method": "automatic_native_record_review",
            "peer_reviewed": False,
            "evidence": {
                "native_success": {
                    "value": outcome,
                    "provenance": "measured",
                    "confidence": "high",
                    "source": "episode_end.success",
                },
                **{
                    key: {
                        "value": None,
                        "provenance": "unknown",
                        "confidence": "unknown",
                        "source": None,
                    }
                    for key in (
                        "first_contacted_body",
                        "pre_close_error",
                        "verified_lift",
                        "slip",
                        "release",
                        "settled_placement",
                        "unintended_disturbance",
                        "force_stop",
                    )
                },
            },
        }
    ]
