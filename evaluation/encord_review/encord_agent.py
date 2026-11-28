"""Import bounded, provenance-tracked visual proposals through an Encord Agent stage.

Validate locally by default. --apply uses the Encord Agents standard SSH-key
configuration and drains at most the four explicitly enrolled development clips.
"""

import argparse
import hashlib
import json
from pathlib import Path
from uuid import UUID, uuid5

CLIP_IDS = {"R-4f2a", "R-8c91", "R-1d6e", "R-7b30"}
PROJECT_ID = "56cf9a2a-b5a3-4bd9-8b4f-f2a4b57db541"
NAMESPACE = UUID("b49dc991-363f-4623-97dd-37b36e4b6f4c")
EVENTS = {
    "initial_pose_flat": "Initial pose flat",
    "initial_pose_on_edge": "Initial pose on edge",
    "contact": "Visible gripper contact",
    "acquired": "Acquired",
    "lifted": "Lifted",
    "released": "Released",
    "seated": "Resting in pocket",
    "rim_rest": "Resting on pocket rim",
    "outside_pocket": "Resting outside pocket",
    "indeterminate": "Indeterminate",
}
FAILURES = {
    "none_observed": "None observed",
    "premature_close": "Premature close",
    "missed_grasp": "Missed grasp",
    "wrong_object": "Wrong object",
    "slip": "Slip or drop",
    "orientation": "Orientation mismatch",
    "rim_landing": "Rim landing",
    "outside_pocket": "Placement outside pocket",
    "unresolved": "Unable to determine",
}
VISIBILITY = {
    "visible": "Visible",
    "contradicted": "Contradicted",
    "occluded": "Occluded",
    "uncertain": "Uncertain",
}
CONFIDENCE = {"high": "High", "medium": "Medium", "low": "Low"}
CAMERAS = {"wrist": "Wrist", "left": "Left", "right": "Right"}


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def load_inputs(predictions_path, enrollment_path, media_root):
    predictions = json.loads(predictions_path.read_text())
    enrollment = json.loads(enrollment_path.read_text())
    if predictions["schema_version"] != 1 or not predictions["model_id"]:
        raise ValueError("Expected schema_version 1 and an explicit model_id")
    if enrollment["project_id"] != PROJECT_ID:
        raise ValueError("Enrollment targets a different project")
    clips = predictions["clips"]
    if len(clips) != 4 or {c["clip_id"] for c in clips} != CLIP_IDS:
        raise ValueError("Exactly the four approved development clip IDs are required")
    enrolled = enrollment["clips"]
    if len(enrolled) != 4 or {c["clip_id"] for c in enrolled} != CLIP_IDS:
        raise ValueError("Enrollment must contain exactly four approved clips")
    by_id = {c["clip_id"]: c for c in enrolled}
    if len({c["data_hash"] for c in enrolled}) != 4:
        raise ValueError("Each enrolled clip requires a distinct data_hash")
    for clip in clips:
        approved = by_id[clip["clip_id"]]
        UUID(approved["data_hash"])
        media = media_root / (clip["clip_id"] + ".mp4")
        with media.open("rb") as source:
            actual_sha = hashlib.file_digest(source, "sha256").hexdigest()
        if actual_sha != clip["sha256"] or actual_sha != approved["sha256"]:
            raise ValueError("Clip SHA-256 differs from enrollment or local media")
        if type(clip["frame_count"]) is not int or clip["frame_count"] <= 0:
            raise ValueError("frame_count must be a positive integer")
        if not clip["events"]:
            raise ValueError("Every clip needs at least an uncertain observation")
        for event in clip["events"]:
            start, end = event["start_frame"], event["end_frame"]
            if (
                type(start) is not int
                or type(end) is not int
                or not 0 <= start <= end < clip["frame_count"]
            ):
                raise ValueError("Frame intervals must be valid")
            if event["event"] not in EVENTS or event["first_failure"] not in FAILURES:
                raise ValueError("Unknown event or failure")
            if (
                event["assessment"] not in VISIBILITY
                or event["confidence"] not in CONFIDENCE
            ):
                raise ValueError("Unknown assessment or confidence")
            if not isinstance(event["note"], str) or not event["note"].strip():
                raise ValueError("An evidence note is required")
            if not set(event["camera_roles"]) <= set(CAMERAS):
                raise ValueError("Unknown camera role")
        clip["data_hash"] = approved["data_hash"]
    return predictions, enrollment


def build_instances(ontology, clip, model_id):
    from encord.objects import ClassificationInstance

    classes = {c.title: c for c in ontology.classifications}
    result = []
    provenance = digest({"clip": clip, "model_id": model_id})
    # Endpoints are review markers, not claims of exact event onset. Overlapping
    # inferred windows remain intact in the note. Shared endpoints use the last
    # proposal's event and carry the conservative evidence/confidence of the group.
    groups = {}
    for proposal in clip["events"]:
        groups.setdefault(proposal["end_frame"], []).append(proposal)
    for index, (frame, proposals) in enumerate(sorted(groups.items())):
        event = dict(proposals[-1])
        event["confidence"] = min(
            (p["confidence"] for p in proposals), key=["low", "medium", "high"].index
        )
        event["assessment"] = min(
            (p["assessment"] for p in proposals),
            key=["occluded", "uncertain", "contradicted", "visible"].index,
        )
        event["camera_roles"] = sorted(
            {c for p in proposals for c in p["camera_roles"]}
        )
        note = json.dumps(
            {
                "origin": "automated_visual_proposal",
                "model_id": model_id,
                "clip_id": clip["clip_id"],
                "sha256": clip["sha256"],
                "prediction_sha256": provenance,
                "review_marker_frame": frame,
                "primary_event_selection": "last_proposal_at_endpoint",
                "proposals": proposals,
            },
            sort_keys=True,
        )
        values = {
            "Observed event": EVENTS[event["event"]],
            "First observable failure": FAILURES[event["first_failure"]],
            "Evidence visibility": VISIBILITY[event["assessment"]],
            "Camera evidence": [CAMERAS[c] for c in event["camera_roles"]],
            "Confidence": CONFIDENCE[event["confidence"]],
            "Observation note": note,
        }
        for name, value in values.items():
            classification = classes["Frame · " + name]
            attribute = classification.attributes[0]
            identity = str(uuid5(NAMESPACE, f"{provenance}:{index}:{name}"))
            instance = ClassificationInstance(
                classification, classification_hash=identity
            )
            if name == "Observation note":
                answer = value
            elif isinstance(value, list):
                answer = [attribute.get_child_by_title(v) for v in value]
            else:
                answer = attribute.get_child_by_title(value)
            instance.set_answer(answer, attribute=attribute)
            for static_answer in instance.get_all_static_answers():
                static_answer.is_manual_annotation = False
            instance.manual_annotation = False
            instance.set_for_frames(
                frame,
                manual_annotation=False,
                confidence={"high": 0.9, "medium": 0.6, "low": 0.3}[
                    event["confidence"]
                ],
            )
            result.append(instance)
    return result


def signature(instance):
    answer = instance.get_answer()
    if isinstance(answer, str):
        value = answer
    elif hasattr(answer, "label"):
        value = answer.label
    else:
        value = sorted(option.label for option in answer)
    return instance.feature_hash, instance.range_list, value, instance.manual_annotation


def add_predictions(label_row, ontology, clip, model_id, repair_origin=False):
    """Permit an empty row or an exact retry of this same automatic proposal."""
    if label_row.number_of_frames != clip["frame_count"]:
        raise ValueError("Remote video frame count differs from the inference source")
    expected = build_instances(ontology, clip, model_id)
    existing = {
        c.classification_hash: c for c in label_row.get_classification_instances()
    }
    wanted = {c.classification_hash: c for c in expected}
    if label_row.get_object_instances() or set(existing) - set(wanted):
        raise ValueError("Existing labels require human review before automatic import")
    for key, instance in existing.items():
        if signature(instance) != signature(wanted[key]):
            if (
                not repair_origin
                or signature(instance)[:3] != signature(wanted[key])[:3]
            ):
                raise ValueError("Existing proposal was edited; refusing to overwrite")
            if any(annotation.reviews for annotation in instance.get_annotations()):
                raise ValueError("Reviewed labels cannot have their origin repaired")
            # Explicit recovery for this import's deterministic IDs and identical
            # content, while the task remains in its Agent stage.
            instance.manual_annotation = False
            for annotation in instance.get_annotations():
                annotation.manual_annotation = False
            for answer in instance.get_all_static_answers():
                answer.is_manual_annotation = False
    for key, instance in wanted.items():
        if key not in existing:
            label_row.add_classification_instance(instance)
    return len(wanted)


def run(predictions, enrollment, repair_origin=False):
    from encord.objects import LabelRowV2
    from encord.project import Project
    from encord.workflow import AgentStage, ReviewStage
    from encord.workflow.stages.agent import AgentTask
    from encord_agents.tasks import Runner

    by_hash = {c["data_hash"]: c for c in predictions["clips"]}
    stage_id, review_id = enrollment["agent_stage_id"], enrollment["review_stage_id"]
    pathway_id = enrollment["review_pathway_id"]

    def validate_workflow(runner):
        workflow = runner.project.workflow
        agent = workflow.get_stage(uuid=stage_id, type_=AgentStage)
        review = workflow.get_stage(uuid=review_id, type_=ReviewStage)
        if not any(
            str(p.uuid) == pathway_id and p.destination_uuid == review.uuid
            for p in agent.pathways
        ):
            raise ValueError(
                "Configured pathway must lead to the enrolled human Review stage"
            )

    runner = Runner(project_hash=PROJECT_ID, pre_execution_callback=validate_workflow)

    # Imports remain at runtime so validation can run without SDK dependencies.
    def annotate(task: AgentTask, lr: LabelRowV2, project: Project):
        clip = by_hash.get(str(task.data_hash))
        if clip is None:
            return None
        if (
            Path(task.data_title).stem != clip["clip_id"]
            or str(lr.data_hash) != clip["data_hash"]
        ):
            raise ValueError("Encord task identity differs from enrollment")
        add_predictions(
            lr,
            project.ontology_structure,
            clip,
            predictions["model_id"],
            repair_origin=repair_origin,
        )
        lr.save(validate_before_saving=True)
        # Re-read persisted annotations before allowing the task to reach Review.
        check = next(iter(project.list_label_rows_v2(data_hashes=[clip["data_hash"]])))
        check.initialise_labels()
        saved = {
            c.classification_hash: signature(c)
            for c in check.get_classification_instances()
        }
        expected = {
            c.classification_hash: signature(c)
            for c in lr.get_classification_instances()
        }
        if saved != expected or check.get_object_instances():
            raise ValueError("Remote saved labels did not match")
        return UUID(pathway_id)

    runner.stage(stage_id)(annotate)
    runner.run_stage(stage_id, max_tasks=4, task_batch_size=4, num_retries=0)
    # Runner logs per-task exceptions rather than propagating them. Verify the
    # actual destination for every enrolled data unit before reporting success.
    review = runner.project.workflow.get_stage(uuid=review_id, type_=ReviewStage)
    reviewed = {
        str(task.data_hash) for task in review.get_tasks(data_hash=list(by_hash))
    }
    missing = set(by_hash) - reviewed
    if missing:
        raise RuntimeError(f"{len(missing)} enrolled clips did not reach human Review")
    return {"review_clips": len(reviewed), "status": "pending_human_review"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--enrollment", type=Path, required=True)
    parser.add_argument("--media-root", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument(
        "--repair-origin",
        action="store_true",
        help="Repair only origin flags on exact prior proposals still in Agent",
    )
    args = parser.parse_args()
    predictions, enrollment = load_inputs(
        args.predictions, args.enrollment, args.media_root
    )
    result = {"validated_clips": len(predictions["clips"]), "applied": False}
    if args.apply:
        result.update(run(predictions, enrollment, repair_origin=args.repair_origin))
        result["applied"] = True
    print(json.dumps(result))


if __name__ == "__main__":
    main()
