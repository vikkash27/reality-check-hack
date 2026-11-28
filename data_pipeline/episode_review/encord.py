"""Bind operator-enrolled practice videos to native episode summaries in Encord."""

import argparse
import itertools
import json
from pathlib import Path
from uuid import UUID, uuid5

from evaluation.encord_review.encord_agent import PROJECT_ID, signature

from .learner import file_digest, local
from .store import digest, locked, read, reconcile, validate, write

DATASET_ID = "de9c90be-d8aa-4e20-bbe0-fc569df86750"
OLD_ROWS = {
    "01a2234a-b99b-7f26-ba54-3c2cb6acbb3f",
    "01a2234a-b99a-78f1-bc14-aa20b42d163f",
    "01a2234a-b99b-7fce-a080-7306c4ec0a98",
    "01a2234a-b99b-7de3-a37c-d2f38344fe5c",
}
NAMESPACE = UUID("7dabd10b-2e19-43dd-b4d6-6b9387a3328c")
NOTE = "Frame · Observation note"
AGENT = "df178cfd-8abd-4318-a706-1130db6c2a26"
REVIEW = "8cac6636-2ef1-4bbe-848a-b5ffee158c34"
PATHWAY = "15f38de1-c042-4bcd-9eca-24460f6a47da"


def timeline(row, native_root, sidecar, note, identity, media_root):
    """One note per native phase transition; sampled pixels may predate the action."""
    import numpy as np

    ref = row["source"]
    root = local(native_root, ref["shard"])
    trajectory, episode = local(root, ref["trajectory"]), local(root, ref["episode"])
    if (
        file_digest(trajectory) != ref["trajectory_sha256"]
        or file_digest(episode) != ref["episode_sha256"]
    ):
        raise ValueError("Native phase/contact evidence changed")
    with np.load(trajectory, allow_pickle=False) as saved:
        phases = saved["phase"].tolist()
    p = read(episode)
    mapping = sidecar["mapping"]
    count = sidecar["clip"]["frame_count"]
    fps = sidecar["clip"]["fps"]
    replay = sidecar.get("replay_media")
    contact_witness = None
    if replay:
        proof = replay["attestation"]
        evidence_file = media_root / "replay.json"
        if not evidence_file.is_file():
            evidence_file = local(media_root, proof["file"])
        evidence = read(evidence_file)
        contact_witness = evidence.get("contact_witness")
        if (
            file_digest(evidence_file) != proof["sha256"]
            or evidence["episode_hash"] != row["episode_hash"]
            or evidence["action_hash"] != row["action_hash"]
            or evidence["reset_hash"] != row["reset_hash"]
            or evidence["trajectory_sha256"] != ref["trajectory_sha256"]
            or evidence["terminal_outcome_and_safety_matched"] is not True
            or evidence["matched_state_hashes"] != count
            or evidence["matched_applied_rows"] != count
        ):
            raise ValueError("Replay images do not attest to this native trajectory")
        if any(
            {camera: value["sha256"] for camera, value in m["current"].items()}
            != evidence["frame_sha256"][str(m["source_frame"])]
            for m in mapping
        ):
            raise ValueError("Replay image digest differs from native witness")
    else:
        for m in mapping:
            window = m["window"]
            if window is None and m["source_frame"] == 0:
                reset = {camera: v["sha256"] for camera, v in m["current"].items()}
                if reset == row["cameras"]["reset_views"]["current"]:
                    continue
            if window not in ref["windows"] or window["frame"] != m["source_frame"]:
                raise ValueError(
                    "Rendered source sample does not match a verified native window or reset"
                )
    if (
        not mapping
        or mapping[0]["video_start_frame"] != 0
        or mapping[-1]["video_stop_frame_exclusive"] != count
        or any(
            a["video_stop_frame_exclusive"] != b["video_start_frame"]
            for a, b in itertools.pairwise(mapping)
        )
        or len(phases) != count
        or fps <= 0
        or any(m["source_frame"] != m["video_start_frame"] for m in mapping)
    ):
        raise ValueError(
            "Sidecar does not map the native clock to the encoded frame clock"
        )
    events = {
        i: {"source": "trajectory.phase", "commanded_phase": phase}
        for i, phase in enumerate(phases)
        if i == 0 or phase != phases[i - 1]
    }
    first_pad_contact = None
    if contact_witness:
        changes = [
            dict(e, measurement="post_step_pad_contact_change")
            for e in contact_witness["events"]
        ]
        first_lift = contact_witness.get("first_bilateral_25mm_lift")
        if first_lift:
            changes.append(dict(first_lift, measurement="first_bilateral_25mm_lift"))
        for e in changes:
            step = e["post_step"]
            if type(step) is not int or not 1 <= step <= count:
                raise ValueError("Native contact measurement outside episode clock")
            if first_pad_contact is None and e.get("part_pad_counts"):
                first_pad_contact = {
                    "time_from_reset_s": step / fps,
                    "parts": sorted(e["part_pad_counts"]),
                }
            e["post_step_time_from_reset_s"] = step / fps
            events.setdefault(min(step, count - 1), {}).setdefault(
                "measured_contact_events", []
            ).append(e)
    events.setdefault(count - 1, {}).update(
        terminal_observation_after_step=count,
        terminal_time_from_reset_s=count / fps,
        pinch_contact_steps=p.get("pinch_steps"),
        first_contact_time_s=first_pad_contact["time_from_reset_s"]
        if first_pad_contact
        else None,
        release_onset_time_s=None,
        released_at_terminal=row["evidence"]["release"],
        settled_at_terminal=row["evidence"]["settled_placement"],
        contact_source="episode.pinch_steps is a count across the replay",
    )
    if first_pad_contact:
        events[count - 1]["first_recorded_pad_part_contact"] = first_pad_contact
    markers = []
    for frame, event in sorted(events.items()):
        sample = next(
            m
            for m in mapping
            if m["video_start_frame"] <= frame < m["video_stop_frame_exclusive"]
        )
        marker = {
            "schema": "reality-check/native-frame-note/v1",
            "origin": "automated_native_physics",
            "summary_classification": identity,
            "source_step": frame,
            "time_from_reset_s": frame / fps,
            "capture_step": sample["source_frame"],
            "capture_time_from_reset_s": sample["source_time_from_reset_s"],
            "camera_image_held": sample["video_start_frame"] != frame,
            "visual_visibility": "unknown",
            "evidence": event,
        }
        if frame == 0:
            marker["episode_summary"] = note
        key = identity if frame == 0 else str(uuid5(NAMESPACE, f"{identity}/{frame}"))
        markers.append({"label_id": key, "frame": frame, "note": marker})
    return markers


def bind(manifest_path, enrollment_path, media_root, source_root=None):
    manifest, enrollment = read(manifest_path), read(enrollment_path)
    if digest(manifest) != manifest_path.parent.name:
        raise ValueError("Manifest must be read from the verified batch identity")
    inventory = enrollment.get("schema") == "native-six-view-media/v1"
    permitted = enrollment.get(
        "review_manifests", [enrollment.get("review_manifest_sha256")]
    )
    if inventory and manifest_path.parent.name not in permitted:
        raise ValueError("Capture inventory belongs to a different batch")
    if not inventory and (
        enrollment.get("project_id") != PROJECT_ID
        or enrollment.get("dataset_id") != DATASET_ID
    ):
        raise ValueError("Operator enrollment refers to a different destination")
    by_episode = {r["episode_hash"]: r for r in manifest["episodes"]}
    used_data, used_media, output = set(), set(), []
    for clip in enrollment["clips"]:
        if inventory and len(permitted) > 1 and clip["episode_hash"] not in by_episode:
            continue
        data_hash = None if inventory else str(UUID(clip["data_hash"]))
        if (
            data_hash in OLD_ROWS
            or (data_hash is not None and data_hash in used_data)
            or clip["sha256"] in used_media
        ):
            raise ValueError(
                "Duplicate media, repeated data hash or protected existing clip"
            )
        used_data.add(data_hash)
        used_media.add(clip["sha256"])
        row = by_episode[clip["episode_hash"]]
        validate(row)
        if (
            row["split"] not in {"dev", "train"}
            or row["gate"] == "excluded"
            or not row["action_hash"]
            or row["action_hash"] != clip["action_hash"]
        ):
            raise ValueError(
                "Missing practice provenance or an incorrect episode/action mapping"
            )
        path = local(media_root.resolve(), clip["file"])
        if path.suffix.lower() != ".mp4" or file_digest(path) != clip["sha256"]:
            raise ValueError("Local practice MP4 differs from operator enrollment")
        sidecar = read(path.with_suffix(".json"))
        if sidecar.get("review_manifest_sha256") != manifest_path.parent.name or any(
            sidecar["clip"].get(k) != clip[k]
            for k in ("file", "frame_count", "episode_hash", "action_hash", "sha256")
        ):
            raise ValueError(
                "Rendered media sidecar does not bind this exact episode and action stream"
            )
        if type(clip["frame_count"]) is not int or clip["frame_count"] < 1:
            raise ValueError("Missing operator video frame count")
        note = {
            "schema": "reality-check/native-physics-note/v1",
            "origin": "automated_native_physics",
            "marker": "episode-level summary at frame zero; no event timing or visibility asserted",
            "physics_source": "native MuJoCo",
            "family": row["family"],
            "split": row["split"],
            "source_role": row.get("source_role"),
            "episode_sha256": row["episode_hash"],
            "action_sha256": row["action_hash"],
            "media_sha256": clip["sha256"],
            "source_gate": row["gate"],
            "source_stage": row["stage"],
            "evidence": row["evidence"],
            "peer_reviewed": False,
        }
        identity = str(
            uuid5(
                NAMESPACE,
                digest(
                    [
                        PROJECT_ID,
                        DATASET_ID,
                        row["episode_hash"],
                        row["action_hash"],
                        clip["sha256"],
                    ]
                ),
            )
        )
        markers = timeline(
            row,
            (source_root or Path(manifest["sources"]["native_root"])).resolve(),
            sidecar,
            note,
            identity,
            media_root.resolve(),
        )
        output.append(
            {
                "label_id": identity,
                "data_hash": data_hash,
                "file": path.name,
                "frame_count": clip["frame_count"],
                "note": note,
                "markers": markers,
            }
        )
    if not output:
        raise ValueError("Enrollment needs at least one newly allocated data unit")
    return output


def make_label(ontology, item):
    from encord.objects import ClassificationInstance

    feature = next(c for c in ontology.classifications if c.title == NOTE)
    instance = ClassificationInstance(feature, classification_hash=item["label_id"])
    instance.set_answer(
        json.dumps(item["note"], sort_keys=True, separators=(",", ":")),
        attribute=feature.attributes[0],
    )
    instance.manual_annotation = False
    for answer in instance.get_all_static_answers():
        answer.is_manual_annotation = False
    instance.set_for_frames(item["frame"], manual_annotation=False)
    return instance


def load_row(project, item, *, require_existing=False):
    rows = list(project.list_label_rows_v2(data_hashes=[item["data_hash"]]))
    if len(rows) != 1:
        raise ValueError("Operator data hash needs exactly one project label row")
    row = rows[0]
    if (
        str(row.data_hash) != item["data_hash"]
        or str(row.dataset_hash) != DATASET_ID
        or row.data_title != item["file"]
        or row.number_of_frames != item["frame_count"]
    ):
        raise ValueError(
            "Remote dataset, title or video frame count differs from enrolled media"
        )
    if require_existing and not row.label_hash:
        raise ValueError("There is no persisted label row to read")
    row.initialise_labels(include_reviews=False, include_archived=True)
    return row


def contains_exact(row, label):
    labels = row.get_classification_instances()
    matches = [c for c in labels if c.classification_hash == label.classification_hash]
    if matches:
        actual = matches[0]
        if (
            len(matches) != 1
            or signature(actual) != signature(label)
            or any(a.manual_annotation for a in actual.get_annotations())
        ):
            raise ValueError(
                "Existing native classification was edited; preserving remote labels"
            )
        return True
    return False


def verify_saved(project, row, labels):
    """The v2 decoder loses the static answer origin bit; the raw SDK response retains it."""
    if not all(contains_exact(row, label) for label in labels):
        raise ValueError("Native classification missing after save")
    raw = project.get_label_row(row.label_hash, get_signed_url=False)[
        "classification_answers"
    ]
    for label in labels:
        answer = raw[label.classification_hash]
        if (
            answer.get("manualAnnotation") is not False
            or len(answer["classifications"]) != 1
            or answer["classifications"][0].get("manualAnnotation") is not False
        ):
            raise ValueError(
                "Saved Encord origin flags differ from the automatic proposal"
            )


def label_one(client, item):
    """Save one bound enrollment and verify it without routing its Encord task."""
    from encord.workflow import AgentStage

    if (
        not item["data_hash"]
        or item["data_hash"] in OLD_ROWS
        or item["note"]["split"] not in {"dev", "train"}
    ):
        raise ValueError("Protected or non-practice enrollment")
    project = client.get_project(PROJECT_ID)
    agent = project.workflow.get_stage(uuid=AGENT, type_=AgentStage)
    pathway = next(
        (
            p
            for p in agent.pathways
            if str(p.uuid) == PATHWAY and str(p.destination_uuid) == REVIEW
        ),
        None,
    )
    if pathway is None or pathway.name != "Predictions ready":
        raise ValueError("The verified human-review pathway changed")
    labels = [make_label(project.ontology_structure, m) for m in item["markers"]]
    identities = {label.classification_hash for label in labels}
    row = load_row(project, item)
    missing = [label for label in labels if not contains_exact(row, label)]
    if missing:
        if len(list(agent.get_tasks(data_hash=item["data_hash"]))) != 1:
            raise ValueError(
                "Missing labels outside the enrolled Agent stage require human reconciliation"
            )
        if row.get_object_instances() or any(
            c.classification_hash not in identities
            for c in row.get_classification_instances()
        ):
            raise ValueError("Additional labels require manual reconciliation")
        for label in missing:
            row.add_classification_instance(label)
        row.save(validate_before_saving=True)
    observed = load_row(project, item, require_existing=True)
    verify_saved(project, observed, labels)
    return {
        "project_id": PROJECT_ID,
        "dataset_id": DATASET_ID,
        "data_hash": item["data_hash"],
        "label_row_id": str(observed.label_hash),
        "classification_id": item["label_id"],
        "episode_hash": item["note"]["episode_sha256"],
        "action_hash": item["note"]["action_sha256"],
        "media_sha256": item["note"]["media_sha256"],
        "note_sha256": digest(item["note"]),
        "markers_sha256": digest(item["markers"]),
        "marker_count": len(labels),
        "automatic_classification_readback": "exact",
        "pathway_name": pathway.name,
        "human_reviewed": False,
    }


def apply(client, items, out):
    from encord.workflow import AgentStage, ReviewStage
    from encord.workflow.stages.agent import AgentTask
    from encord_agents.tasks import QueueRunner

    runner = QueueRunner(project_hash=PROJECT_ID, user_client=client)
    project = runner.project
    agent = project.workflow.get_stage(uuid=AGENT, type_=AgentStage)
    review = project.workflow.get_stage(uuid=REVIEW, type_=ReviewStage)
    if not any(
        str(p.uuid) == PATHWAY and p.destination_uuid == review.uuid
        for p in agent.pathways
    ):
        raise ValueError("Enrolled Agent pathway no longer leads to human Review")
    by_id = {i["data_hash"]: i for i in items}

    proofs = {}

    @runner.stage(UUID(AGENT))
    def annotate(task: AgentTask):
        item = by_id[str(task.data_hash)]
        if task.data_title != item["file"]:
            raise ValueError("Agent task title differs from enrolled mp4")
        proofs[item["data_hash"]] = label_one(client, item)
        return UUID(PATHWAY)

    receipts = []
    for item in items:
        with locked(out / item["data_hash"]):
            tasks = list(agent.get_tasks(data_hash=item["data_hash"]))
            if tasks:
                if len(tasks) != 1 or str(tasks[0].data_hash) != item["data_hash"]:
                    raise ValueError("Agent task allocation was not unique")
                status = json.loads(annotate(tasks[0].model_dump_json()))
                if status["success"] is not True:
                    raise ValueError(
                        "Encord Agent failed for "
                        + item["file"]
                        + ": "
                        + str(status.get("error"))
                    )
            if len(list(review.get_tasks(data_hash=item["data_hash"]))) != 1:
                raise ValueError("Task has not reached human Review")
            receipt = proofs.get(item["data_hash"])
            if receipt is None:
                receipt = label_one(client, item)
            receipt["workflow_stage"] = REVIEW
            write(out / item["data_hash"] / (item["label_id"] + ".json"), receipt)
            receipts.append(receipt)
    return receipts


def import_adjudication(manifest_path, items, project, out):
    """Export only explicit attributable decisions. A reviewer adds a separate manual note."""
    directory = manifest_path.parent
    manifest = read(manifest_path)
    receipt = read(directory / "receipt.json")
    export = read(directory / "reviews" / receipt["review_revision"] / "review.json")
    if digest(export) != receipt["review_revision"]:
        raise ValueError("Current review revision was modified")
    reconcile(manifest, export)
    by_episode = {r["episode_hash"]: r for r in export["rows"]}
    count = 0
    for item in items:
        row = load_row(project, item, require_existing=True)
        if not all(
            contains_exact(row, make_label(project.ontology_structure, m))
            for m in item["markers"]
        ):
            raise ValueError("Missing source-bound automatic label")
        automatic = {m["label_id"] for m in item["markers"]}
        extra = [
            c
            for c in row.get_classification_instances()
            if c.classification_hash not in automatic
        ]
        if not extra and not row.get_object_instances():
            continue
        if len(extra) != 1 or row.get_object_instances():
            raise ValueError("Additional Encord annotations need manual reconciliation")
        human = extra[0]
        author = human.last_edited_by or human.created_by
        if (
            human.classification_name != NOTE
            or not human.manual_annotation
            or not author
        ):
            raise ValueError("Unrecognized or unattributed human decision")
        decision = json.loads(human.get_answer())
        if (
            decision.get("schema") != "reality-check/human-adjudication/v1"
            or decision.get("classification_id") != item["label_id"]
        ):
            raise ValueError("Decision does not refer to the automatic physics note")
        target = by_episode[item["note"]["episode_sha256"]]
        target.update(
            decision=decision["decision"],
            annotations=decision["annotations"],
            reviewer=f"encord/{author}",
            encord_label_row=str(row.label_hash),
            encord_classification=human.classification_hash,
        )
        count += 1
    reconcile(manifest, export)
    result = out / "adjudications" / (digest(export) + ".json")
    write(result, export)
    return {"human_decisions": count, "private_review": str(result)}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--manifest", type=Path, required=True)
    cli.add_argument("--enrollment", type=Path, required=True)
    cli.add_argument("--media-root", type=Path, required=True)
    cli.add_argument(
        "--source-root",
        type=Path,
        help="Relocated private source shard; immutable digests must match",
    )
    cli.add_argument("--out", type=Path, required=True)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument(
        "--apply",
        action="store_true",
        help="Write and re-read only newly enrolled remote rows",
    )
    mode.add_argument(
        "--pull-decisions",
        action="store_true",
        help="Read explicit Encord human decisions",
    )
    cli.add_argument(
        "--ssh-key-file",
        type=Path,
        help="SDK private key path; otherwise use SDK environment",
    )
    args = cli.parse_args()
    items = bind(args.manifest, args.enrollment, args.media_root, args.source_root)
    payload = {
        "project_id": PROJECT_ID,
        "dataset_id": DATASET_ID,
        "mode": "offline_bound",
        "manifest_hash": args.manifest.parent.name,
        "enrollments": items,
    }
    if args.apply or args.pull_decisions:
        if any(not i["data_hash"] for i in items):
            raise ValueError(
                "Missing operator enrollment; inventory has no remote data hashes"
            )
        from encord import EncordUserClient

        client = EncordUserClient.create_with_ssh_private_key(
            ssh_private_key_path=args.ssh_key_file
        )
        project = client.get_project(PROJECT_ID)
        if args.apply:
            payload["readback"] = apply(client, items, args.out / "label-rows")
            payload["mode"] = "remote_readback"
        else:
            payload.update(import_adjudication(args.manifest, items, project, args.out))
            payload["mode"] = "read_human_decisions"
    receipt = args.out / (digest(payload) + ".json")
    write(receipt, payload)
    print(
        json.dumps(
            {"mode": payload["mode"], "clips": len(items), "receipt": str(receipt)}
        )
    )


if __name__ == "__main__":
    main()
