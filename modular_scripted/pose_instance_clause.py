"""Pose-qualified duplicate identity from existing metric CAD silhouettes only."""
from dataclasses import replace
import re

import cv2
import numpy as np

from .goal_assignment import infer_assignments
from .instance_clause import ClauseBinding, _instances, _goal_instances, _selected_views
from .optical_perception import DIRECTIONS, _models, _project_fixture


SOURCE_POSE = re.compile(r"\b(lying|horizontal|upright|standing|vertical)\b(?=\s+(?:m\s*\d+(?:\s*[x×]\s*\d+)?\s+)?bolt\b)")


def bolt_pose_evidence(instance):
    """Require one common 3-D orientation supported by three distinct cameras."""
    if (not instance.pickup_supported or not instance.name.startswith("bolt_")
            or {row["role"] for row in instance.observations} != {"wrist", "left", "right"}):
        return None
    outlines = next(shape for name, shape in _models() if name == instance.name)
    # Existing _bolt_points samples two shaft rings followed by two head rings.
    # Their mean separation identifies the unoriented long axis of each template.
    axes = outlines[:, 16:].mean(1) - outlines[:, :16].mean(1)
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    vertical = abs(axes[:, 2])
    labels = np.where(vertical <= 0.32, "lying", np.where(vertical >= 0.96, "upright", "leaning"))
    per_view = []
    for row in instance.observations:
        pixels = _project_fixture(outlines + instance.part.xyz, row["camera"])
        spans = np.ptp(pixels @ DIRECTIONS.T, axis=1)
        span_error = np.mean(abs(spans - row["spans"]) / np.maximum(4., row["spans"]), axis=1)
        areas = np.array([cv2.contourArea(cv2.convexHull(p.astype(np.float32))) for p in pixels])
        area_error = abs(areas - row["area"]) / max(12., row["area"])
        per_view.append(0.8 * span_error + 0.2 * area_error)
    errors = np.asarray(per_view)
    joint = errors.mean(0)
    best = int(joint.argmin())
    label = labels[best]
    alternative = float(joint[labels != label].min())
    margin = alternative - float(joint[best])
    conflict = any(error[labels != label].min() + 0.03 < error[labels == label].min()
                   for error in errors)
    if label == "leaning" or joint[best] > 0.12 or errors[:, best].max() > 0.18 or margin < 0.035 or conflict:
        return None
    return {"pose": str(label), "fit_error": float(joint[best]), "orientation_margin": margin,
            "abs_axis_z": float(vertical[best]),
            "views": [{"role": row["role"], "fit_error": float(error[best])}
                      for row, error in zip(instance.observations, errors)]}


def ground_first_pose_clause(instruction, current, goals, step):
    """Resolve a unique explicitly lying/upright bolt after full-plan abstention."""
    from fixture.intent import route_instruction

    clauses = tuple(re.split(r"\s*,?\s*\b(?:and then|then|and)\b\s*", instruction.lower()))
    if len(clauses) < 2 or re.search(r"\b(?:not|never|avoid|except|without)\b", instruction.lower()):
        return None
    if not all(current.get(role, {}).get("observation_step") == step for role in ("wrist", "left", "right")):
        return None
    adjective = SOURCE_POSE
    found = list(adjective.finditer(clauses[0]))
    if len(found) != 1:
        return None
    requested = "lying" if found[0][1] in {"lying", "horizontal"} else "upright"
    clean = adjective.sub("", clauses[0])
    parsed = route_instruction(clean)
    if parsed.decoys or parsed.disambiguation or len(parsed.steps) != 1:
        return None
    names = {d["class_name"] for view in current.values() for d in view.get("detections", ())
             if d["class_name"].startswith("bolt_") and d["confidence"] >= 0.55}
    if len(names) != 1:
        return None
    name = names.pop()
    instances = _instances(current, name)
    if len(instances) < 2:
        return None
    evidence = [bolt_pose_evidence(instance) for instance in instances]
    if any(fit is None for fit in evidence):
        return None
    choices = [(instance, fit) for instance, fit in zip(instances, evidence) if fit["pose"] == requested]
    if len(choices) != 1:
        return None
    source, fit = choices[0]
    matches = []
    for goal in _goal_instances(goals, name):
        for assignment in infer_assignments(clean, _selected_views(current, name, source),
                                            _selected_views(goals, name, goal)):
            if assignment.source_class == name and assignment.support_class is None:
                matches.append(ClauseBinding(replace(assignment, instruction_clause=clauses[0]),
                    clauses, source, goal, 0., tuple(i for i in instances if i is not source), fit))
    return matches[0] if len(matches) == 1 else None
