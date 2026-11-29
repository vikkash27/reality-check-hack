"""Bind one explicitly qualified duplicate instance using calibrated current views."""
from dataclasses import dataclass, replace
from itertools import combinations
import re

import numpy as np

from .goal_assignment import Part, _fit_rays, infer_assignments
from .observation_recovery import _mask_observation, _size_fit
from .optical_perception import _point, _project_fixture


@dataclass(frozen=True)
class Instance:
    name: str
    part: Part
    observations: tuple
    position_uncertainty_m: float = 0.0
    pickup_supported: bool = True


@dataclass(frozen=True)
class ClauseBinding:
    assignment: object
    clauses: tuple
    source: Instance
    goal: Instance
    selector_margin_m: float
    other_sources: tuple = ()
    pose_evidence: dict | None = None


def _local_instances(views, name):
    rows = []
    for role, view in views.items():
        camera = view.get("camera_from_fixture")
        if camera is None:
            continue
        for index, detection in enumerate(view.get("detections", ())):
            if detection["class_name"] != name or detection["confidence"] < 0.55:
                continue
            row = _mask_observation(role, index, detection, camera)
            if row is not None:
                ys, xs = np.nonzero(detection["mask"])
                row["uv"] = np.array([xs.mean(), ys.mean()])
                rows.append(row)
    if len(rows) > 18:
        return []
    proposals = {}
    for first, second in combinations(rows, 2):
        if first["role"] == second["role"]:
            continue
        center = _point(first["ray"], second["ray"])
        if center is None:
            continue
        selected = [first, second]
        conflicted = False
        for role in views.keys() - {first["role"], second["role"]}:
            other = [row for row in rows if row["role"] == role]
            if not other:
                continue
            matches = [row for row in other if np.linalg.norm(
                _project_fixture(center, row["camera"]) - row["uv"]
            ) <= 5.0]
            if len(matches) != 1:
                conflicted = True
                break
            selected.append(matches[0])
        if conflicted:
            continue
        rays = [(row["ray"][0], row["ray"][1], row["detection"]["confidence"],
                 row["camera"], row["detection"]["mask"]) for row in selected]
        fitted = _fit_rays(rays)
        if fitted is None or fitted[1].max() > 0.006:
            continue
        center = fitted[0]
        shape = _size_fit(center, selected, name.split("_")[0])
        if shape is None or shape[0] != name:
            continue
        key = tuple(sorted((row["role"], row["index"]) for row in selected))
        confidence = min(row["detection"]["confidence"] for row in selected)
        proposals[key] = Instance(name, Part(center, min(confidence, 1 - shape[1]), rays), tuple(selected))
    instances = list(proposals.values())
    for first, second in combinations(instances, 2):
        left = {(row["role"], row["index"]) for row in first.observations}
        right = {(row["role"], row["index"]) for row in second.observations}
        if left & right or np.linalg.norm(first.part.xyz - second.part.xyz) < 0.024:
            return []
    return instances


def _instances(views, name):
    original = _local_instances(views, name)
    counts = [sum(d["class_name"] == name and d["confidence"] >= .55
                  for d in views.get(role, {}).get("detections", ()))
              for role in ("wrist", "left", "right")]
    if len(set(counts)) == 1 and 2 <= counts[0] <= 3 and len(original) < counts[0]:
        from .global_instances import associate_instances
        complete = associate_instances(views, name)
        if complete:
            return complete
    return original


def _goal_instances(views, name):
    result = _instances(views, name)
    if name.startswith("nut_"):
        from .occupied_goal import occupied_nut_goal
        occupied = occupied_nut_goal(views, name)
        if occupied is not None and all(np.linalg.norm(i.part.xyz-occupied.part.xyz) >= .025 for i in result):
            result.append(occupied)
    return result


def _selected_views(views, name, instance):
    chosen = {row["role"]: row["index"] for row in instance.observations}
    family = name.split("_")[0] + "_"
    return {role: dict(view, detections=[dict(d, class_name=name) if chosen.get(role)==index else d
            for index, d in enumerate(view.get("detections", ()))
            if not d["class_name"].startswith(family) or chosen.get(role) == index])
            for role, view in views.items()}


def ground_first_instance_clause(instruction, current, goals, step):
    """Return one spatially unique first subgoal, or abstain without changing views."""
    from fixture.intent import route_instruction

    clauses = tuple(re.split(r"\s*,?\s*\b(?:and then|then|and)\b\s*", instruction.lower()))
    if len(clauses) < 2 or re.search(r"\b(?:not|never|avoid|except|without|ignore|leave|keep|skip)\b",instruction.lower()):
        return None
    if not all(current.get(role, {}).get("observation_step") == step
               for role in ("wrist", "left", "right")):
        return None
    parsed = route_instruction(clauses[0])
    if parsed.decoys:
        return None
    if len(parsed.disambiguation) == 1:
        request = parsed.disambiguation[0]
        selector, family = request.selector.value, request.part.value
    else:
        # The legacy primitive router has a smaller destination vocabulary
        # than infer_assignments. Resolve only a direct subject qualifier here;
        # the original measured goal matcher must still validate the destination.
        subject = re.match(
            r"^(?:put|place|set|move|transfer|position|fit|insert|seat|lay|drop)\s+"
            r"(?:(?:the|a|an)\s+)?(?:m\s*\d+(?:x\d+)?\s+)?(?P<family>nut|washer|bolt)\s+"
            r"(?P<relation>nearer(?: to)?|nearest(?: to)?|closer to|closest to|farther from) the "
            r"(?P<reference>fixture|tray)\b",clauses[0])
        if subject is None:
            return None
        family = subject['family']
        relation = 'farther' if subject['relation'] == 'farther from' else 'nearer'
        selector = relation + '_' + subject['reference']
    if selector not in {"nearer_fixture", "nearer_tray", "farther_tray"}:
        return None
    names = {d["class_name"] for view in current.values() for d in view.get("detections", ())
             if d["class_name"].startswith(family + "_") and d["confidence"] >= 0.55}
    # Do not mix size ranking with spatial identity, or accept a second class as
    # a stand-in for two same-class objects.
    if len(names) != 1:
        return None
    name = names.pop()
    instances = _instances(current, name)
    if len(instances) < 2:
        return None
    if selector == "nearer_fixture":
        distances = [np.linalg.norm(np.maximum(abs(i.part.xyz[:2]) - [0.125, 0.115], 0))
                     for i in instances]
    else:
        distances = [np.linalg.norm(i.part.xyz[:2] - [-0.0735, 0]) for i in instances]
    order = sorted(range(len(instances)), key=lambda index: distances[index],
                   reverse=selector == "farther_tray")
    margin = abs(distances[order[1]] - distances[order[0]])
    uncertainty = sum(i.position_uncertainty_m for i in instances)
    if margin < 0.035 + uncertainty:
        return None
    source = instances[order[0]]
    if not source.pickup_supported:
        return None
    clause = re.sub(r"\b(?:nearer(?: to)?|nearest(?: to)?|closer to|closest to|farther from) the (?:fixture|tray)\b", "", clauses[0])
    matches = []
    for goal in _goal_instances(goals, name):
        estimates = infer_assignments(clause, _selected_views(current, name, source),
                                      _selected_views(goals, name, goal))
        for assignment in estimates:
            if assignment.source_class == name:
                matches.append(ClauseBinding(replace(assignment, instruction_clause=clauses[0]),
                                             clauses, source, goal, float(margin),
                                             tuple(i for i in instances if i is not source)))
    return matches[0] if len(matches) == 1 else None


def ground_other_instance_clause(binding, current, goals, step):
    """Rematch exactly one untouched other instance after measured first placement."""
    from .generic_policy import placement_state

    if len(binding.clauses) != 2 or len(binding.other_sources) != 1:
        return None
    if not all(current.get(role, {}).get("observation_step") == step
               for role in ("wrist", "left", "right")):
        return None
    name = binding.assignment.source_class
    observed = _instances(current, name)
    if len(observed) != 2 or any(len(i.observations) != 3 for i in observed):
        return None
    settled = [i for i in observed if placement_state(
        binding.assignment, {name: i.part}, {name: binding.goal.part}
    ) == "satisfied"]
    if len(settled) != 1:
        return None
    other = next(i for i in observed if i is not settled[0])
    if not other.pickup_supported:
        return None
    prior = binding.other_sources[0].part.xyz
    if (np.linalg.norm(other.part.xyz - prior) > 0.025
            or np.linalg.norm(other.part.xyz - settled[0].part.xyz) < 0.04
            or np.linalg.norm(settled[0].part.xyz - prior) < 0.06):
        return None
    # Resolve "other" through retained observed identity, not a class-wide pick.
    clause = re.sub(r"\bother\s+", "", binding.clauses[1])
    if binding.pose_evidence is not None:
        from .pose_instance_clause import SOURCE_POSE, bolt_pose_evidence

        original_pose = bolt_pose_evidence(binding.other_sources[0])
        current_pose = bolt_pose_evidence(other)
        if (original_pose is None or current_pose is None
                or original_pose["pose"] != current_pose["pose"]):
            return None
        qualifiers = list(SOURCE_POSE.finditer(clause))
        if len(qualifiers) > 1:
            return None
        if qualifiers:
            desired = "lying" if qualifiers[0][1] in {"lying", "horizontal"} else "upright"
            if current_pose["pose"] != desired:
                return None
            clause = SOURCE_POSE.sub("", clause)
    matches = []
    for goal in _goal_instances(goals, name):
        if np.linalg.norm(goal.part.xyz - binding.goal.part.xyz) < 0.024:
            continue
        assignments = infer_assignments(
            clause, _selected_views(current, name, other), _selected_views(goals, name, goal)
        )
        for assignment in assignments:
            if assignment.source_class == name and assignment.support_class is None:
                matches.append(replace(assignment, order=1, instruction_clause=binding.clauses[1]))
    return matches[0] if len(matches) == 1 else None
