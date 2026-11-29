"""Resolve observed changes between registered current and goal part silhouettes.

All coordinates are metres in the fixed fixture frame. Static fixture dimensions
are from the published fixture_v3.json. No scene calibration or poses are read.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

import cv2
import numpy as np

from .perception import CLASSES

# Target xyz denotes the mouth centre for a bore/pocket and the floor for a tray.
SEATS = {
    "bore_m16": (0.0072, 0.0035, 0.115),
    "bore_m24": (0.0072, 0.0860, 0.115),
    "bore_m30": (0.0072, -0.0825, 0.115),
    "hex_m24": (0.07735, -0.0825, 0.115),
    "hex_m30": (0.07735, 0.0775, 0.115),
    "hex_m36": (0.07735, -0.0050, 0.115),
}
TRAY_CENTER = np.array([-0.0735, 0.0])
PART_PATTERN = re.compile(r"\b(bolt|washer|nut)\b")
SIZE = {name: int(re.search(r"_m(\d+)", name)[1]) for name in CLASSES[:-1]}


@dataclass(frozen=True)
class Assignment:
    source_class: str
    source_xyz: tuple[float, float, float]
    seat_name: str
    target_xyz: tuple[float, float, float]
    target_pose: str
    confidence: float
    order: int
    support_class: str | None = None
    evidence: str = "goal_images"
    instruction_clause: str = ""


@dataclass
class Part:
    xyz: np.ndarray
    confidence: float
    views: list


def _localize(views):
    """Triangulate mask centres using registered, distinct camera roles."""
    observations = {}
    ambiguous = set()
    for role in ("left", "right", "wrist"):
        view = views.get(role, {})
        camera = view.get("camera_from_fixture")
        if camera is None:
            continue
        rotation = np.asarray(camera["rotation"])
        eye = -rotation.T @ np.asarray(camera["translation"])
        seen = set()
        for det in view["detections"]:
            name = det["class_name"]
            if name not in SIZE or not 0.35 <= det["confidence"] <= 1.0:
                continue
            mask = np.asarray(det["mask"], dtype=np.uint8)
            moments = cv2.moments(mask, binaryImage=True)
            if moments["m00"] < 12:
                continue
            if name in seen:
                ambiguous.add(name)
            seen.add(name)
            uv = np.array([moments["m10"], moments["m01"]]) / moments["m00"]
            ray = rotation.T @ np.r_[(uv - [319.5, 179.5]) / camera["focal"], 1.0]
            ray /= np.linalg.norm(ray)
            observations.setdefault(name, []).append(
                (eye, ray, det["confidence"], camera, mask)
            )
    result = {}
    for name, rows in observations.items():
        if name in ambiguous or len(rows) < 2:
            continue
        part = _triangulate(rows)
        if part is not None:
            result[name] = part
    return result


def _fit_rays(rows):
    projectors = np.array([np.eye(3) - np.outer(ray, ray) for _, ray, *_ in rows])
    weights = np.array([r[2] for r in rows])
    normal = np.einsum("n,nij->ij", weights, projectors)
    if np.linalg.eigvalsh(normal)[0] < 0.04 * weights.sum():
        return None
    eyes = np.array([r[0] for r in rows])
    xyz = np.linalg.solve(normal, np.einsum("n,nij,nj->i", weights, projectors, eyes))
    errors = np.linalg.norm(np.einsum("nij,nj->ni", projectors, xyz - eyes), axis=1)
    if not np.isfinite(xyz).all() or any(
        np.dot(xyz - eye, ray) <= 0 for eye, ray, *_ in rows
    ):
        return None
    return xyz, errors


def _triangulate(rows):
    fit = _fit_rays(rows)
    if fit is None:
        return None
    xyz, errors = fit
    penalty = 1.0
    if errors.max() > 0.023:
        if len(rows) != 3:
            return None
        # A partly hidden shaft can shift one centroid by several centimetres.
        # Ignore that camera only when its visible area is unusually small
        # after accounting for camera depth, and the other two rays agree.
        areas = []
        for _, _, _, camera, mask in rows:
            depth = (camera["rotation"] @ xyz + camera["translation"])[2]
            areas.append(np.count_nonzero(mask) * (depth / camera["focal"]) ** 2)
        smallest, middle, _ = np.argsort(areas)
        if areas[smallest] >= 0.45 * areas[middle]:
            return None
        rows = [r for i, r in enumerate(rows) if i != smallest]
        fit = _fit_rays(rows)
        if fit is None or fit[1].max() > 0.006:
            return None
        xyz, errors = fit
        penalty = 0.85
    confidence = (
        penalty * np.mean([r[2] for r in rows]) * np.exp(-errors.mean() / 0.045)
    )
    return Part(xyz, float(confidence), rows)


def _standing_supported(goal, length):
    """Look for the tip high above the tray floor in a non-overhead silhouette."""
    xyz = goal.xyz.copy()
    xyz[2] = 0.004 + length
    for _, _, _, camera, mask in goal.views:
        rotation = np.asarray(camera["rotation"])
        if abs(rotation[2, 2]) > 0.85:
            continue
        point = rotation @ xyz + camera["translation"]
        if point[2] <= 0:
            continue
        u, v = np.rint(camera["focal"] * point[:2] / point[2] + [319.5, 179.5]).astype(
            int
        )
        if 2 <= u < 638 and 2 <= v < 358 and mask[v - 2 : v + 3, u - 2 : u + 3].any():
            return True
    return False


def _destination(source, goal, goals, clause):
    xyz = goal.xyz
    family = source.split("_")[0]
    # Only consider the destination after the subject qualifier.
    clause = re.sub(r"\b(?:nearer|nearest|closest) (?:to )?(?:the )?tray\b", "", clause)
    if re.search(
        r"\b(shank|post|peg|stud)\b|(?:on|onto|over|around) (?:the |a )?(?:standing |upright )?bolt",
        clause,
    ):
        matches = [
            n
            for n, p in goals.items()
            if n.startswith("bolt_")
            and np.linalg.norm(p.xyz[:2] - xyz[:2]) < 0.017
            and abs(p.xyz[2] - xyz[2]) < 0.075
            and _standing_supported(p, int(n.split("x")[1]) / 1000)
        ]
        if family in ("washer", "nut") and len(matches) == 1:
            return "on:" + matches[0], tuple(xyz), "over_shank", matches[0]
        return None
    if re.search(r"\btray\b", clause):
        if not (
            -0.121 < xyz[0] < -0.026 and abs(xyz[1]) < 0.111 and -0.003 < xyz[2] < 0.09
        ):
            return None
        standing = "standing" in clause or "upright" in clause
        if standing and (
            family != "bolt"
            or not _standing_supported(goal, int(source.split("x")[1]) / 1000)
        ):
            return None
        return (
            "tray",
            (float(xyz[0]), float(xyz[1]), 0.004),
            "standing_on_head" if standing else "any",
            None,
        )
    if re.search(r"\b(hole|bore|pocket|recess)\b", clause):
        seat = min(SEATS, key=lambda n: np.linalg.norm(xyz[:2] - SEATS[n][:2]))
        distance = np.linalg.norm(xyz[:2] - SEATS[seat][:2])
        if distance > 0.025 or not 0.09 < xyz[2] < 0.15:
            return None
        if seat.startswith("hex") != bool(re.search(r"\b(pocket|recess)\b", clause)):
            return None
        size = re.search(r"\bm(\d+)\s+(?:hole|bore|pocket|recess)\b", clause)
        if size and not seat.endswith("m" + size[1]):
            return None
        if "largest" in clause and seat != (
            "hex_m36" if seat.startswith("hex") else "bore_m30"
        ):
            return None
        if (
            "match" in clause
            and family != "washer"
            and not seat.endswith("m" + str(SIZE[source]))
        ):
            return None
        support = None
        if re.search(r"(through|on top of|on) (?:the |a )?washer", clause):
            matches = [
                n
                for n, p in goals.items()
                if n.startswith("washer_")
                and np.linalg.norm(p.xyz[:2] - xyz[:2]) < 0.018
                and abs(p.xyz[2] - xyz[2]) < 0.035
            ]
            if family != "bolt" or len(matches) != 1:
                return None
            support = matches[0]
        return (
            seat,
            SEATS[seat],
            "flat_over_bore" if family == "washer" else "inserted",
            support,
        )
    return None


def _candidates(family, clause, current, observed):
    members = [n for n in observed if n.startswith(family + "_")]
    explicit = re.search(
        r"\bm(\d+)(?:x\d+)?\s+" + family + r"\b|\b" + family + r"\s+m(\d+)", clause
    )
    if explicit:
        diameter = int(explicit[1] or explicit[2])
        return [n for n in members if SIZE[n] == diameter]
    if re.search(r"\b(smaller|smallest|larger|largest|bigger)\s+" + family, clause):
        if len(members) < 2:
            return []
        choose = min if re.search(r"\b(smaller|smallest)\s+" + family, clause) else max
        return [choose(members, key=SIZE.get)]
    if re.search(r"\b(nearer|nearest|closest)\b.*\btray\b", clause):
        if len(members) < 2 or any(n not in current for n in members):
            return []
        ranked = sorted(
            (np.linalg.norm(current[n].xyz[:2] - TRAY_CENTER), n) for n in members
        )
        return [ranked[0][1]] if ranked[1][0] - ranked[0][0] > 0.012 else []
    return members


def _visual_destination(name, goal, goals):
    """Classify the geometric relation even when the text only names the item."""
    poses = [
        _destination(name, goal, goals, phrase)
        for phrase in ("tray", "hole", "pocket", "over shank")
    ]
    poses = [p for p in poses if p is not None]
    return poses[0] if len(poses) == 1 else None


def _assignment(name, start, goal, dest, order):
    seat, xyz, pose, support = dest
    return Assignment(
        name,
        tuple(start.xyz),
        seat,
        xyz,
        pose,
        min(start.confidence, goal.confidence),
        order,
        support,
    )


# Published fastener dimensions (metres). Used for observed standing supports.
HEAD_HEIGHT = {16: 0.010, 24: 0.015, 30: 0.0187}
HEAD_WIDTH = {16: 0.024, 24: 0.036, 30: 0.046}
THICKNESS = {
    "nut_m12": 0.0108,
    "nut_m16": 0.0148,
    "nut_m20": 0.018,
    "nut_m24": 0.0215,
    "nut_m30": 0.0256,
    "nut_m36": 0.031,
    "washer_m12": 0.0025,
    "washer_m16": 0.003,
    "washer_m20": 0.003,
    "washer_m33": 0.005,
}
TRAY_CORNERS = [
    (-0.121, -0.111, 0.022),
    (-0.026, -0.111, 0.022),
    (-0.026, 0.111, 0.022),
    (-0.121, 0.111, 0.022),
]
METRIC = re.compile(r"\bm\s*(\d+)(?:\s*[x×]\s*(\d+))?\b")
TARGET_NOUN = (
    r"(?:hex\s+)?(?P<noun>bolt|washer|nut|bore|hole|pocket|recess|post|peg|stud|shank)"
)


def _selectors_match(clause, name, dest):
    """Bind *every* metric token to its noun. Unknown or unbound sizes veto."""
    seat, _, _, support = dest
    comparative = re.search(
        r"\b(smaller|smallest|larger|largest|biggest) (?:hex )?(hole|bore|pocket|recess)",
        clause,
    )
    if comparative:
        kind = "hex" if comparative[2] in ("pocket", "recess") else "bore"
        diameter = (
            {"hex": 24, "bore": 16}
            if comparative[1] in ("smaller", "smallest")
            else {"hex": 36, "bore": 30}
        )[kind]
        if seat != f"{kind}_m{diameter}":
            return False
    for match in METRIC.finditer(clause):
        after = re.match(r"\s+" + TARGET_NOUN + r"\b", clause[match.end() :])
        before = re.search(r"\b" + TARGET_NOUN + r"\s*$", clause[: match.start()])
        bound = after or before
        if not bound:
            return False
        noun = bound["noun"]
        family = name.split("_")[0]
        if noun == family:
            identifier = name
        elif noun in ("bolt", "washer", "shank", "post", "peg", "stud"):
            identifier = support or ""
        else:
            identifier = seat
        expected = re.search(r"_m(\d+)(?:x(\d+))?$", identifier)
        if expected is None or int(expected[1]) != int(match[1]):
            return False
        if match[2] and expected[2] != match[2]:
            return False
    return True


def _landmarks_visible(views, seat):
    if seat == "tray":
        features = list(zip(range(10, 14), TRAY_CORNERS, strict=True))
    else:
        features = [(4 + list(SEATS).index(seat), SEATS[seat])]
    for view in views.values():
        cam, points = view.get("camera_from_fixture"), view.get("fixture_keypoints")
        if cam is None or points is None or np.shape(points) != (14, 3):
            continue
        count = 0
        for index, xyz in features:
            uv, score = np.asarray(points[index])[:2], points[index][2]
            ray = cam["rotation"] @ xyz + cam["translation"]
            if score < 0.5 or ray[2] <= 0:
                continue
            projected = cam["focal"] * ray[:2] / ray[2] + [319.5, 179.5]
            if np.linalg.norm(projected - uv) <= 6:
                count += 1
        if count >= (3 if seat == "tray" else 1):
            return True
    return False


def _text_destination(name, clause, current, views, prior):
    """Return an action target only if the named source and destination are visible."""
    family = name.split("_")[0]
    if re.search(
        r"\b(leftmost|rightmost|second|third|left|right|middle|red|green|blue)\b",
        clause,
    ):
        return None
    if len(current[name].views) < 2 or current[name].confidence < 0.60:
        return None
    clause = re.sub(r"\b(?:nearer|nearest|closest) (?:to )?(?:the )?tray\b", "", clause)
    if "tray" in clause and re.search(
        r"\b(bore|hole|pocket|recess|shank|post|stud|peg)\b", clause
    ):
        return None
    if re.search(
        r"\b(shank|post|peg|stud)\b|\b(?:on|onto|over|around) (?:the |a )?(?:standing |upright )?(?:m\d+ )?bolt",
        clause,
    ):
        if family not in ("washer", "nut"):
            return None
        targets = []
        for bolt, part in current.items():
            if not bolt.startswith("bolt_") or part.confidence < 0.60:
                continue
            diameter = SIZE[bolt]
            if not _standing_supported(part, int(bolt.split("x")[1]) / 1000):
                continue
            if family == "nut" and SIZE[name] != diameter:
                continue
            if (
                family == "washer"
                and not diameter <= SIZE[name] + 1 < 1000 * HEAD_WIDTH[diameter]
            ):
                continue
            # This bound supports table or tray floor. Never assume a raised pedestal.
            if -0.026 < part.xyz[0] < 0.125 and abs(part.xyz[1]) < 0.115:
                continue
            floor = (
                0.004
                if -0.121 < part.xyz[0] < -0.026 and abs(part.xyz[1]) < 0.111
                else 0.0
            )
            xyz = (*part.xyz[:2], floor + HEAD_HEIGHT[diameter] + THICKNESS[name] / 2)
            dest = ("on:" + bolt, xyz, "over_shank", bolt)
            if _selectors_match(clause, name, dest):
                targets.append(dest)
        return targets[0] if len(targets) == 1 else None
    if re.search(r"\btray\b", clause):
        if not _landmarks_visible(views, "tray"):
            return None
        pose = (
            "standing_on_head"
            if re.search(r"\b(standing|upright)\b", clause)
            else "any"
        )
        if pose == "standing_on_head" and family != "bolt":
            return None
        # Without a goal coordinate, use only an observed clear central area.
        if any(
            n != name
            and np.linalg.norm(part.xyz[:2] - TRAY_CENTER) < 0.06
            and part.xyz[2] < 0.09
            for n, part in current.items()
        ):
            return None
        return "tray", (*TRAY_CENTER, 0.004), pose, None
    match = re.search(r"\b(hole|bore|pocket|recess)\b", clause)
    if not match:
        return None
    kind = "hex" if match[1] in ("pocket", "recess") else "bore"
    if (kind == "hex") != (family == "nut"):
        return None
    if re.search(
        r"\b(largest|biggest|smallest) (?:hex )?(?:hole|bore|pocket|recess)", clause
    ):
        diameter = (
            {"hex": 24, "bore": 16} if "smallest" in clause else {"hex": 36, "bore": 30}
        )[kind]
    elif family == "washer":
        specified = re.search(r"m(\d+)\s+(?:hole|bore)|(?:hole|bore)\s+m(\d+)", clause)
        if not specified:
            return None
        diameter = int(specified[1] or specified[2])
    else:
        diameter = SIZE[name]
    seat = f"{kind}_m{diameter}"
    if seat not in SEATS:
        return None
    support = None
    if re.search(r"(through|on top of|on) (?:the |a )?washer", clause):
        available = {
            a.source_class
            for a in prior
            if a.source_class.startswith("washer_") and a.seat_name == seat
        }
        available.update(
            n
            for n, part in current.items()
            if n.startswith("washer_")
            and _destination(n, part, current, "hole") is not None
            and _destination(n, part, current, "hole")[0] == seat
        )
        if family != "bolt" or len(available) != 1:
            return None
        support = available.pop()
    if not _landmarks_visible(views, seat):
        return None
    if any(
        n not in (name, support)
        and np.linalg.norm(part.xyz[:2] - SEATS[seat][:2]) < 0.024
        and abs(part.xyz[2] - 0.115) < 0.035
        for n, part in current.items()
    ):
        return None
    return (
        seat,
        SEATS[seat],
        "flat_over_bore" if family == "washer" else "inserted",
        support,
    )


def infer_assignments(
    instruction, current_views, goal_views, *, completed=()
) -> list[Assignment]:
    """Return a complete ordered plan; [] means abstain and reobserve.

    source_xyz is the triangulated visible centre, not a grasp TCP. order is
    zero-based instruction order, also a valid ordering for independent goals.
    Pass only prior Assignment objects visually verified complete in this episode
    as completed. Returned assignments omit completed operations. Text fallback
    is labelled evidence="instruction" and capped at 0.69 confidence.
    Confidence measures geometric agreement and detector confidence, not a
    calibrated success probability. Duplicate same-class instances abstain.
    """
    if not isinstance(instruction, str) or not instruction.strip():
        return []
    if re.search(r"\b(not|never|avoid|except)\b", instruction.lower()):
        return []
    instruction = METRIC.sub(
        lambda m: "m" + m[1] + ("x" + m[2] if m[2] else ""), instruction.lower()
    )
    if re.search(
        r"\b(leftmost|rightmost|second|third|left|right|middle|red|green|blue)\b",
        instruction,
    ):
        return []
    current, goals = _localize(current_views), _localize(goal_views)
    observed = {
        d["class_name"]
        for view in current_views.values()
        for d in view.get("detections", ())
        if d.get("confidence", 0) >= 0.35
    }
    moved = {
        n
        for n in current.keys() & goals.keys()
        if np.linalg.norm(current[n].xyz - goals[n].xyz) >= 0.014
    }
    completed = tuple(completed)
    observed.update(a.source_class for a in completed)
    done = {
        (a.source_class, a.seat_name, a.target_pose, a.support_class) for a in completed
    }
    assignments = []
    used = set()
    if not PART_PATTERN.search(instruction.lower()):
        if METRIC.search(instruction.lower()) or not re.search(
            r"\b(match|shown|pictured|recreate)\b", instruction.lower()
        ):
            return []
        # The instruction gives no order. A shared support without explicit
        # sequencing cannot be dispatched safely, so abstain on shared seats.
        for name in sorted(moved):
            dest = _visual_destination(name, goals[name], goals)
            if (
                dest is None
                or min(current[name].confidence, goals[name].confidence) < 0.4
            ):
                return []
            if any(a.seat_name == dest[0] for a in assignments):
                return []
            assignments.append(
                _assignment(name, current[name], goals[name], dest, len(assignments))
            )
        return [
            a
            for a in assignments
            if (a.source_class, a.seat_name, a.target_pose, a.support_class) not in done
        ]
    text = re.sub(
        r"\b(?:pick up|grasp|take) (?:the |a )?((?:(?:smaller|larger) )?(?:bolt|washer|nut)) and (?:put|place|drop|set) it\b",
        r"place the \1",
        instruction.lower(),
    )
    clauses = re.split(r"\s*,?\s*\b(?:and then|then|and)\b\s*", text)
    for order, clause in enumerate(clauses):
        # Qualifying the supporting bolt requires a relative ranking of support
        # instances. This matcher only ranks the movable subject.
        if re.search(
            r"\b(?:post|shank|on|onto|over|around)\b.*\b(?:smaller|smallest|larger|largest|nearer|nearest) bolt",
            clause,
        ):
            return []
        match = PART_PATTERN.search(clause)
        if not match:
            return []
        receipt = next(
            (
                a
                for a in completed
                if a.order == order and a.instruction_clause == clause
            ),
            None,
        )
        if receipt is not None:
            used.add(receipt.source_class)
            continue
        candidates = []
        names = _candidates(match[1], clause, current, observed)
        for name in names:
            if name in used or name not in moved:
                continue
            start, goal = current[name], goals[name]
            destination = _destination(name, goal, goals, clause)
            generic_goal = re.search(r"\b(shown|pictured|goal|fixture)\b", clause)
            named_seat = re.search(
                r"\b(tray|pocket|bore|hole|shank|post|peg|bolt)\b",
                clause[match.end() :],
            )
            if destination is None and generic_goal and not named_seat:
                destination = _visual_destination(name, goal, goals)
            confidence = min(start.confidence, goal.confidence)
            if (
                destination
                and confidence >= 0.4
                and _selectors_match(clause, name, destination)
            ):
                candidates.append(_assignment(name, start, goal, destination, order))
        if not candidates and len(names) == 1 and names[0] not in used:
            name = names[0]
            if name in current:
                dest = _text_destination(
                    name, clause, current, current_views, (*completed, *assignments)
                )
                if dest and _selectors_match(clause, name, dest):
                    # Do not override a different same-family part visibly moving
                    # to this exact target while the requested source vanishes.
                    if any(
                        other != name
                        and other.startswith(match[1] + "_")
                        and goals[other].confidence >= 0.60
                        and (
                            relation := _destination(other, goals[other], goals, clause)
                        )
                        and relation[0] == dest[0]
                        for other in moved
                    ):
                        return []
                    visible_goal = goals.get(name)
                    # Reliable, contradictory image evidence vetoes text fallback.
                    if visible_goal is not None and visible_goal.confidence >= 0.6:
                        return []
                    already_there = _destination(name, current[name], current, clause)
                    if already_there and already_there[0] == dest[0]:
                        # A centroid alone cannot certify a precision insertion;
                        # reobserve instead of issuing the same manipulation.
                        return []
                    seat, xyz, pose, support = dest
                    candidates.append(
                        Assignment(
                            name,
                            tuple(current[name].xyz),
                            seat,
                            xyz,
                            pose,
                            min(0.69, 0.8 * current[name].confidence),
                            order,
                            support,
                            "instruction",
                        )
                    )
        if len(candidates) != 1:
            return []
        support = candidates[0].support_class
        if support and (
            support not in current or (support in moved and support not in used)
        ):
            return []
        chosen = replace(candidates[0], instruction_clause=clause)
        if (
            chosen.source_class,
            chosen.seat_name,
            chosen.target_pose,
            chosen.support_class,
        ) not in done:
            assignments.append(chosen)
        used.add(chosen.source_class)
    return assignments
