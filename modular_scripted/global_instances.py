"""Complete one-to-one three-camera association of metric same-class masks."""
from itertools import permutations, product

import cv2
import numpy as np

from .goal_assignment import Part, _fit_rays
from .observation_recovery import _mask_observation
from .optical_perception import DIRECTIONS, _models, _project_fixture, _ray

ROLES = ("wrist", "left", "right")


def _rows(views, name):
    groups = []
    for role in ROLES:
        view = views.get(role, {})
        camera = view.get("camera_from_fixture")
        if camera is None:
            return []
        rows = []
        for index, detection in enumerate(view.get("detections", ())):
            if detection["class_name"] != name or detection["confidence"] < .55:
                continue
            row = _mask_observation(role, index, detection, camera)
            if row is None:
                continue
            yy, xx = np.nonzero(detection["mask"])
            row["uv"] = np.array([xx.mean(), yy.mean()])
            row["hull"] = cv2.convexHull(np.column_stack((xx, yy)).astype(np.float32))
            rows.append(row)
        groups.append(rows)
    return groups


def _rays(rows, offsets=None):
    result = []
    for index, row in enumerate(rows):
        uv = row["uv"] if offsets is None else row["uv"] - offsets[index]
        eye, ray = _ray(uv, row["camera"])
        result.append((eye, ray, row["detection"]["confidence"], row["camera"], row["detection"]["mask"]))
    return result


def _scores(center, outlines, rows):
    errors, centroids = [], []
    for row in rows:
        pixels = _project_fixture(outlines + center, row["camera"])
        spans = np.ptp(pixels @ DIRECTIONS.T, axis=1)
        span = np.mean(abs(spans - row["spans"]) / np.maximum(4., row["spans"]), axis=1)
        hulls = [cv2.convexHull(p.astype(np.float32)) for p in pixels]
        areas = np.array([cv2.contourArea(h) for h in hulls])
        moments = [cv2.moments(h) for h in hulls]
        uv = np.array([[m["m10"] / max(1., m["m00"]), m["m01"] / max(1., m["m00"])] for m in moments])
        center_error = np.linalg.norm(uv - row["uv"], axis=1)
        area = abs(areas - row["area"]) / max(12., row["area"])
        errors.append(.65 * span + .20 * area + .15 * np.minimum(center_error / 5., 1.))
        centroids.append(uv)
    return np.asarray(errors), np.asarray(centroids)


def _hypothesis(rows, name, diagnostics=None, *, bound_only=False):
    report = {} if diagnostics is None else diagnostics
    def reject(reason, **values):
        report.update(abstention=reason, **values)
        return None
    initial = _fit_rays(_rays(rows))
    if initial is None:
        return reject("degenerate_rays")
    center = initial[0]
    report.update(initial_center=center.tolist(), ray_residuals_m=initial[1].tolist())
    if abs(center[0]) > .8 or abs(center[1]) > .8 or not -.012 < center[2] < .23:
        return reject("outside_observed_workspace")
    outlines = next(shape for label, shape in _models() if label == name)
    # Mask centroids need not be geometric body centres. Refine their common
    # metric position using the same CAD orientation in every camera.
    for _ in range(2):
        errors, centroids = _scores(center, outlines, rows)
        best = int(errors.mean(0).argmin())
        offsets = [uv[best] - _project_fixture(center, row["camera"])
                   for row, uv in zip(rows, centroids)]
        refined = _fit_rays(_rays(rows, offsets))
        if refined is None or np.linalg.norm(refined[0] - initial[0]) > .018:
            return reject("unsupported_centroid_refinement")
        center = refined[0]
    errors, centroids = _scores(center, outlines, rows)
    best = int(errors.mean(0).argmin())
    view_support = []
    for index, row in enumerate(rows):
        projected = _project_fixture(outlines[best] + center, row["camera"])
        hull = cv2.convexHull(projected.astype(np.float32))
        area = cv2.contourArea(hull)
        overlap, _ = cv2.intersectConvexConvex(hull, row["hull"])
        iou = overlap / max(1., area + row["area"] - overlap)
        residual = float(np.linalg.norm(centroids[index, best] - row["uv"]))
        # Registration is fitted on the fixture. Its angular uncertainty grows
        # at off-fixture sources; retain a capped three-sigma extrapolation gate.
        calibration=float(row["camera"].get("reprojection_rmse_px",0.))
        residual_limit=min(8., max(4.,3.*max(1.,calibration)*(1.+np.linalg.norm(center[:2])/.5)))
        invalid = (iou < .52 or residual > residual_limit) if not bound_only else (iou < .4 or residual > 8.)
        if invalid:
            return reject("projected_mask_disagreement", role=row["role"], hull_iou=float(iou), centroid_residual_px=residual, residual_limit_px=residual_limit,
                          refined_center=center.tolist(), shape_error=float(errors[:, best].mean()))
        view_support.append(dict(role=row["role"], detection_index=row["index"],
                                 hull_iou=float(iou), centroid_residual_px=residual, residual_limit_px=residual_limit,
                                 shape_error=float(errors[index, best])))
    error = float(errors[:, best].mean())
    if error > (.18 if bound_only else .16) or errors[:, best].max() > (.25 if bound_only else .22):
        return reject("inconsistent_metric_shape", error=error, per_view_errors=errors[:,best].tolist())
    # Geometry can veto a unanimous detector label. Ambiguous size rankings are
    # accepted only with independent three-view class consensus and good hulls.
    semantic = min(row["detection"]["confidence"] for row in rows)
    alternatives = []
    for other, shape in _models():
        if other == name or not other.startswith(name.split("_")[0] + "_"):
            continue
        other_error, _ = _scores(center, shape, rows)
        alternatives.append(float(other_error.mean(0).min()))
    size_margin = min(alternatives, default=1.) - error
    if size_margin < -.025 or (size_margin < .035 and semantic < .8):
        return reject("contradictory_size", size_margin=size_margin, semantic_confidence=float(semantic))
    uncertainty = 0.0
    if bound_only:
        uncertainty = .005 + 2. * float(initial[1].max())
        if uncertainty > .03:
            return reject("complement_bound_too_wide", uncertainty_m=uncertainty)
    report.update(bound_only=bound_only, position_uncertainty_m=uncertainty)
    return dict(center=center, error=error, size_margin=size_margin, bound_only=bound_only,
                position_uncertainty_m=uncertainty, views=view_support, rows=rows,
                semantic_confidence=float(semantic))


def associate_instances(views, name, *, diagnostics=None):
    """Return a complete metric partition or abstain; never reuse any mask."""
    from .instance_clause import Instance

    report = {} if diagnostics is None else diagnostics
    groups = _rows(views, name)
    counts = [len(group) for group in groups]
    report.update(name=name, counts=counts, candidates=[], solutions=[])
    if len(groups) != 3 or len(set(counts)) != 1 or not 2 <= counts[0] <= 3:
        report["abstention"] = "complete_equal_three_view_inventory_required"
        return []
    candidates = {}
    report["hypotheses"] = []
    for indices in product(range(counts[0]), repeat=3):
        rows = tuple(group[index] for group, index in zip(groups, indices))
        details = {"indices": indices}
        hypothesis = _hypothesis(rows, name, details)
        report["hypotheses"].append(details)
        if hypothesis is not None:
            candidates[indices] = hypothesis
            report["candidates"].append(dict(indices=indices, center=hypothesis["center"].tolist(),
                error=hypothesis["error"], size_margin=hypothesis["size_margin"], views=hypothesis["views"]))
    # With two objects, one unique, strongly supported triple determines the
    # remaining masks exactly. Its complement may bound a spatial selector,
    # but this weaker reconstruction is never a pickup target.
    if counts[0] == 2 and len(candidates) == 1:
        strong = next(iter(candidates))
        complement = tuple(1-index for index in strong)
        rows = tuple(group[index] for group,index in zip(groups,complement))
        details = {"indices": complement, "complement_of": strong}
        bounded = _hypothesis(rows, name, details, bound_only=True)
        report["bounded_complement"] = details
        if bounded is not None:
            candidates[complement] = bounded
    solutions = []
    for left in permutations(range(counts[0])):
        for right in permutations(range(counts[0])):
            keys = tuple((index, left[index], right[index]) for index in range(counts[0]))
            if any(key not in candidates for key in keys):
                continue
            chosen = [candidates[key] for key in keys]
            if any(np.linalg.norm(a["center"] - b["center"]) < .024
                   for index, a in enumerate(chosen) for b in chosen[index + 1:]):
                continue
            solutions.append((float(np.mean([h["error"] for h in chosen])), keys))
    solutions.sort()
    report["solutions"] = [dict(error=error, matches=keys) for error, keys in solutions]
    if not solutions or (len(solutions) > 1 and solutions[1][0] - solutions[0][0] < .035):
        report["abstention"] = "no_unique_complete_assignment"
        return []
    result = []
    for key in solutions[0][1]:
        chosen = candidates[key]
        part = Part(chosen["center"], min(chosen["semantic_confidence"], 1. - chosen["error"]), _rays(chosen["rows"]))
        result.append(Instance(name, part, chosen["rows"], chosen["position_uncertainty_m"],
                               not chosen["bound_only"]))
    return result


def association_diagnostics(views, name):
    report = {}
    associate_instances(views, name, diagnostics=report)
    return report
