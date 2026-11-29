"""Ground a singleton loose nut across views using its named goal pocket."""
import re
import cv2
import numpy as np
from .goal_assignment import _localize, _destination, _fit_rays
from .metric_size import NOMINAL_OUTER_M
from .perception import CLASSES
from .task_parser import parse_task_plan


def correct_singleton_nut(instruction, current_views, goal_views):
    text = parse_task_plan(instruction)
    receipt = {'corrected': False, 'reason': 'ambiguous_named_nut'}
    clauses = [c for c in text.clauses if c.source == 'nut']
    if len(clauses) != 1 or clauses[0].count != 1:
        return current_views, receipt
    if any(re.search(r'\bnut\b', phrase) for phrase in text.exclusions):
        return current_views, receipt
    goals = _localize(goal_views)
    targets = []
    explicit = re.search(r'\bm(\d+)\s+nut\b', clauses[0].text)
    for name, goal in goals.items():
        if not name.startswith('nut_') or goal.confidence < .7:
            continue
        if explicit and name != 'nut_m' + explicit[1]:
            continue
        relation = _destination(name, goal, goals, 'pocket')
        if relation and relation[0] == 'hex_m' + name.split('_m')[1]:
            targets.append((name, relation))
    if len(targets) != 1:
        return current_views, receipt
    desired, relation = targets[0]
    provisional, labels = {}, []
    views = 0
    for role, view in current_views.items():
        nuts = [d for d in view.get('detections', ())
                if d['class_name'].startswith('nut_') and d.get('confidence', 0) >= .35]
        if len(nuts) > 1:
            return current_views, dict(receipt, reason='multiple_current_nuts')
        if nuts and view.get('camera_from_fixture') is not None:
            views += 1
        labels.extend(d['class_name'] for d in nuts)
        detections = []
        for detection in view.get('detections', ()):
            row = dict(detection)
            if any(detection is nut for nut in nuts):
                row.update(class_name=desired, class_id=CLASSES.index(desired))
            detections.append(row)
        provisional[role] = dict(view, detections=detections)
    if views < 2 or not labels or all(name == desired for name in labels):
        return current_views, receipt
    part = _localize(provisional).get(desired)
    if part is None or len(part.views) < 2 or not -.005 <= part.xyz[2] <= .055:
        return current_views, dict(receipt, reason='family_triangulation_unresolved')
    if -.026 < part.xyz[0] < .13 and abs(part.xyz[1]) < .13:
        return current_views, dict(receipt, reason='source_not_loose_outside_fixture')
    fit = _fit_rays(part.views)
    if fit is None or fit[1].max() > .012:
        return current_views, dict(receipt, reason='current_rays_disagree')
    nominal = NOMINAL_OUTER_M['nut'][desired]
    fit = _fit_rays(part.views)
    if fit is None or fit[1].max() > .012:
        return current_views, dict(receipt, reason='current_rays_disagree')
    nominal = NOMINAL_OUTER_M['nut'][desired]
    extents = []
    for _, _, _, camera, mask in part.views:
        depth = float((np.asarray(camera['rotation']) @ part.xyz + camera['translation'])[2])
        contours, _ = cv2.findContours(np.asarray(mask, np.uint8), cv2.RETR_EXTERNAL,
                                      cv2.CHAIN_APPROX_SIMPLE)
        if not contours or depth <= 0:
            return current_views, receipt
        contour = max(contours, key=cv2.contourArea)
        extent = max(cv2.minAreaRect(contour)[1]) * depth / camera['focal']
        if not .65 * nominal <= extent <= 1.35 * nominal:
            return current_views, dict(receipt, reason='current_scale_incompatible')
        extents.append(float(extent))
    if max(extents) / min(extents) > 1.35:
        return current_views, dict(receipt, reason='current_scales_disagree')
    receipt.update(corrected=True, reason='singleton_family_and_goal_pocket',
                   source_labels=labels, identity=desired, seat=relation[0],
                   current_xyz=part.xyz.tolist(), current_views=len(part.views),
                   max_ray_residual_m=float(fit[1].max()), extents_m=extents,
                   nominal_across_flats_m=nominal)
    return provisional, receipt
