"""Correct a singleton loose nut only with independent calibrated size evidence."""
import re
from .goal_assignment import _localize, _destination
from .metric_size import estimate_metric_size
from .perception import CLASSES
from .task_parser import parse_task_plan


def correct_singleton_nut(instruction, current_views, goal_views):
    """Return copied views and a receipt, or preserve the original views on abstention.

    The goal supplies a candidate identity. Current multiview metric silhouette
    evidence must independently identify that same nut before relabelling.
    """
    text = parse_task_plan(instruction)
    receipt = {'corrected': False, 'reason': 'ambiguous_named_nut'}
    clauses = [c for c in text.clauses if c.source == 'nut']
    if len(clauses) != 1 or clauses[0].count != 1 or text.exclusions:
        return current_views, receipt
    current, goals = _localize(current_views), _localize(goal_views)
    loose = [n for n in current if n.startswith('nut_')]
    target = [n for n in goals if n.startswith('nut_')]
    if len(loose) != 1 or len(target) != 1 or loose == target:
        return current_views, receipt
    old, desired = loose[0], target[0]
    explicit = re.search(r'\bm(\d+)\s+nut\b', clauses[0].text)
    if explicit and desired != 'nut_m' + explicit[1]:
        return current_views, receipt
    relation = _destination(desired, goals[desired], goals, 'pocket')
    if (relation is None or relation[0] != 'hex_m' + desired.split('_m')[1]
            or goals[desired].confidence < .7 or current[old].xyz[2] > .055
            or len(current[old].views) < 2):
        return current_views, receipt
    # A distinct same-family proposal in any camera vetoes singleton correction.
    for view in current_views.values():
        nuts = [d for d in view.get('detections', ()) if d['class_name'].startswith('nut_')]
        if len(nuts) > 1 or any(d['class_name'] != old for d in nuts):
            return current_views, receipt
    size = estimate_metric_size('nut', current[old].views, current[old].xyz)
    receipt.update(reason=size['reason'], metric_evidence=size)
    if size['identity'] != desired:
        return current_views, receipt
    corrected = {}
    for role, view in current_views.items():
        detections = []
        for detection in view.get('detections', ()):
            row = dict(detection)
            if row['class_name'] == old:
                row.update(class_name=desired, class_id=CLASSES.index(desired),
                           identity_evidence='current_multiview_metric_and_goal_pocket')
            detections.append(row)
        corrected[role] = dict(view, detections=detections)
    receipt.update(corrected=True, source=old, identity=desired,
                   seat=relation[0], reason='independently_measured_metric_match')
    return corrected, receipt
