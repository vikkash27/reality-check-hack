"""Exact bounded matching of named observed parts to mask-grounded goal slots."""
from itertools import combinations, product
import math
import re
from dataclasses import replace

from .goal_assignment import Assignment, SIZE, HEAD_WIDTH, _candidates


def _distance(a, b):
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)))


def _seat_matches(name, slot):
    family = name.split('_')[0]
    expected = slot.get('source_class', '')
    if expected.split('_')[0] != family:
        return False
    if expected in SIZE and expected != name:
        return False
    seat = slot['seat_name']
    if seat == 'tray' or seat.startswith('tray:'):
        return True
    if seat.startswith(('bore_m', 'hex_m')):
        metric = int(seat.split('_m')[1])
        if family == 'washer' and seat.startswith('bore_m'):
            outer_mm = {12: 24, 16: 30, 20: 37, 33: 60}[SIZE[name]]
            return slot.get('target_pose') == 'flat_over_bore' and outer_mm > metric + 2
        return ((family == 'bolt' and seat.startswith('bore_m'))
                or (family == 'nut' and seat.startswith('hex_m'))) and SIZE[name] == metric
    support = slot.get('support_class')
    if support not in SIZE or not support.startswith('bolt_'):
        return False
    diameter = SIZE[support]
    if family == 'nut':
        return SIZE[name] == diameter
    return family == 'washer' and diameter <= SIZE[name] + 1 < 1000 * HEAD_WIDTH[diameter]


def _hungarian(cost):
    """Rectangular Hungarian minimum assignment, one distinct column per row."""
    n, m = len(cost), len(cost[0]) if cost else 0
    if not n or n > m:
        return None
    u, v, assigned, way = [0.] * (n + 1), [0.] * (m + 1), [0] * (m + 1), [0] * (m + 1)
    for row in range(1, n + 1):
        assigned[0] = row
        column = 0
        minimum, visited = [math.inf] * (m + 1), [False] * (m + 1)
        while True:
            visited[column] = True
            active = assigned[column]
            delta, following = math.inf, 0
            for candidate in range(1, m + 1):
                if visited[candidate]:
                    continue
                residual = cost[active - 1][candidate - 1] - u[active] - v[candidate]
                if residual < minimum[candidate]:
                    minimum[candidate], way[candidate] = residual, column
                if minimum[candidate] < delta:
                    delta, following = minimum[candidate], candidate
            for candidate in range(m + 1):
                if visited[candidate]:
                    u[assigned[candidate]] += delta
                    v[candidate] -= delta
                else:
                    minimum[candidate] -= delta
            column = following
            if assigned[column] == 0:
                break
        while column:
            following = way[column]
            assigned[column] = assigned[following]
            column = following
    selected = [None] * n
    for column in range(1, m + 1):
        if assigned[column]:
            selected[assigned[column] - 1] = column - 1
    return selected


def _exact_match(rows, names, sources):
    forbidden = 1e12
    costs = []
    size_costs = []
    for _, slot, allowed in rows:
        metric = slot.get('metric_mm', SIZE.get(slot.get('source_class')))
        size_row, cost_row = [], []
        for name in names:
            difference = abs(SIZE[name] - metric) if metric is not None else 0.
            size_row.append(difference)
            distance = _distance(sources[name].xyz, slot['target_xyz'])
            cost_row.append(difference + 1e-9 * min(distance, 100.)
                            if name in allowed and _seat_matches(name, slot) else forbidden)
        costs.append(cost_row)
        size_costs.append(size_row)
    selected = _hungarian(costs)
    if selected is None or any(costs[i][j] >= forbidden for i, j in enumerate(selected)):
        return None
    return (sum(costs[i][j] for i, j in enumerate(selected)),
            tuple(names[j] for j in selected),
            sum(size_costs[i][j] for i, j in enumerate(selected)))


def build_goal_matching(text_plan, sources, goal_slots, *, excluded=()):
    """Return up to four Assignments and an explicit matching receipt.

    sources maps actual attached classes to localized Part instances. Each goal
    slot supplies seat_name, target_xyz, source_class, target_pose, confidence,
    and optional support_class, metric_mm and current_occupied. Callers derive
    these records from registered goal masks. Multiple tray slots are allowed.
    """
    receipt = {'matched': False, 'reason': 'no_complete_named_matching',
               'solver': 'hungarian', 'primary_cost': 'absolute_size_difference_mm',
               'spatial_tiebreak_weight': 1e-9}
    sources = {n: p for n, p in sources.items() if n in SIZE and p.confidence >= .4
               and len(p.views) >= 2 and all(math.isfinite(float(x)) for x in p.xyz)}
    blocked = set(excluded)
    for phrase in text_plan.exclusions:
        noun = re.search(r'\b(bolt|nut|washer)\b', phrase)
        if noun:
            blocked.update(_candidates(noun[1], phrase, sources, sources))
    # A stationary decoy can establish which object is smaller or larger.
    # Preserve it for comparison and exclude it from the actuator assignments.
    rank_context = sources
    sources = {n: p for n, p in sources.items() if n not in blocked}
    choices = []
    for clause_index, clause in enumerate(text_plan.clauses):
        if clause.source not in ('bolt', 'nut', 'washer'):
            continue
        allowed = set(_candidates(clause.source, clause.text, rank_context, rank_context)) - blocked
        candidates = []
        for slot_index, slot in enumerate(goal_slots):
            if slot.get('current_occupied') or slot.get('confidence', 0) < .4:
                continue
            if not any(_seat_matches(name, slot) for name in allowed):
                continue
            if clause.target == 'tray' and not slot['seat_name'].startswith('tray'):
                continue
            if clause.target == 'hole' and not slot['seat_name'].startswith('bore_m'):
                continue
            if clause.target == 'pocket' and not slot['seat_name'].startswith('hex_m'):
                continue
            candidates.append((slot_index, slot, allowed, clause_index))
        count = len(candidates) if clause.count is None else clause.count
        if not 1 <= count <= 4 or len(candidates) < count:
            return [], receipt
        choices.append(list(combinations(candidates, count)))
    if not choices:
        return [], receipt
    names = sorted(sources)
    best = None
    for groups in product(*choices):
        rows = [row for group in groups for row in group]
        if len(rows) > 4 or len({row[0] for row in rows}) != len(rows):
            continue
        fit = _exact_match([(i, slot, allowed) for i, slot, allowed, _ in rows], names, sources)
        if fit is not None and (best is None or fit[0] < best[0]):
            best = fit[0], fit[1], rows, fit[2]
    if best is None:
        return [], receipt
    cost, chosen, rows, size_difference = best
    assignments = []
    for name, (_, slot, _, clause_index) in zip(chosen, rows):
        clause = text_plan.clauses[clause_index]
        assignments.append(Assignment(name, tuple(sources[name].xyz), slot['seat_name'],
            tuple(slot['target_xyz']), slot.get('target_pose', 'any'),
            min(sources[name].confidence, slot['confidence']), clause_index,
            slot.get('support_class'), 'goal_mask_assignment', clause.text))
    def priority(assignment):
        if text_plan.ordered:
            return assignment.order
        if assignment.seat_name.startswith('tray'):
            return 3
        return {'bolt': 0, 'washer': 1, 'nut': 2}[assignment.source_class.split('_')[0]]
    assignments.sort(key=priority)
    if not text_plan.ordered:
        pending, assignments = assignments, []
        names_to_place = {a.source_class for a in pending}
        placed = set()
        while pending:
            ready = next((a for a in pending if a.support_class not in names_to_place
                          or a.support_class in placed), None)
            if ready is None:
                return [], dict(receipt, reason='cyclic_support_dependencies')
            pending.remove(ready)
            assignments.append(ready)
            placed.add(ready.source_class)
    positions = {a.source_class: i for i, a in enumerate(assignments)}
    if any(a.support_class in positions and positions[a.support_class] >= i
           for i, a in enumerate(assignments)):
        return [], dict(receipt, reason='explicit_order_conflicts_with_support_dependency')
    assignments = [replace(a, order=i) for i, a in enumerate(assignments)]
    receipt.update(matched=True, reason='complete_named_matching', total_size_difference_mm=size_difference, assignment_cost=cost,
                   selected=[a.source_class for a in assignments], excluded=sorted(blocked),
                   explicit_order=text_plan.ordered)
    return assignments, receipt
