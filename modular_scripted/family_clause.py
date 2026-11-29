"""Conservative independent-family recovery after complete-plan abstention.

This does not repair missing size identity or invent a seat. Each selected clause
must independently pass the existing RGB/landmark assignment resolver.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace

from .goal_assignment import infer_assignments, normalize_pick_place

PART = re.compile(r'\b(bolt|washer|nut)\b')
UNSAFE = re.compile(
    r"\b(not|never|avoid|except|without|leave|ignore|decoy|untouched|instead|unless|until|"
    r"before|after|while|simultaneously|both|each|other|another|remaining|same|either|"
    r"neither|through|over|under|onto|around|stack|shank|post|peg|stud|between)\b|n['’]t"
)

@dataclass(frozen=True)
class FamilyClauses:
    clauses: tuple[str, ...]
    families: tuple[str, ...]
    ordered: bool


def independent_family_clauses(instruction):
    """Accept a narrow conjunction of direct seat operations on distinct families."""
    if not isinstance(instruction, str) or UNSAFE.search(instruction.lower()):
        return None
    text = instruction.lower().strip()
    # Match the resolver's existing single-subject pick-and-place normalization.
    text = normalize_pick_place(text)
    if re.search(r'\b(it|them|these|those|on top of)\b', text):
        return None
    clauses = tuple(re.split(r'\s*,?\s*\b(?:and then|then|and)\b\s*', text))
    if not 2 <= len(clauses) <= 3:
        return None
    families = []
    for clause in clauses:
        nouns = PART.findall(clause)
        if len(nouns) != 1 or not re.search(r'\b(put|place|seat|insert|move|drop|set|carry)\b', clause):
            return None
        family = nouns[0]
        # Stacking, washer-over-bore and shared-support tasks remain atomic.
        kinds = re.findall(r'\b(tray|pocket|recess|hole|bore)\b', clause)
        if not kinds or len(set(kinds)) != 1:
            return None
        kind = kinds[0]
        if family == 'washer' and kind != 'tray':
            return None
        if family == 'nut' and kind not in ('tray', 'pocket', 'recess'):
            return None
        if family == 'bolt' and kind not in ('tray', 'hole', 'bore'):
            return None
        if re.search(r'\b(on|against|beside|behind|beside|together)\b', clause):
            return None
        families.append(family)
    if len(set(families)) != len(families):
        return None
    return FamilyClauses(clauses, tuple(families), bool(re.search(r'\bthen\b', text)))


def resolve_independent_clauses(spec, current_views, goal_views, *, attempted=(), confirmed=()):
    """Return only independently grounded, pending clauses in a legal order."""
    blocked = set(attempted) | set(confirmed)
    remaining = [i for i in range(len(spec.clauses)) if i not in blocked]
    if spec.ordered:
        # An attempted but unconfirmed prefix is a dependency barrier.
        first = next((i for i in range(len(spec.clauses)) if i not in confirmed), None)
        remaining = [first] if first is not None and first not in attempted else []
    result = []
    for index in remaining:
        plan = infer_assignments(spec.clauses[index], current_views, goal_views)
        if len(plan) != 1:
            if spec.ordered:
                break
            continue
        assignment = plan[0]
        if assignment.support_class is not None or assignment.seat_name.startswith('on:'):
            continue
        if assignment.source_class.split('_')[0] != spec.families[index]:
            continue
        result.append((index, replace(assignment, order=index, instruction_clause=spec.clauses[index])))
    # Direct pocket/bore operations on distinct families cannot share a seat.
    seats = [a.seat_name for _, a in result if a.seat_name != 'tray']
    return [] if len(set(seats)) != len(seats) else result
