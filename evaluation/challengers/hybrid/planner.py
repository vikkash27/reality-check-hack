"""Closed skill vocabulary and a deterministic parser for public task language."""
from dataclasses import dataclass
from enum import Enum
import re


class Skill(str, Enum):
    BOLT_TRAY = "bolt_to_tray"
    WASHER_TRAY = "washer_to_tray"
    BOLT_HOLE = "smaller_bolt_to_hole"
    NUT_POCKET = "nut_to_pocket"


@dataclass(frozen=True)
class Plan:
    skills: tuple[Skill, ...] = ()

    def as_dict(self):
        return {"skills": [skill.value for skill in self.skills]}


def parse_plan(payload):
    """Validate model output before any actuator can receive it."""
    if not isinstance(payload, dict) or set(payload) != {"skills"}:
        raise ValueError("expected an object containing only skills")
    values = payload["skills"]
    if not isinstance(values, list) or len(values) > 2:
        raise ValueError("expected zero, one or two skills")
    if any(not isinstance(value, str) for value in values):
        raise ValueError("expected skill names as strings")
    skills = tuple(Skill(value) for value in values)
    if len(skills) == 2 and set(skills) != {Skill.BOLT_HOLE, Skill.NUT_POCKET}:
        raise ValueError("unsupported skill combination")
    return Plan(skills)


# Match complete imperatives. A word such as "tray" may be a spatial reference
# in fixture instructions, or a forbidden destination in a negative imperative.
_TRAY = re.compile(
    r"(?:pick up (?:the|a) (?P<picked>bolt|washer) and (?:put|place) it"
    r"|(?:put|place|drop|move|set|carry|transfer) (?:the|a) (?P<moved>bolt|washer))"
    r"(?: down| over)? (?:in|into|to) the tray"
)
_BOLT = (r"(?:the (?:smaller|shorter) bolt|the smaller of the two bolts|the bolt nearer the tray) "
         r"(?:in|into) (?:the hole that matches its size|its matching hole|its hole)")
_NUT = r"the nut (?:in|into) (?:the hex pocket that matches its size|its matching hex pocket|its hex pocket)"
_VERB = r"(?:(?:insert|seat|put|place) )"
_JOIN = r"(?: then | and )(?:then )?"
_FIXTURE_FORWARD = re.compile(_VERB + _BOLT + _JOIN + _VERB + "?" + _NUT)
_FIXTURE_REVERSE = re.compile(_VERB + _NUT + _JOIN + _VERB + "?" + _BOLT)


def plan_instruction(instruction):
    words = " ".join(instruction.lower().rstrip(" .!?").replace(",", " ").split())
    match = _TRAY.fullmatch(words)
    if match:
        part = match["picked"] or match["moved"]
        return Plan((Skill.BOLT_TRAY if part == "bolt" else Skill.WASHER_TRAY,))
    if _FIXTURE_FORWARD.fullmatch(words):
        return Plan((Skill.BOLT_HOLE, Skill.NUT_POCKET))
    if _FIXTURE_REVERSE.fullmatch(words):
        return Plan((Skill.NUT_POCKET, Skill.BOLT_HOLE))
    return Plan()
