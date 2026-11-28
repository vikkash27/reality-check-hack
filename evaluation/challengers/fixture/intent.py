"""Transferable language/goal router for Reality Check fastener manipulation.

Produces a typed 1- or 2-step plan over reusable ``acquire -> place(part, seat)``
skills from natural-language instructions alone (plus an optional explicit textual
``scene_description`` for offline text-benchmark evaluation).

Design invariants:
- Never infers objects, seats, or order from seeds, task IDs, episode IDs, or
  privileged simulator state.
- Distinguishes destination seats from spatial references and source locations.
- Preserves requested execution order (including ``before``/``after``/``then``
  and mention order for unordered two-step instructions).
- Abstains on negation, unsupported part/seat combinations, incomplete actions,
  or ambiguous choices, and requests pixel-based disambiguation on underspecified
  spatial or generic part references (such as ``left``/``right`` or ``the part``).
- Reuses the existing ``hybrid.planner.Skill`` enum and exposes a clear
  compatibility mapping for the root policy router.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import re
from typing import Any, Mapping

try:
    from evaluation.challengers.hybrid.planner import Plan as LegacyPlan, Skill
except ImportError:  # Exported candidate layout places `hybrid` at top level.
    from hybrid.planner import Plan as LegacyPlan, Skill


class Part(str, Enum):
    BOLT = "bolt"
    WASHER = "washer"
    NUT = "nut"
    UNKNOWN = "unknown"


class PartSelector(str, Enum):
    NONE = "none"
    SMALLER = "smaller"
    LARGER = "larger"
    MEDIUM = "medium"
    M16 = "m16"
    M24 = "m24"
    M30 = "m30"
    M33 = "m33"
    M36 = "m36"
    NEARER_TRAY = "nearer_tray"
    FARTHER_TRAY = "farther_tray"
    NEARER_FIXTURE = "nearer_fixture"
    LEFT = "left"
    RIGHT = "right"
    OTHER = "other"


class Seat(str, Enum):
    TRAY = "tray"
    BORE_M16 = "bore_m16"
    HEX_M30 = "hex_m30"


class RoutingStatus(str, Enum):
    RESOLVED = "resolved"
    NEEDS_PIXEL_DISAMBIGUATION = "needs_pixel_disambiguation"
    AMBIGUOUS = "ambiguous"
    NEGATED = "negated"
    UNSUPPORTED = "unsupported"


class RouteFamily(str, Enum):
    TRAY_BASELINE = "tray_baseline"
    FIXTURE = "fixture"
    MIXED = "mixed"
    COMPOSITIONAL_ONLY = "compositional_only"
    ABSTAIN = "abstain"


# Compatibility mappings for the existing root policy routers (HybridPolicy / FixturePolicy).
LEGACY_SKILL_MAP: dict[tuple[Part, Seat], Skill] = {
    (Part.BOLT, Seat.TRAY): Skill.BOLT_TRAY,
    (Part.WASHER, Seat.TRAY): Skill.WASHER_TRAY,
    (Part.BOLT, Seat.BORE_M16): Skill.BOLT_HOLE,
    (Part.NUT, Seat.HEX_M30): Skill.NUT_POCKET,
}

CANONICAL_ROUTER_INSTRUCTIONS: dict[Skill, str] = {
    Skill.BOLT_TRAY: "Put the bolt in the tray.",
    Skill.WASHER_TRAY: "Put the washer in the tray.",
    Skill.BOLT_HOLE: "Insert the smaller bolt into its matching hole.",
    Skill.NUT_POCKET: "Seat the nut in its matching hex pocket.",
}

ROUTE_FAMILY_BY_SKILL: dict[Skill, RouteFamily] = {
    Skill.BOLT_TRAY: RouteFamily.TRAY_BASELINE,
    Skill.WASHER_TRAY: RouteFamily.TRAY_BASELINE,
    Skill.BOLT_HOLE: RouteFamily.FIXTURE,
    Skill.NUT_POCKET: RouteFamily.FIXTURE,
}

_VALID_PAIR_SELECTORS: dict[tuple[Part, Seat], frozenset[PartSelector]] = {
    (Part.BOLT, Seat.TRAY): frozenset({
        PartSelector.NONE,
        PartSelector.M30,
        PartSelector.SMALLER,
        PartSelector.M16,
        PartSelector.LARGER,
        PartSelector.M24,
        PartSelector.MEDIUM,
    }),
    (Part.WASHER, Seat.TRAY): frozenset({
        PartSelector.NONE,
        PartSelector.M33,
    }),
    (Part.NUT, Seat.TRAY): frozenset({
        PartSelector.NONE,
        PartSelector.M30,
    }),
    (Part.BOLT, Seat.BORE_M16): frozenset({
        PartSelector.NONE,
        PartSelector.SMALLER,
        PartSelector.M16,
        PartSelector.NEARER_TRAY,
    }),
    (Part.NUT, Seat.HEX_M30): frozenset({
        PartSelector.NONE,
        PartSelector.M30,
    }),
}

_LEGACY_ALLOWED_SELECTORS: dict[Skill, frozenset[PartSelector]] = {
    Skill.BOLT_TRAY: frozenset({PartSelector.NONE, PartSelector.M30}),
    Skill.WASHER_TRAY: frozenset({PartSelector.NONE, PartSelector.M33}),
    Skill.BOLT_HOLE: frozenset({
        PartSelector.NONE,
        PartSelector.SMALLER,
        PartSelector.M16,
        PartSelector.NEARER_TRAY,
    }),
    Skill.NUT_POCKET: frozenset({PartSelector.NONE, PartSelector.M30}),
}

_VISUAL_DISAMBIGUATION_SELECTORS: frozenset[PartSelector] = frozenset({
    PartSelector.LEFT,
    PartSelector.RIGHT,
    PartSelector.FARTHER_TRAY,
    PartSelector.NEARER_FIXTURE,
    PartSelector.OTHER,
})

_VISUAL_GROUNDING_SELECTORS: frozenset[PartSelector] = frozenset({
    PartSelector.SMALLER,
    PartSelector.LARGER,
    PartSelector.MEDIUM,
    PartSelector.NEARER_TRAY,
    PartSelector.FARTHER_TRAY,
    PartSelector.NEARER_FIXTURE,
    PartSelector.LEFT,
    PartSelector.RIGHT,
})


def map_step_to_legacy_skill(
    part: Part,
    seat: Seat,
    selector: PartSelector = PartSelector.NONE,
) -> Skill | None:
    """Map a typed (part, seat, selector) step to an existing ``Skill`` enum if compatible."""
    skill = LEGACY_SKILL_MAP.get((part, seat))
    if skill is None:
        return None
    if selector not in _LEGACY_ALLOWED_SELECTORS[skill]:
        return None
    return skill


@dataclass(frozen=True)
class SkillStep:
    """One reusable ``acquire -> place(part, seat)`` skill step."""

    part: Part
    seat: Seat
    selector: PartSelector = PartSelector.NONE
    acquire: str = "acquire"
    place: str = "place"
    legacy_skill: Skill | None = None
    requires_visual_grounding: bool = False
    visual_cue: str | None = None
    source_clause: str = ""

    @property
    def phases(self) -> tuple[str, str]:
        return (self.acquire, self.place)

    def as_dict(self) -> dict[str, Any]:
        return {
            "phases": [self.acquire, self.place],
            "part": self.part.value,
            "seat": self.seat.value,
            "selector": self.selector.value,
            "legacy_skill": self.legacy_skill.value if self.legacy_skill is not None else None,
            "requires_visual_grounding": self.requires_visual_grounding,
            "visual_cue": self.visual_cue,
            "source_clause": self.source_clause,
        }


@dataclass(frozen=True)
class DecoyConstraint:
    """A part or part-seat pairing explicitly excluded from placement."""

    part: Part
    selector: PartSelector = PartSelector.NONE
    forbidden_seats: tuple[Seat, ...] = ()
    source_clause: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "part": self.part.value,
            "selector": self.selector.value,
            "forbidden_seats": [seat.value for seat in self.forbidden_seats],
            "source_clause": self.source_clause,
        }


@dataclass(frozen=True)
class DisambiguationRequest:
    """Structured request for camera/pixel-based disambiguation before acting."""

    reason: str
    part: Part = Part.UNKNOWN
    selector: PartSelector = PartSelector.NONE
    seat: Seat | None = None
    cue: str = ""
    source_clause: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "reason": self.reason,
            "part": self.part.value,
            "selector": self.selector.value,
            "seat": self.seat.value if self.seat is not None else None,
            "cue": self.cue,
            "source_clause": self.source_clause,
        }


@dataclass(frozen=True)
class RouterCompatibility:
    """Clear compatibility projection for the root policy router."""

    route: RouteFamily
    legacy_skills: tuple[Skill, ...] = ()
    step_legacy_skills: tuple[Skill | None, ...] = ()
    canonical_instructions: tuple[str, ...] = ()
    executable_in_legacy_router: bool = False
    ordered: bool = False
    reason: str | None = None

    def to_legacy_plan(self) -> LegacyPlan:
        return LegacyPlan(self.legacy_skills)

    def as_dict(self) -> dict[str, Any]:
        return {
            "route": self.route.value,
            "legacy_skills": [s.value for s in self.legacy_skills],
            "step_legacy_skills": [s.value if s is not None else None for s in self.step_legacy_skills],
            "canonical_instructions": list(self.canonical_instructions),
            "executable_in_legacy_router": self.executable_in_legacy_router,
            "ordered": self.ordered,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class IntentPlan:
    """Typed compositional routing plan returned by ``route_instruction``."""

    status: RoutingStatus
    steps: tuple[SkillStep, ...] = ()
    ordered: bool = False
    decoys: tuple[DecoyConstraint, ...] = ()
    disambiguation: tuple[DisambiguationRequest, ...] = ()
    reason: str | None = None
    instruction: str = ""

    @property
    def ok(self) -> bool:
        return self.status is RoutingStatus.RESOLVED and bool(self.steps)

    @property
    def needs_pixel_disambiguation(self) -> bool:
        return self.status is RoutingStatus.NEEDS_PIXEL_DISAMBIGUATION

    @property
    def legacy_skills(self) -> tuple[Skill, ...]:
        return self.router_compatibility().legacy_skills

    def to_legacy_plan(self) -> LegacyPlan:
        return self.router_compatibility().to_legacy_plan()

    def router_compatibility(self) -> RouterCompatibility:
        return to_router_dispatch(self)

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "steps": [step.as_dict() for step in self.steps],
            "ordered": self.ordered,
            "decoys": [decoy.as_dict() for decoy in self.decoys],
            "disambiguation": [req.as_dict() for req in self.disambiguation],
            "reason": self.reason,
            "router_compatibility": self.router_compatibility().as_dict(),
        }


def to_router_dispatch(plan: IntentPlan) -> RouterCompatibility:
    """Project a typed ``IntentPlan`` onto the root policy router's compatibility surface."""
    if not plan.ok:
        return RouterCompatibility(
            route=RouteFamily.ABSTAIN,
            ordered=plan.ordered,
            reason=plan.reason or plan.status.value,
        )

    step_skills = tuple(step.legacy_skill for step in plan.steps)
    if any(skill is None for skill in step_skills):
        missing = [
            f"{step.part.value}->{step.seat.value}({step.selector.value})"
            for step in plan.steps
            if step.legacy_skill is None
        ]
        return RouterCompatibility(
            route=RouteFamily.COMPOSITIONAL_ONLY,
            legacy_skills=(),
            step_legacy_skills=step_skills,
            canonical_instructions=(),
            executable_in_legacy_router=False,
            ordered=plan.ordered,
            reason="no_legacy_skill_for:" + ",".join(missing),
        )

    concrete = tuple(skill for skill in step_skills if skill is not None)
    if len(concrete) == 1:
        skill = concrete[0]
        return RouterCompatibility(
            route=ROUTE_FAMILY_BY_SKILL[skill],
            legacy_skills=concrete,
            step_legacy_skills=step_skills,
            canonical_instructions=(CANONICAL_ROUTER_INSTRUCTIONS[skill],),
            executable_in_legacy_router=True,
            ordered=plan.ordered,
            reason=None,
        )

    if len(concrete) == 2 and set(concrete) == {Skill.BOLT_HOLE, Skill.NUT_POCKET}:
        return RouterCompatibility(
            route=RouteFamily.FIXTURE,
            legacy_skills=concrete,
            step_legacy_skills=step_skills,
            canonical_instructions=tuple(CANONICAL_ROUTER_INSTRUCTIONS[s] for s in concrete),
            executable_in_legacy_router=True,
            ordered=plan.ordered,
            reason=None,
        )

    return RouterCompatibility(
        route=RouteFamily.MIXED,
        legacy_skills=(),
        step_legacy_skills=step_skills,
        canonical_instructions=tuple(CANONICAL_ROUTER_INSTRUCTIONS[s] for s in concrete),
        executable_in_legacy_router=False,
        ordered=plan.ordered,
        reason="unsupported_legacy_two_step_combination",
    )


# ---------------------------------------------------------------------------
# Linguistic normalization, clause splitting, and structured role extraction
# ---------------------------------------------------------------------------

_CONTRACTIONS = (
    (re.compile(r"\bdon['’]t\b"), "do not"),
    (re.compile(r"\bdoesn['’]t\b"), "does not"),
    (re.compile(r"\bwon['’]t\b"), "will not"),
    (re.compile(r"\bcan['’]t\b"), "can not"),
    (re.compile(r"\bcannot\b"), "can not"),
    (re.compile(r"\bshouldn['’]t\b"), "should not"),
    (re.compile(r"\bnever\b"), "do not"),
)

_QUESTION_START = re.compile(
    r"^(?:is|are|was|were|do|does|did|can|could|would|will|should|where|what|which|how|why|who)\b"
)
_CONDITIONAL_START = re.compile(r"^(?:if|whether|unless|maybe|perhaps)\b")

_ACQUIRE_VERB_RE = (
    r"(?:pick(?:ing)?\s+up|grab(?:bing)?|grasp(?:ing)?|take|taking|lift(?:ing)?|"
    r"collect(?:ing)?|fetch(?:ing)?|get(?:ting)?|acquire|acquiring)"
)
_PLACE_VERB_RE = (
    r"(?:put(?:ting)?|place|placing|drop(?:ping)?|move|moving|set(?:ting)?|"
    r"carry|carrying|transfer(?:ring)?|bring(?:ing)?|deliver(?:ing)?|deposit(?:ing)?|"
    r"insert(?:ing)?|seat(?:ing)?|stand(?:ing)?|push(?:ing)?|slide|sliding|"
    r"fit(?:ting)?|load(?:ing)?|position(?:ing)?|install(?:ing)?|lower(?:ing)?|"
    r"align(?:ing)?)"
)
_DECOY_VERB_RE = (
    r"(?:leave|leaving|keep|keeping|ignore|ignoring|skip(?:ping)?|avoid(?:ing)?)"
)
_NEG_ACTION_VERB_RE = (
    r"(?:move|moving|put(?:ting)?|place|placing|drop(?:ping)?|insert(?:ing)?|"
    r"seat(?:ing)?|stand(?:ing)?|touch(?:ing)?|disturb(?:ing)?|knock(?:ing)?|"
    r"pick(?:ing)?\s+up|grab(?:bing)?|grasp(?:ing)?|take|taking|transfer(?:ring)?|"
    r"carry|carrying|set(?:ting)?|lift(?:ing)?|align(?:ing)?|push(?:ing)?|fit(?:ting)?)"
)

_RELEASE_TAIL_RE = re.compile(
    r"^(?:release(?:\s+it)?|let\s+(?:it\s+)?go|let\s+go(?:\s+of\s+it)?|open\s+(?:the\s+)?gripper)$"
)

_ORDER_PREFIX_RE = re.compile(
    r"^(?:(?:first(?:ly)?|1\.?|step\s*1)\s*,?\s*|(?P<seq>then|next|second(?:ly)?|afterwards?|finally|2\.?|step\s*2)\s*,?\s*)"
)

_ACQUIRE_FUSE_RE = re.compile(
    rf"^(?P<acq>{_ACQUIRE_VERB_RE})\s+(?P<obj>.+?)\s*(?:,\s*|\s+)"
    rf"(?:(?:and\s+)?then|and)\s+(?P<verb>{_PLACE_VERB_RE})\s+it\b(?P<rest>.*)$"
)

_INLINE_WITHOUT_RE = re.compile(
    rf"\bwithout\s+(?P<verb>{_NEG_ACTION_VERB_RE})\s+(?P<body>.+)$"
)
_INLINE_LEAVING_RE = re.compile(
    r"(?:,\s*|\s+)(?:while\s+)?leaving\s+(?P<body>.+)$"
)
_INLINE_NOT_BETWEEN_RE = re.compile(
    r",\s*not\s+(?P<neg>[^,]+?)\s*,\s*"
)
_INLINE_NOT_END_RE = re.compile(
    r",\s*not\s+(?P<neg>[^,]+)$"
)
_INLINE_RATHER_THAN_RE = re.compile(
    r"\s+(?:rather\s+than|instead\s+of)\s+(?P<neg>.+?)(?=\s+(?:into|in|inside|within|to|onto|with)\b|$)"
)
_INLINE_RATHER_THAN_END_RE = re.compile(
    r"\s+(?:rather\s+than|instead\s+of)\s+(?P<neg>.+)$"
)

# Preposition tokens that mark a destination seat, ordered longest-first.
_DEST_PREPS_GENERAL = (
    "head-up into",
    "head-up in",
    "head up into",
    "head up in",
    "upright into",
    "upright in",
    "squarely into",
    "squarely in",
    "straight into",
    "straight in",
    "flat into",
    "flat in",
    "down into",
    "down in",
    "back into",
    "back in",
    "over to",
    "inside of",
    "inside",
    "within",
    "into",
    "onto",
    "in",
    "to",
)

# Spatial reference / source prepositions that MUST NOT be mistaken for destinations.
_NON_DEST_PREP_PREFIXES = (
    "nearer to",
    "nearest to",
    "closer to",
    "closest to",
    "next to",
    "adjacent to",
    "to the left of",
    "to the right of",
    "to the left",
    "to the right",
    "prior to",
    "relative to",
    "parallel to",
    "perpendicular to",
    "in front of",
    "out of",
    "away from",
    "off of",
    "farther from",
    "further from",
    "farthest from",
    "furthest from",
    "on the left side of",
    "on the right side of",
    "on the left",
    "on the right",
    "nearer",
    "nearest",
    "beside",
    "near",
    "behind",
    "from",
    "off",
)

_HOVER_OR_PROXIMITY_DEST_RE = re.compile(
    r"\b(?:above|over|under|underneath|below|on\s+top\s+of|next\s+to|near|beside|behind|in\s+front\s+of|on)\s+"
    r"(?:the|its|a|an)\s+(?:tray|hole|bore|pocket|hex\s+pocket|bolt|washer|nut|fixture|table|bench|desk|surface)\b"
)

_UNSUPPORTED_DEST_NOUN_RE = re.compile(
    r"\b(?:table|bench|desk|surface|floor|mat|bolt|washer|nut|gripper|hand|bin|box|shelf)\b"
)

_UNSUPPORTED_PART_NOUN_RE = re.compile(
    r"\b(?:screw|screwdriver|block|cube|cylinder|peg|pin|nail|wrench|tool|plate|bracket|rod|bar|ring|disk|disc|collar|rivet)\b"
)

_PLURAL_UNQUALIFIED_PART_RE = re.compile(
    r"\b(?:both|all|two|three|multiple|several)\s+(?:of\s+the\s+)?(?:bolts?|washers?|nuts?|parts?|items?|pieces?|fasteners?)\b"
    r"|\b(?:the|these|those)\s+(?:bolts|washers|nuts|parts|items|pieces|fasteners)\b"
)

_NEG_CLAUSE_START_RE = re.compile(
    rf"^(?:do\s+not|does\s+not|will\s+not|should\s+not|can\s+not|don't)\s+(?P<verb>{_NEG_ACTION_VERB_RE})\b(?P<rest>.*)$"
)
_DECOY_CLAUSE_START_RE = re.compile(
    rf"^(?P<verb>{_DECOY_VERB_RE})\b(?P<rest>.*)$"
)

_SOURCE_PHRASE_RE = re.compile(
    r"\b(?:out\s+of|away\s+from|off\s+of|off|from)\s+(?:the\s+|its\s+|a\s+|an\s+)?"
    r"(?:matching\s+)?(?:m16|m24|m30|m33|m36)?\s*(?:hex\s+)?(?:table|bench|desk|surface|tray|hole|bore|pocket|fixture)\b"
)


@dataclass(frozen=True)
class _ParsedPart:
    part: Part
    selector: PartSelector
    cue: str = ""
    plural_ambiguous: bool = False
    unsupported_part: bool = False
    is_pronoun: bool = False


@dataclass(frozen=True)
class _ParsedSeat:
    seat: Seat | None
    unsupported_reason: str | None = None
    needs_pixel_reason: str | None = None
    cue: str = ""
    is_pronoun: bool = False


@dataclass(frozen=True)
class _ParsedClause:
    kind: str  # "placement" | "decoy" | "negated_seat" | "release" | "error"
    steps: tuple[SkillStep, ...] = ()
    decoys: tuple[DecoyConstraint, ...] = ()
    disambiguation: tuple[DisambiguationRequest, ...] = ()
    status: RoutingStatus = RoutingStatus.RESOLVED
    reason: str | None = None
    ordered_hint: bool = False
    raw: str = ""


def _normalize(text: str) -> str:
    text = text.replace("×", "x").replace("—", " ").replace("–", " ").replace("’", "'")
    text = text.strip().lower()
    for pattern, repl in _CONTRACTIONS:
        text = pattern.sub(repl, text)
    text = re.sub(r"\s+", " ", text)
    return text


def _strip_polite_prefix(text: str) -> str:
    text = re.sub(r"^(?:please|kindly)\s+", "", text)
    text = re.sub(r",?\s*please$", "", text)
    return text.strip()


def _parse_part_phrase(phrase: str) -> _ParsedPart:
    cleaned = _SOURCE_PHRASE_RE.sub(" ", phrase).strip(" ,.")
    cleaned = re.sub(r"\s+", " ", cleaned)
    if cleaned in {"it", "them", "that", "this"}:
        return _ParsedPart(Part.UNKNOWN, PartSelector.NONE, is_pronoun=True)

    # Remove leading restrictive focus word ("only the nut", "just the bolt").
    cleaned = re.sub(r"^(?:only|just)\s+", "", cleaned).strip()

    # Handle "the flats of the nut" -> treat as nut.
    cleaned = re.sub(r"^(?:the\s+)?flats\s+of\s+", "", cleaned).strip()

    # Check explicit unsupported non-fastener nouns.
    if _UNSUPPORTED_PART_NOUN_RE.search(cleaned):
        return _ParsedPart(Part.UNKNOWN, PartSelector.OTHER, cue=cleaned, unsupported_part=True)

    # Check plural ambiguity unless part of "the smaller/shorter/larger of the two bolts".
    singular_superlative = bool(
        re.search(r"\b(?:smaller|shorter|larger|bigger|longer|taller|left|right)\s+(?:one\s+)?of\s+the\s+(?:two\s+)?(?:bolts|washers|nuts)\b", cleaned)
    )
    if not singular_superlative and _PLURAL_UNQUALIFIED_PART_RE.search(cleaned):
        return _ParsedPart(Part.UNKNOWN, PartSelector.OTHER, cue=cleaned, plural_ambiguous=True)

    # Extract part kind.
    part = Part.UNKNOWN
    has_bolt = bool(re.search(r"\bbolts?\b", cleaned))
    has_washer = bool(re.search(r"\bwashers?\b", cleaned))
    has_nut = bool(re.search(r"\bnuts?\b", cleaned))
    part_hits = sum((has_bolt, has_washer, has_nut))
    if part_hits > 1:
        return _ParsedPart(Part.UNKNOWN, PartSelector.OTHER, cue=cleaned, plural_ambiguous=True)
    if has_bolt:
        part = Part.BOLT
    elif has_washer:
        part = Part.WASHER
    elif has_nut:
        part = Part.NUT
    elif re.search(r"\b(?:part|parts|item|piece|object|fastener|one)\b", cleaned):
        part = Part.UNKNOWN
    else:
        return _ParsedPart(Part.UNKNOWN, PartSelector.OTHER, cue=cleaned, unsupported_part=True)

    # Extract part selector (size, ISO spec, or spatial reference).
    selector = PartSelector.NONE
    cue = ""

    if re.search(r"\bm16(?:x50)?\b", cleaned):
        selector, cue = PartSelector.M16, "m16"
    elif re.search(r"\bm24(?:x70)?\b", cleaned):
        selector, cue = PartSelector.M24, "m24"
    elif re.search(r"\bm30(?:x100)?\b", cleaned):
        selector, cue = PartSelector.M30, "m30"
    elif re.search(r"\bm33\b", cleaned):
        selector, cue = PartSelector.M33, "m33"
    elif re.search(r"\bm36\b", cleaned):
        selector, cue = PartSelector.M36, "m36"

    if re.search(r"\b(?:on\s+the\s+left(?:\s+side)?|to\s+the\s+left|leftmost|left-hand|left)\b", cleaned):
        selector, cue = PartSelector.LEFT, "left"
    elif re.search(r"\b(?:on\s+the\s+right(?:\s+side)?|to\s+the\s+right|rightmost|right-hand|right)\b", cleaned):
        selector, cue = PartSelector.RIGHT, "right"
    elif re.search(r"\b(?:nearer|nearest|closer|closest)\s+(?:to\s+)?(?:the\s+)?tray\b", cleaned):
        selector, cue = PartSelector.NEARER_TRAY, "nearer_tray"
    elif re.search(r"\b(?:farther|further|farthest|furthest)\s+(?:from\s+)?(?:the\s+)?tray\b", cleaned):
        selector, cue = PartSelector.FARTHER_TRAY, "farther_tray"
    elif re.search(
        r"\b(?:next\s+to|nearer|nearest|closer|closest|near|beside|by|adjacent\s+to|in\s+front\s+of|behind)\s+"
        r"(?:the\s+|its\s+)?(?:hex\s+)?(?:hole|bore|pocket|fixture|tray)\b",
        cleaned,
    ):
        m = re.search(
            r"\b(?:next\s+to|nearer|nearest|closer|closest|near|beside|by|adjacent\s+to|in\s+front\s+of|behind)\s+"
            r"(?:the\s+|its\s+)?(?:hex\s+)?(?:hole|bore|pocket|fixture|tray)\b",
            cleaned,
        )
        selector = PartSelector.NEARER_FIXTURE
        cue = m.group(0) if m else "nearer_fixture"
    elif selector is PartSelector.NONE:
        if re.search(r"\b(?:smaller|shorter|small|short|little|tiny)\b", cleaned):
            selector, cue = PartSelector.SMALLER, "smaller"
        elif re.search(r"\b(?:larger|bigger|longer|taller|large|big|long|tall)\b", cleaned):
            selector, cue = PartSelector.LARGER, "larger"
        elif re.search(r"\b(?:medium|middle)\b", cleaned):
            selector, cue = PartSelector.MEDIUM, "medium"

    return _ParsedPart(part=part, selector=selector, cue=cue)


def _strip_seat_spatial_modifiers(dest_phrase: str) -> tuple[str, str | None]:
    """Separate the head destination noun from trailing spatial modifiers.

    Example: ``the hole near the tray`` -> head ``the hole``, ref ``near the tray``.
    """
    m = re.search(
        r"\b(?:nearer(?:\s+to)?|nearest(?:\s+to)?|closer\s+to|closest\s+to|"
        r"farther\s+from|further\s+from|next\s+to|beside|near|adjacent\s+to|"
        r"in\s+front\s+of|behind)\s+.+$",
        dest_phrase,
    )
    if m:
        return dest_phrase[: m.start()].strip(" ,."), m.group(0).strip()
    return dest_phrase.strip(" ,."), None


def _parse_seat_phrase(phrase: str, prep: str) -> _ParsedSeat:
    cleaned = phrase.strip(" ,.")
    cleaned = re.sub(r"\s+", " ", cleaned)
    if cleaned in {"it", "there"}:
        return _ParsedSeat(seat=None, is_pronoun=True)

    head, _spatial_ref = _strip_seat_spatial_modifiers(cleaned)

    # Reject a destination phrase that swallowed another imperative clause.
    if "," in head or re.search(rf"\b(?:{_PLACE_VERB_RE}|{_ACQUIRE_VERB_RE})\b", head):
        return _ParsedSeat(seat=None, unsupported_reason="unparsed_trailing_clause_in_destination")

    # Check if the destination head itself relies on underspecified left/right for multi-slot seats.
    has_lr = re.search(r"\b(?:left|leftmost|on\s+the\s+left|right|rightmost|on\s+the\s+right)\b", head)

    has_tray = bool(re.search(r"\btray\b", head))
    has_bore = bool(re.search(r"\b(?:hole|bore)\b", head))
    has_pocket = bool(re.search(r"\bpocket\b", head))

    if sum((has_tray, has_bore, has_pocket)) > 1:
        return _ParsedSeat(seat=None, unsupported_reason="ambiguous_multiple_destinations")

    if has_tray:
        if prep == "with":
            return _ParsedSeat(seat=None, unsupported_reason="invalid_preposition_for_tray")
        return _ParsedSeat(seat=Seat.TRAY)

    if has_bore:
        if has_lr:
            return _ParsedSeat(
                seat=None,
                needs_pixel_reason="underspecified_spatial_seat",
                cue=has_lr.group(0),
            )
        if re.search(r"\b(?:m24|m30|larger|bigger|large|big|medium|middle)\b", head):
            return _ParsedSeat(seat=None, unsupported_reason="unsupported_bore_size")
        return _ParsedSeat(seat=Seat.BORE_M16)

    if has_pocket:
        if has_lr:
            return _ParsedSeat(
                seat=None,
                needs_pixel_reason="underspecified_spatial_seat",
                cue=has_lr.group(0),
            )
        if re.search(r"\b(?:m24|m36|smaller|larger|small|large|bigger)\b", head):
            return _ParsedSeat(seat=None, unsupported_reason="unsupported_pocket_size")
        return _ParsedSeat(seat=Seat.HEX_M30)

    if _UNSUPPORTED_DEST_NOUN_RE.search(head):
        return _ParsedSeat(seat=None, unsupported_reason="unsupported_destination")

    return _ParsedSeat(seat=None, unsupported_reason="unknown_destination")


def _find_destination_split(body: str, allow_with: bool) -> tuple[str, str, str] | None:
    """Locate the destination preposition separating object phrase and destination seat.

    Ignores spatial-reference prepositions (e.g. ``nearer the tray``, ``next to the hole``,
    ``on the left``) and source prepositions (e.g. ``from the tray``).
    """
    preps = _DEST_PREPS_GENERAL + (("with",) if allow_with else ())
    # Mask out non-destination preposition phrases so their inner 'in'/'to' tokens
    # (e.g. 'next to', 'nearer to', 'in front of', 'to the left') are never split on.
    masked = list(body)
    for phrase in _NON_DEST_PREP_PREFIXES:
        for match in re.finditer(rf"\b{re.escape(phrase)}\b", body):
            for idx in range(match.start(), match.end()):
                masked[idx] = "#"
    masked_str = "".join(masked)

    prep_alt = "|".join(re.escape(p) for p in preps)
    pattern = re.compile(rf"(?<!#)\b(?P<prep>{prep_alt})\b(?!#)")
    matches = list(pattern.finditer(masked_str))
    if not matches:
        return None

    # Prefer the first destination preposition that comes after a non-empty object zone
    # and whose right-hand side looks like a destination phrase (not a trailing modifier).
    for match in matches:
        left = body[: match.start()].strip(" ,")
        right = body[match.end() :].strip(" ,")
        if left and right:
            return left, match.group("prep"), right
    return None


def _resolve_from_scene_description(
    parsed_part: _ParsedPart,
    scene_description: str | None,
) -> tuple[Part | None, str | None, str | None]:
    """Conservatively resolve a ``left``/``right`` reference from an explicit scene description.

    Returns ``(resolved_part, cue, ambiguity_reason)``.
    """
    if not scene_description or parsed_part.selector not in {PartSelector.LEFT, PartSelector.RIGHT}:
        return None, None, None

    text = _normalize(scene_description)
    side = parsed_part.selector.value  # "left" or "right"

    if re.search(r"\b(?:does not distinguish|indistinguishable|ambiguous|cannot tell)\b", text):
        return None, None, "ambiguous_scene_description"

    # Split into simple location clauses on sentence boundaries and 'and'.
    segments = [
        seg.strip(" ,.")
        for seg in re.split(r"[.;!]+|\band\b", text)
        if seg.strip(" ,.")
    ]
    found_parts: list[Part] = []
    for seg in segments:
        if not re.search(rf"\b(?:on\s+the\s+{side}|to\s+the\s+{side}|{side}\s+side)\b", seg):
            continue
        if re.search(
            r"\b(?:two|three|four|multiple|several|both|identical|pair\s+of|bolts|washers|nuts)\b",
            seg,
        ):
            return None, None, "multiple_parts_on_requested_side"
        seg_parts = []
        if re.search(r"\bbolt\b", seg):
            seg_parts.append(Part.BOLT)
        if re.search(r"\bwasher\b", seg):
            seg_parts.append(Part.WASHER)
        if re.search(r"\bnut\b", seg):
            seg_parts.append(Part.NUT)
        if len(seg_parts) > 1:
            return None, None, "multiple_parts_on_requested_side"
        found_parts.extend(seg_parts)

    if not found_parts:
        return None, None, None
    if len(found_parts) > 1:
        return None, None, "multiple_parts_on_requested_side"

    resolved = found_parts[0]
    if parsed_part.part is not Part.UNKNOWN and parsed_part.part is not resolved:
        return None, None, "scene_description_part_mismatch"
    return resolved, f"scene:{side}", None


def _build_step(
    parsed_part: _ParsedPart,
    parsed_seat: _ParsedSeat,
    raw_clause: str,
    scene_description: str | None,
) -> tuple[SkillStep | None, DisambiguationRequest | None, RoutingStatus, str | None]:
    if parsed_part.unsupported_part:
        return None, None, RoutingStatus.UNSUPPORTED, "unsupported_part"
    if parsed_part.plural_ambiguous:
        return None, None, RoutingStatus.AMBIGUOUS, "plural_or_ambiguous_part"
    if parsed_part.is_pronoun:
        return None, None, RoutingStatus.AMBIGUOUS, "unresolved_pronoun"

    if parsed_seat.needs_pixel_reason:
        req = DisambiguationRequest(
            reason=parsed_seat.needs_pixel_reason,
            part=parsed_part.part,
            selector=parsed_part.selector,
            seat=None,
            cue=parsed_seat.cue,
            source_clause=raw_clause,
        )
        return None, req, RoutingStatus.NEEDS_PIXEL_DISAMBIGUATION, parsed_seat.needs_pixel_reason

    if parsed_seat.unsupported_reason or parsed_seat.seat is None:
        return None, None, RoutingStatus.UNSUPPORTED, parsed_seat.unsupported_reason or "missing_destination"

    part = parsed_part.part
    selector = parsed_part.selector
    seat = parsed_seat.seat
    cue = parsed_part.cue or None
    visual_grounding = selector in _VISUAL_GROUNDING_SELECTORS

    # Attempt optional textual scene resolution for left/right references.
    if selector in {PartSelector.LEFT, PartSelector.RIGHT} and scene_description is not None:
        resolved_part, scene_cue, ambiguity_reason = _resolve_from_scene_description(
            parsed_part, scene_description
        )
        if ambiguity_reason is not None:
            return None, None, RoutingStatus.AMBIGUOUS, ambiguity_reason
        if resolved_part is not None:
            part = resolved_part
            selector = PartSelector.NONE
            cue = scene_cue
            visual_grounding = True

    # Unknown part kind ("the part", "the item", "one of the parts") cannot be routed from text alone.
    if part is Part.UNKNOWN:
        req = DisambiguationRequest(
            reason="underspecified_part_requires_pixels",
            part=Part.UNKNOWN,
            selector=selector,
            seat=seat,
            cue=cue or selector.value,
            source_clause=raw_clause,
        )
        return None, req, RoutingStatus.NEEDS_PIXEL_DISAMBIGUATION, "underspecified_part_requires_pixels"

    # Check physical compatibility of (part, seat) BEFORE spatial disambiguation, so
    # physically invalid pairs like "Put the washer on the left in its hex pocket" abstain cleanly.
    allowed_selectors = _VALID_PAIR_SELECTORS.get((part, seat))
    if allowed_selectors is None:
        return None, None, RoutingStatus.UNSUPPORTED, f"incompatible_part_seat:{part.value}->{seat.value}"

    # Underspecified spatial selectors (left/right/farther/nearer_fixture, or nearer_tray on non-bore seats)
    # request pixel-based disambiguation rather than guessing.
    if selector in _VISUAL_DISAMBIGUATION_SELECTORS or (
        selector is PartSelector.NEARER_TRAY and seat is not Seat.BORE_M16
    ):
        reason = (
            "underspecified_left_right_reference"
            if selector in {PartSelector.LEFT, PartSelector.RIGHT}
            else "spatial_reference_requires_pixels"
        )
        req = DisambiguationRequest(
            reason=reason,
            part=part,
            selector=selector,
            seat=seat,
            cue=cue or selector.value,
            source_clause=raw_clause,
        )
        return None, req, RoutingStatus.NEEDS_PIXEL_DISAMBIGUATION, reason

    if selector not in allowed_selectors:
        return (
            None,
            None,
            RoutingStatus.UNSUPPORTED,
            f"unsupported_part_selector:{part.value}({selector.value})->{seat.value}",
        )

    legacy = map_step_to_legacy_skill(part, seat, selector)
    step = SkillStep(
        part=part,
        seat=seat,
        selector=selector,
        legacy_skill=legacy,
        requires_visual_grounding=visual_grounding,
        visual_cue=cue,
        source_clause=raw_clause,
    )
    return step, None, RoutingStatus.RESOLVED, None


def _parse_decoy_body(body: str, raw_clause: str, fallback_seat: Seat | None = None) -> list[DecoyConstraint]:
    """Parse a decoy/prohibition clause body into one or more ``DecoyConstraint`` objects."""
    body = body.strip(" ,.")
    if not body:
        return []

    # Strip trailing non-seat phrases like "on the table", "alone", "untouched", "where it is".
    forbidden_seats: tuple[Seat, ...] = ()
    seat_match = re.search(
        r"\b(?:into|in|inside|to|out\s+of|away\s+from)\s+(?P<dest>[^,.;]+)$",
        body,
    )
    part_text = body
    if seat_match:
        dest_raw = seat_match.group("dest").strip()
        if dest_raw in {"it", "there"} and fallback_seat is not None:
            forbidden_seats = (fallback_seat,)
            part_text = body[: seat_match.start()].strip()
        else:
            parsed_seat = _parse_seat_phrase(dest_raw, "in")
            if parsed_seat.seat is not None:
                forbidden_seats = (parsed_seat.seat,)
                part_text = body[: seat_match.start()].strip()

    part_text = re.sub(
        r"\b(?:on\s+the\s+(?:table|bench|desk|surface)|alone|behind|untouched|"
        r"where\s+it\s+is|as\s+it\s+is|still|in\s+place)\b.*$",
        "",
        part_text,
    ).strip(" ,.")

    if not part_text:
        return []

    # Support coordinated decoy parts ("the washer and the larger bolt", "the washer or the nut").
    subparts = [p.strip() for p in re.split(r"\b(?:and|or)\b", part_text) if p.strip()]
    decoys: list[DecoyConstraint] = []
    for sub in subparts:
        parsed = _parse_part_phrase(sub)
        if parsed.part is not Part.UNKNOWN or parsed.selector is not PartSelector.NONE:
            decoys.append(
                DecoyConstraint(
                    part=parsed.part,
                    selector=parsed.selector,
                    forbidden_seats=forbidden_seats,
                    source_clause=raw_clause,
                )
            )
    return decoys


def _extract_inline_decoys(clause: str) -> tuple[str, list[tuple[str, str]]]:
    """Strip inline exclusion/decoy modifiers from a positive clause.

    Returns ``(cleaned_clause, [(kind, text), ...])`` where ``kind`` is
    ``"part_or_seat"`` (for ``not`` / ``rather than`` / ``instead of``) or
    ``"body"`` (for ``without ...`` / ``leaving ...``).
    """
    extracted: list[tuple[str, str]] = []
    working = clause

    m = _INLINE_WITHOUT_RE.search(working)
    if m:
        extracted.append(("body", m.group("body").strip()))
        working = working[: m.start()].strip(" ,")

    m = _INLINE_LEAVING_RE.search(working)
    if m:
        extracted.append(("body", m.group("body").strip()))
        working = working[: m.start()].strip(" ,")

    m = _INLINE_NOT_BETWEEN_RE.search(working)
    if m:
        extracted.append(("part_or_seat", m.group("neg").strip()))
        working = (working[: m.start()] + " " + working[m.end() :]).strip()
        working = re.sub(r"\s+", " ", working)

    m = _INLINE_NOT_END_RE.search(working)
    if m:
        extracted.append(("part_or_seat", m.group("neg").strip()))
        working = working[: m.start()].strip(" ,")

    m = _INLINE_RATHER_THAN_RE.search(working)
    if m:
        extracted.append(("part_or_seat", m.group("neg").strip()))
        working = (working[: m.start()] + working[m.end() :]).strip()
        working = re.sub(r"\s+", " ", working)
    else:
        m = _INLINE_RATHER_THAN_END_RE.search(working)
        if m:
            extracted.append(("part_or_seat", m.group("neg").strip()))
            working = working[: m.start()].strip(" ,")

    return working, extracted


def _parse_single_clause(
    raw_clause: str,
    *,
    allow_elided_verb: bool,
    scene_description: str | None,
) -> _ParsedClause:
    clause = _strip_polite_prefix(raw_clause.strip(" ,."))
    if not clause:
        return _ParsedClause(kind="error", status=RoutingStatus.AMBIGUOUS, reason="empty_clause", raw=raw_clause)

    # Check leading ordering markers ("first", "then", "next", "finally", ...).
    ordered_hint = False
    order_m = _ORDER_PREFIX_RE.match(clause)
    if order_m and order_m.group(0).strip():
        ordered_hint = True
        clause = clause[order_m.end() :].strip()

    if _RELEASE_TAIL_RE.fullmatch(clause):
        return _ParsedClause(kind="release", raw=raw_clause)

    # Check top-level negated or decoy clauses ("Do not put ...", "Leave the washer on the table").
    neg_m = _NEG_CLAUSE_START_RE.match(clause)
    if neg_m:
        decoys = _parse_decoy_body(neg_m.group("rest"), raw_clause)
        if not decoys:
            # Negated clause without a concrete decoy part (e.g. "Do not move.").
            return _ParsedClause(
                kind="decoy",
                decoys=(),
                status=RoutingStatus.NEGATED,
                reason="negated_instruction",
                raw=raw_clause,
            )
        return _ParsedClause(
            kind="decoy",
            decoys=tuple(decoys),
            status=RoutingStatus.NEGATED,
            reason="negated_clause",
            raw=raw_clause,
        )

    decoy_m = _DECOY_CLAUSE_START_RE.match(clause)
    if decoy_m:
        decoys = _parse_decoy_body(decoy_m.group("rest"), raw_clause)
        return _ParsedClause(
            kind="decoy",
            decoys=tuple(decoys),
            status=RoutingStatus.NEGATED,
            reason="decoy_clause",
            raw=raw_clause,
        )

    # Reject inline negation that isn't a structured decoy ("do not" mid-clause).
    if re.search(r"\b(?:do\s+not|does\s+not|will\s+not|should\s+not|can\s+not)\b", clause):
        return _ParsedClause(
            kind="error",
            status=RoutingStatus.NEGATED,
            reason="negated_instruction",
            raw=raw_clause,
        )

    # Extract inline decoys ("without moving ...", ", not ...", "instead of ...").
    core, inline_decoys = _extract_inline_decoys(clause)

    # Reject positive disjunction ("bolt or washer", "tray or hole").
    if re.search(r"\bor\b", core):
        return _ParsedClause(
            kind="error",
            status=RoutingStatus.AMBIGUOUS,
            reason="disjunctive_instruction",
            raw=raw_clause,
        )

    # Fuse single-object acquire + place pronoun chains ("pick up the bolt and place it in the tray").
    fuse_m = _ACQUIRE_FUSE_RE.match(core)
    if fuse_m:
        core = f"{fuse_m.group('verb')} {fuse_m.group('obj')} {fuse_m.group('rest').strip()}".strip()
        core = re.sub(r"\s+", " ", core)

    # Reject bare acquire-only actions with no placement ("pick up the nut").
    if re.match(rf"^{_ACQUIRE_VERB_RE}\b", core) and not re.search(rf"\b{_PLACE_VERB_RE}\b", core):
        return _ParsedClause(
            kind="error",
            status=RoutingStatus.UNSUPPORTED,
            reason="incomplete_action_without_destination",
            raw=raw_clause,
        )

    # Parse leading placement verb (or allow elided verb in second half of coordinated sentence).
    verb_m = re.match(rf"^(?P<verb>{_PLACE_VERB_RE})\b\s+(?P<rest>.+)$", core)
    if verb_m:
        verb = verb_m.group("verb")
        body = verb_m.group("rest").strip()
    elif allow_elided_verb:
        verb = ""
        body = core
    else:
        return _ParsedClause(
            kind="error",
            status=RoutingStatus.UNSUPPORTED,
            reason="unrecognised_action_verb",
            raw=raw_clause,
        )

    allow_with = verb.startswith("align")
    split = _find_destination_split(body, allow_with=allow_with)
    if split is None:
        if _HOVER_OR_PROXIMITY_DEST_RE.search(body):
            return _ParsedClause(
                kind="error",
                status=RoutingStatus.UNSUPPORTED,
                reason="non_seat_spatial_destination",
                raw=raw_clause,
            )
        parsed_only_part = _parse_part_phrase(body)
        if parsed_only_part.part is Part.UNKNOWN and not parsed_only_part.unsupported_part:
            return _ParsedClause(
                kind="error",
                status=RoutingStatus.AMBIGUOUS,
                reason="underspecified_part_and_destination",
                raw=raw_clause,
            )
        return _ParsedClause(
            kind="error",
            status=RoutingStatus.UNSUPPORTED,
            reason="missing_destination",
            raw=raw_clause,
        )

    obj_zone, prep, dest_zone = split
    parsed_seat = _parse_seat_phrase(dest_zone, prep)

    # Support coordinated parts sharing one seat ("put the bolt and the washer in the tray").
    part_chunks = [p.strip() for p in re.split(r"\band\b", obj_zone) if p.strip()]
    if not part_chunks:
        return _ParsedClause(
            kind="error",
            status=RoutingStatus.AMBIGUOUS,
            reason="missing_part",
            raw=raw_clause,
        )

    steps: list[SkillStep] = []
    disambigs: list[DisambiguationRequest] = []
    for part_chunk in part_chunks:
        parsed_part = _parse_part_phrase(part_chunk)
        step, disambig, status, reason = _build_step(
            parsed_part, parsed_seat, raw_clause, scene_description
        )
        if status is not RoutingStatus.RESOLVED:
            return _ParsedClause(
                kind="error",
                disambiguation=(disambig,) if disambig is not None else (),
                status=status,
                reason=reason,
                raw=raw_clause,
            )
        assert step is not None
        steps.append(step)

    # Convert inline decoys now that we know the primary step's part and destination seat.
    decoys: list[DecoyConstraint] = []
    primary_seat = steps[0].seat
    primary_part = steps[0].part
    primary_selector = steps[0].selector
    for kind, text in inline_decoys:
        if kind == "body":
            decoys.extend(_parse_decoy_body(text, raw_clause, fallback_seat=primary_seat))
        else:
            # Could be a negated seat ("not in the hex pocket") or a negated part ("not the washer").
            seat_m = re.match(r"^(?:in|into|to|inside|within)\s+(.+)$", text)
            if seat_m:
                neg_seat = _parse_seat_phrase(seat_m.group(1), "in")
                if neg_seat.seat is not None:
                    decoys.append(
                        DecoyConstraint(
                            part=primary_part,
                            selector=primary_selector,
                            forbidden_seats=(neg_seat.seat,),
                            source_clause=raw_clause,
                        )
                    )
            else:
                parsed_decoy = _parse_part_phrase(text)
                if parsed_decoy.part is not Part.UNKNOWN or parsed_decoy.selector is not PartSelector.NONE:
                    decoys.append(
                        DecoyConstraint(
                            part=parsed_decoy.part,
                            selector=parsed_decoy.selector,
                            forbidden_seats=(primary_seat,),
                            source_clause=raw_clause,
                        )
                    )

    return _ParsedClause(
        kind="placement",
        steps=tuple(steps),
        decoys=tuple(decoys),
        disambiguation=tuple(disambigs),
        status=RoutingStatus.RESOLVED,
        ordered_hint=ordered_hint,
        raw=raw_clause,
    )


def _is_acquire_pronoun_pair(left: str, right: str) -> bool:
    """Return True when ``left`` is acquire-only and ``right`` places ``it``."""
    return bool(
        re.match(rf"^{_ACQUIRE_VERB_RE}\b", left)
        and not re.search(rf"\b{_PLACE_VERB_RE}\b", left)
        and re.match(rf"^{_PLACE_VERB_RE}\s+it\b", right)
    )


def _has_destination_clause(text: str) -> bool:
    stripped = _strip_polite_prefix(text)
    order_m = _ORDER_PREFIX_RE.match(stripped)
    if order_m and order_m.group(0).strip():
        stripped = stripped[order_m.end() :].strip()
    fuse_m = _ACQUIRE_FUSE_RE.match(stripped)
    if fuse_m:
        stripped = f"{fuse_m.group('verb')} {fuse_m.group('obj')} {fuse_m.group('rest').strip()}".strip()
    verb_m = re.match(rf"^(?P<verb>{_PLACE_VERB_RE})\b\s+(?P<rest>.+)$", stripped)
    if not verb_m:
        return False
    allow_with = verb_m.group("verb").startswith("align")
    return _find_destination_split(verb_m.group("rest"), allow_with=allow_with) is not None


def _split_temporal_and_coordinated(sentence: str) -> tuple[list[tuple[str, bool]], bool]:
    """Split one sentence into ordered ``(clause, allow_elided_verb)`` tuples.

    Returns ``(clauses, explicitly_ordered)``.
    """
    s = sentence.strip(" ,")
    if not s:
        return [], False

    # 1. Leading temporal clause: "Before B, A" -> [A, B] (ordered=True).
    m = re.match(r"^(?:before|prior\s+to)\s+(?P<second>.+?),\s*(?P<first>.+)$", s)
    if m:
        return [(m.group("first").strip(), False), (m.group("second").strip(), False)], True

    # 2. Leading temporal clause: "After/Once A, B" -> [A, B] (ordered=True).
    m = re.match(r"^(?:after|once)\s+(?P<first>.+?),\s*(?P<second>.+)$", s)
    if m:
        return [(m.group("first").strip(), False), (m.group("second").strip(), False)], True

    # 3. Infix "A before/prior to B" -> [A, B] (ordered=True).
    m = re.search(r"\s+(?:before|prior\s+to)\s+", s)
    if m:
        return [(s[: m.start()].strip(" ,"), False), (s[m.end() :].strip(" ,"), False)], True

    # 4. Infix "B after A" -> [A, B] (ordered=True).
    m = re.search(r"\s+after\s+", s)
    if m:
        return [(s[m.end() :].strip(" ,"), False), (s[: m.start()].strip(" ,"), False)], True

    # 5. Sequential "A, [and] then B" / "A and then B" / "A then B" -> [A, B] (ordered=True).
    # Avoid splitting single-step "pick up X, then place it in Y" or "seat X, then release it".
    m = re.search(r"(?:,\s*(?:and\s+)?then|\s+and\s+then|\s+then)\s+", s)
    if m:
        left = s[: m.start()].strip(" ,")
        right = s[m.end() :].strip(" ,")
        if _RELEASE_TAIL_RE.fullmatch(right):
            return [(left, False)], False
        if _is_acquire_pronoun_pair(left, right):
            return [(s, False)], False
        left_clauses, _ = _split_temporal_and_coordinated(left)
        right_clauses, _ = _split_temporal_and_coordinated(right)
        return left_clauses + [(c, True) for c, _ in right_clauses], True

    # 6. Comma-separated multi-imperative list ("put A in X, put B in Y, and seat C in Z").
    for m in re.finditer(rf",\s+(?=(?:{_PLACE_VERB_RE}|{_ACQUIRE_VERB_RE})\b)", s):
        left = s[: m.start()].strip(" ,")
        right = s[m.end() :].strip(" ,")
        if not left or not right:
            continue
        if _has_destination_clause(left):
            right_clauses, right_ordered = _split_temporal_and_coordinated(right)
            return [(left, False)] + right_clauses, right_ordered

    # 7. Coordinate "A and B" when A already contains a destination or is a decoy/release split.
    # Scan all " and " boundaries so we do not split "pick up the bolt and place it in the tray"
    # or "put the bolt and the washer in the tray".
    for m in re.finditer(r"(?:,\s*|\s+)and\s+", s):
        left = s[: m.start()].strip(" ,")
        right = s[m.end() :].strip(" ,")
        if not left or not right:
            continue
        # Release tail ("align the flats of the nut with its pocket and release it").
        if _RELEASE_TAIL_RE.fullmatch(right):
            return [(left, False)], False
        # Acquire + pronoun chain ("pick up the bolt and place it in the tray").
        if _is_acquire_pronoun_pair(left, right):
            continue
        # Do not split inside an inline decoy tail ("without moving the washer and nut").
        if _INLINE_WITHOUT_RE.search(left) or _INLINE_LEAVING_RE.search(left):
            continue
        # Left is a decoy/negation clause ("leave the washer on the table and put the nut in the tray").
        if _DECOY_CLAUSE_START_RE.match(left) or _NEG_CLAUSE_START_RE.match(left):
            rest, rest_ordered = _split_temporal_and_coordinated(right)
            return [(left, False)] + rest, rest_ordered
        # Right is a decoy/negation clause ("put the nut in the tray and leave the washer on the table").
        if _DECOY_CLAUSE_START_RE.match(right) or _NEG_CLAUSE_START_RE.match(right):
            return [(left, False), (right, False)], False
        # Left already has a destination preposition (so right is a second clause, possibly verb-elided).
        if _has_destination_clause(left):
            rest, rest_ordered = _split_temporal_and_coordinated(right)
            return [(left, False)] + [(c, True) for c, _ in rest], rest_ordered

    # 8. Comma-separated decoy + placement ("Do not put the washer in the tray, put the nut in the tray").
    if "," in s:
        parts = [p.strip() for p in s.split(",", 1)]
        if len(parts) == 2 and parts[0] and parts[1]:
            first, second = parts
            if (
                (_NEG_CLAUSE_START_RE.match(first) or _DECOY_CLAUSE_START_RE.match(first))
                and re.match(rf"^(?:{_PLACE_VERB_RE}|{_ACQUIRE_VERB_RE})\b", second)
            ):
                return [(first, False), (second, False)], False

    return [(s, False)], False


def _decoy_conflicts_with_step(decoy: DecoyConstraint, step: SkillStep) -> tuple[bool, RoutingStatus, str]:
    """Check whether a decoy/negation constraint conflicts with a positive placement step."""
    if decoy.part is not step.part:
        return False, RoutingStatus.RESOLVED, ""

    # Disjoint explicit selectors (e.g. positive SMALLER bolt vs decoy LARGER bolt) do not conflict.
    size_groups = {
        PartSelector.SMALLER: {PartSelector.SMALLER, PartSelector.M16},
        PartSelector.M16: {PartSelector.SMALLER, PartSelector.M16},
        PartSelector.LARGER: {PartSelector.LARGER, PartSelector.M24, PartSelector.M30},
        PartSelector.M24: {PartSelector.LARGER, PartSelector.M24},
        PartSelector.M30: {PartSelector.LARGER, PartSelector.M30},
    }
    if (
        decoy.selector is not PartSelector.NONE
        and step.selector is not PartSelector.NONE
        and decoy.selector != step.selector
        and step.selector not in size_groups.get(decoy.selector, {decoy.selector})
    ):
        return False, RoutingStatus.RESOLVED, ""

    # Positive step is unqualified ("the bolt") while decoy narrows by size ("leave the larger bolt"):
    # two bolts exist, so unqualified positive bolt needs visual disambiguation unless seat forces M16.
    if step.selector is PartSelector.NONE and decoy.selector in {
        PartSelector.LARGER,
        PartSelector.SMALLER,
        PartSelector.M24,
        PartSelector.M30,
        PartSelector.M16,
    }:
        if step.seat is Seat.BORE_M16 and decoy.selector in {PartSelector.LARGER, PartSelector.M24, PartSelector.M30}:
            return False, RoutingStatus.RESOLVED, ""
        return True, RoutingStatus.NEEDS_PIXEL_DISAMBIGUATION, "decoy_implies_multiple_same_kind_parts"

    # If the decoy forbids a specific seat only, conflict occurs only on that seat.
    if decoy.forbidden_seats and step.seat not in decoy.forbidden_seats:
        return False, RoutingStatus.RESOLVED, ""

    return True, RoutingStatus.NEGATED, "contradictory_negation_and_placement"


def route_instruction(
    instruction: str,
    *,
    scene_description: str | None = None,
) -> IntentPlan:
    """Parse an instruction into a typed 1- or 2-step ``IntentPlan``.

    Never uses seeds, task IDs, episode IDs, or privileged state.
    ``scene_description`` is an optional explicit textual observation for offline
    planner benchmarking; omit it (``None``) during closed-loop camera control.
    """
    if not isinstance(instruction, str):
        raise TypeError("instruction must be a string")

    raw = instruction.strip()
    if not raw:
        return IntentPlan(
            status=RoutingStatus.AMBIGUOUS,
            reason="empty_instruction",
            instruction=raw,
        )

    normalized = _normalize(raw)
    if raw.endswith("?") and _QUESTION_START.match(normalized):
        return IntentPlan(
            status=RoutingStatus.AMBIGUOUS,
            reason="question_not_imperative",
            instruction=raw,
        )
    if _CONDITIONAL_START.match(normalized):
        return IntentPlan(
            status=RoutingStatus.NEEDS_PIXEL_DISAMBIGUATION,
            disambiguation=(
                DisambiguationRequest(
                    reason="conditional_instruction_requires_observation",
                    cue=normalized.split()[0],
                    source_clause=raw,
                ),
            ),
            reason="conditional_instruction_requires_observation",
            instruction=raw,
        )

    # Split into sentences on '.', ';', '!'.
    sentences = [seg.strip() for seg in re.split(r"[.;!]+", normalized) if seg.strip()]
    if not sentences:
        return IntentPlan(
            status=RoutingStatus.AMBIGUOUS,
            reason="empty_instruction",
            instruction=raw,
        )

    steps: list[SkillStep] = []
    decoys: list[DecoyConstraint] = []
    disambigs: list[DisambiguationRequest] = []
    explicitly_ordered = False
    saw_decoy_or_negation = False

    for sentence in sentences:
        clauses, sent_ordered = _split_temporal_and_coordinated(sentence)
        if sent_ordered:
            explicitly_ordered = True
        for clause_text, allow_elided_verb in clauses:
            parsed = _parse_single_clause(
                clause_text,
                allow_elided_verb=allow_elided_verb,
                scene_description=scene_description,
            )
            if parsed.kind == "release":
                if not steps:
                    return IntentPlan(
                        status=RoutingStatus.UNSUPPORTED,
                        reason="release_without_placement",
                        instruction=raw,
                    )
                continue
            if parsed.kind == "decoy":
                saw_decoy_or_negation = True
                decoys.extend(parsed.decoys)
                continue
            if parsed.kind == "error":
                return IntentPlan(
                    status=parsed.status,
                    disambiguation=parsed.disambiguation,
                    reason=parsed.reason,
                    instruction=raw,
                )
            if parsed.ordered_hint:
                explicitly_ordered = True
            steps.extend(parsed.steps)
            decoys.extend(parsed.decoys)
            disambigs.extend(parsed.disambiguation)

    if not steps:
        if saw_decoy_or_negation:
            return IntentPlan(
                status=RoutingStatus.NEGATED,
                decoys=tuple(decoys),
                reason="negated_or_decoy_only",
                instruction=raw,
            )
        return IntentPlan(
            status=RoutingStatus.AMBIGUOUS,
            reason="no_placement_steps",
            instruction=raw,
        )

    if len(steps) > 2:
        return IntentPlan(
            status=RoutingStatus.UNSUPPORTED,
            reason="more_than_two_placement_steps",
            instruction=raw,
        )

    # Reject duplicate (part, seat) placements within the same plan.
    if len(steps) == 2 and (steps[0].part, steps[0].seat) == (steps[1].part, steps[1].seat):
        return IntentPlan(
            status=RoutingStatus.AMBIGUOUS,
            reason="duplicate_placement_step",
            instruction=raw,
        )

    # Check every decoy/negation constraint against every planned step.
    for decoy in decoys:
        for step in steps:
            conflict, conflict_status, conflict_reason = _decoy_conflicts_with_step(decoy, step)
            if conflict:
                extra_disambig = ()
                if conflict_status is RoutingStatus.NEEDS_PIXEL_DISAMBIGUATION:
                    extra_disambig = (
                        DisambiguationRequest(
                            reason=conflict_reason,
                            part=step.part,
                            selector=step.selector,
                            seat=step.seat,
                            cue=decoy.selector.value,
                            source_clause=decoy.source_clause,
                        ),
                    )
                return IntentPlan(
                    status=conflict_status,
                    decoys=tuple(decoys),
                    disambiguation=extra_disambig,
                    reason=conflict_reason,
                    instruction=raw,
                )

    return IntentPlan(
        status=RoutingStatus.RESOLVED,
        steps=tuple(steps),
        ordered=explicitly_ordered and len(steps) > 1,
        decoys=tuple(decoys),
        disambiguation=tuple(disambigs),
        reason=None,
        instruction=raw,
    )


def route_observation(obs: Mapping[str, Any]) -> IntentPlan:
    """Route directly from a public observation dict using ONLY ``obs['instruction']``.

    Explicitly ignores ``seed``, ``task_id``, ``episode_id``, ``simulator_state``,
    and any privileged or undocumented fields.
    """
    if not isinstance(obs, Mapping) or "instruction" not in obs:
        raise ValueError("observation must be a mapping containing 'instruction'")
    return route_instruction(obs["instruction"])


def plan_instruction(
    instruction: str,
    *,
    scene_description: str | None = None,
) -> LegacyPlan:
    """Drop-in compatibility wrapper returning ``hybrid.planner.Plan``."""
    return route_instruction(instruction, scene_description=scene_description).to_legacy_plan()


__all__ = [
    "CANONICAL_ROUTER_INSTRUCTIONS",
    "DecoyConstraint",
    "DisambiguationRequest",
    "IntentPlan",
    "LEGACY_SKILL_MAP",
    "LegacyPlan",
    "Part",
    "PartSelector",
    "ROUTE_FAMILY_BY_SKILL",
    "RouteFamily",
    "RouterCompatibility",
    "RoutingStatus",
    "Seat",
    "Skill",
    "SkillStep",
    "map_step_to_legacy_skill",
    "plan_instruction",
    "route_instruction",
    "route_observation",
    "to_router_dispatch",
]
