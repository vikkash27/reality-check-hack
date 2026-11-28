"""Closed compositional grammar. A clause must consume its entire input."""
from dataclasses import dataclass
import re


@dataclass(frozen=True)
class Request:
    part: str
    selector: str
    seat: str
    preserve: bool = False


VERB = r"(?:put|place|placing|deposit|transfer|move|fit|fitting|insert|seat|set|carry|drop|position)"
SIZE = r"(?:m16|m24|m30|m33|m36|smaller|shorter|larger)"
PART = rf"(?:the |a )?(?:(?P<pre>{SIZE}) )?(?P<part>nut|bolt|washer)(?: (?:of size )?(?P<post>{SIZE})| (?P<distance>nearer|farther from) the tray)?"
SEAT = r"(?:the |its )?(?:matching )?(?P<seat>tray|hex pocket|pocket|recess|hole|bore)"
PREP = r"(?:to|inside|into|in)"
FORWARD = re.compile(rf"(?P<verb>{VERB}|leave|keep) (?:the (?:already )?seated (?P<fixed>{SIZE}) (?P<fixedpart>nut|bolt)|{PART}) {PREP} {SEAT}")
FRONTED = re.compile(rf"{PREP} {SEAT}, {VERB} {PART}")


def clause(words):
    m = FORWARD.fullmatch(words) or FRONTED.fullmatch(words)
    if not m:
        return None
    slots = m.groupdict()
    protected = slots.get("verb") in ("leave", "keep")
    if protected != bool(slots.get("fixed")):
        return None
    selectors = [slots[k] for k in ("pre", "post", "distance") if slots.get(k)]
    if len(selectors) > 1:
        return None
    selector = slots.get("fixed") or next(iter(selectors), "")
    part = slots.get("fixedpart") or slots["part"]
    seat = {"recess":"pocket", "hex pocket":"pocket", "hole":"bore"}.get(slots["seat"], slots["seat"])
    if seat == "pocket" and part != "nut" or seat == "bore" and part != "bolt":
        return None
    return Request(part, "smaller" if selector == "shorter" else selector, seat, protected)


def parse(text):
    words = " ".join(text.lower().strip().rstrip(".!").split()).removeprefix("please ")
    fields = re.split(r",? (and then|then|before|after|and) ", words)
    if len(fields) not in (1, 3):
        return ()
    steps = tuple(clause(x) for x in fields[::2])
    if any(s is None for s in steps):
        return ()
    if len(steps) == 2:
        # Reacquiring the same kind would need identity tracking across both placements.
        if steps[0].part == steps[1].part or all(s.preserve for s in steps):
            return ()
        if fields[1] == "after":
            steps = steps[::-1]
    return steps
