"""Parse the authored language from the observation alone."""

from dataclasses import dataclass
import hashlib
import re

from .panel import SEAT_WORDS

SENTENCE = re.compile(r"(?:Place|Put|Move) (?P<noun>the .+?) into (?P<seat>the .+)\.")
SIZE = re.compile(r"the physically (smaller|larger) metal (bolt|nut)")
DISTANCE = re.compile(r"the metal nut (nearer to|farther from) the tray")


@dataclass(frozen=True)
class Request:
    kind: str
    selector: str
    seat: str
    source_prompt: str
    seat_prompt: str


def parse(instruction):
    match = SENTENCE.fullmatch(instruction)
    if match is None:
        raise ValueError(f"Unsupported experiment instruction: {instruction}")
    noun, words = match.group("noun", "seat")
    size = SIZE.fullmatch(noun)
    distance = DISTANCE.fullmatch(noun)
    if size:
        selector, kind = size.groups()
    elif distance:
        selector, kind = distance.group(1).split()[0], "nut"
    else:
        raise ValueError(f"Unsupported source description: {noun}")
    seat = next(seat for seat, phrase in SEAT_WORDS.items() if phrase == words)
    return Request(kind, selector, seat, noun, f"the metal {kind} already placed in or on {words}")


def token(prompt):
    return hashlib.sha256(prompt.encode()).hexdigest()[:16]
