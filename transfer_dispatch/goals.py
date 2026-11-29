"""Parse a single supported relocation, including its source and support."""
from dataclasses import dataclass
from enum import Enum
import re


class Relation(str, Enum):
    IN_BIN = "inside_bin"
    ON_PLATFORM = "on_platform"
    ON_BLOCK = "on_block"


@dataclass(frozen=True)
class Relocation:
    colour: str
    shape: str
    relation: Relation
    support_colour: str


COLOUR = r"(red|yellow|green|blue|violet|white)"
SHAPE = r"(block|brick|puck)"
BIN = re.compile(rf"(?:put|place|drop) (?:the )?{COLOUR} {SHAPE} (?:into|in) (?:the )?teal bin")
PLATFORM = re.compile(rf"(?:place|put|set) (?:the )?{COLOUR} {SHAPE} (?:on|onto) (?:the )?raised teal platform")
STACK = re.compile(rf"(?:stack|place|put) (?:the )?{COLOUR} block (?:on|onto|on top of) (?:the )?{COLOUR} block")


def parse(instruction):
    text = " ".join(instruction.lower().strip().rstrip(".!").split())
    for pattern, relation in ((BIN, Relation.IN_BIN), (PLATFORM, Relation.ON_PLATFORM)):
        match = pattern.fullmatch(text)
        if match:
            colour, shape = match.groups()
            return Relocation(colour, shape, relation, "teal")
    match = STACK.fullmatch(text)
    if match:
        colour, support = match.groups()
        if colour != support:
            return Relocation(colour, "block", Relation.ON_BLOCK, support)
    return None
