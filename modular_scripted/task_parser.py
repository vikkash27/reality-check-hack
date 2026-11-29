"""Training-free text plans. Execution still requires a grounded Assignment."""
from dataclasses import dataclass
from difflib import SequenceMatcher
import re

PARTS = ('bolt', 'nut', 'washer')
TARGETS = ('tray', 'fixture', 'pocket', 'stand', 'bin', 'holder', 'rack',
           'peg', 'hole', 'bore', 'recess', 'post', 'stud', 'shank')
NOUNS = PARTS + TARGETS
ALIASES = {'hexagonal': 'hex', 'washers': 'washer', 'nuts': 'nut',
           'bolts': 'bolt', 'trays': 'tray', 'pockets': 'pocket',
           'holes': 'hole', 'receptacle': 'pocket',
           'screw': 'bolt', 'screws': 'bolt', 'ring': 'washer', 'rings': 'washer',
           'bin': 'tray', 'bins': 'tray', 'box': 'tray', 'boxes': 'tray',
           'container': 'tray', 'containers': 'tray', 'dish': 'tray', 'dishes': 'tray',
           'socket': 'hole', 'sockets': 'hole', 'slot': 'hole', 'slots': 'hole',
           'bore': 'hole', 'bores': 'hole', 'hex': 'pocket', 'recess': 'pocket',
           'cavity': 'pocket', 'seat': 'pocket', 'nest': 'pocket'}
PRIMITIVES = ('pick', 'move_above', 'insert', 'release', 'retract')

@dataclass(frozen=True)
class TextClause:
    source: str | None
    target: str | None
    text: str
    metric_tokens: tuple[str, ...]
    primitives: tuple[str, ...] = PRIMITIVES
    count: int | None = 1

@dataclass(frozen=True)
class TextPlan:
    normalized_instruction: str
    clauses: tuple[TextClause, ...]
    ordered: bool
    substitutions: tuple[tuple[str, str], ...]
    exclusions: tuple[str, ...] = ()

    def as_dict(self):
        return {'clauses': [{'source': c.source, 'target': c.target,
                            'metric_tokens': list(c.metric_tokens), 'count': c.count,
                            'primitives': list(c.primitives)} for c in self.clauses],
                'ordered': self.ordered, 'substitutions': list(self.substitutions),
                'requires_visual_grounding': True, 'exclusions': list(self.exclusions)}


def parse_task_plan(instruction):
    from .goal_assignment import normalize_pick_place

    text = str(instruction or '').lower().replace('’', "'")
    text = re.sub(r'\b(\d+)\s*mm\b', r'm\1', text)
    text = normalize_pick_place(text)
    text = re.sub(r'\bhex(?:agonal)?\s+nut', 'nut', text)
    text = re.sub(r'\b\w+\b', lambda m: ALIASES.get(m[0], m[0]), text)
    text = re.sub(r'\bpocket\s+pocket\b', 'pocket', text)
    text = re.sub(r'\b(small|short|thin)\b', 'smallest', text)
    text = re.sub(r'\b(large|long|big)\b', 'largest', text)
    text = re.sub(r'\bmedium\b', 'middle', text)
    exclusions = []
    negative = r"\b(?:do not (?:move|touch|pick up|pick|place)|don't (?:move|touch|pick up|pick|place)|leave|keep|ignore|skip|except|but not|other than)\s+(.+?)(?=[,;.]+|\s+(?:and|then)\s+(?:put|place|move|insert|pick|take|drop|seat|set)\b|$)"
    def exclude(match):
        exclusions.append(match[1].strip())
        return ''
    text = re.sub(negative, exclude, text)
    text = re.sub(r'\b(?:untouched|alone|still)\b', '', text)
    text = re.sub(r'^[\s,;.]+|[\s,;.]+$', '', text)
    # Temporal dependency phrases become the same ordered clause representation.
    leading_after = re.fullmatch(r'\s*after\s+(.+?),\s*(.+)', text)
    after = re.fullmatch(r'(.+?)\s+after\s+(.+)', text)
    before = re.fullmatch(r'\s*before\s+(.+?),\s*(.+)', text)
    if leading_after:
        text = leading_after[1] + ' then ' + leading_after[2]
    elif after:
        text = after[2] + ' then ' + after[1]
    elif before:
        text = before[2] + ' then ' + before[1]
    text = re.sub(r'\bbefore\b', 'then', text)
    text = re.sub(r'\b(?:first|finally|next)\b\s*,?', ' then ', text)
    text = re.sub(r'^\s*then\s+', '', text)
    text = re.sub(r';', ' then ', text)
    text = re.sub(r'\bthen(?:[\s,]+then)+\b', 'then', text)
    text = re.sub(r'\s+', ' ', text).strip()
    substitutions = []
    def noun(match):
        word = match[0]
        replacement = ALIASES.get(word)
        if replacement is None and word not in NOUNS and len(word) >= 4:
            scores = sorted(((SequenceMatcher(None, word, n).ratio(), n) for n in NOUNS), reverse=True)
            if scores[0][0] >= 0.80 and scores[0][0] - scores[1][0] >= 0.12:
                replacement = scores[0][1]
        if replacement is not None and replacement != word:
            substitutions.append((word, replacement))
            return replacement
        return word
    # Correct only a noun immediately following an article/metric prefix or
    # destination preposition. Verbs, negatives, selectors and sizes stay literal.
    pattern = r'(?<=\bthe )\w+|(?<=\ba )\w+|(?<=\bin )\w+|(?<=\binto )\w+|(?<=\bover )\w+|(?<=\bonto )\w+|(?<=\bto )\w+|(?<=\bof )\w+'
    text = re.sub(pattern, noun, text)
    text = re.sub(r'(\bm\d+(?:x\d+)?\s+)(\w+)',
                  lambda m: m[1] + noun(re.match(r'\w+', m[2])), text)
    text = re.sub(r'\bflat washer\b', 'washer', text)
    # Adjectival aliases retain exact metric binding and leave all metric tokens intact.
    text = re.sub(r'\bhexagonal\b', 'hex', text)
    text = normalize_pick_place(text)
    clauses=[]
    for clause in re.split(r'\s*,?\s*\b(?:and then|then|and)\b\s*|\s*;\s*', text):
        clause = clause.strip(' ,.;')
        if not clause and text:
            continue
        source = re.search(r'\b(bolt|nut|washer)\b', clause)
        tail = clause[source.end():] if source else clause
        targets = list(re.finditer(r'\b('+'|'.join(TARGETS)+r')\b', tail))
        target = targets[-1][0] if targets else None
        count = None if re.search(r'\b(all|each|every)\b', clause) else 3 if re.search(r'\bthree\b', clause) else 2 if re.search(r'\b(both|two)\b', clause) else 1
        place = 'drop' if target == 'tray' else 'insert'
        clauses.append(TextClause(source[0] if source else None, target, clause,
            tuple(re.findall(r'\bm\d+(?:x\d+)?\b', clause)),
            ('pick', 'move_above', place, 'release', 'retract'), count))
    return TextPlan(text, tuple(clauses), bool(re.search(r'\bthen\b|;', text)), tuple(substitutions), tuple(exclusions))
