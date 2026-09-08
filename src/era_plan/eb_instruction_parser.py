"""Conservative instruction-only placement grammar; never resolves simulator IDs."""
from __future__ import annotations

from dataclasses import dataclass
import re

from .schema import Predicate


_INDICATED = r"indicated|marked|designated|shown|highlighted"
_PLACEMENT = re.compile(r"^(?:please\s+)?(?:put|place|move)\s+(.+?)\s+(on|onto|in|into|to|at)\s+(.+)$", re.I)
_NOUN = re.compile(r"(?:(left|right|middle|upper|lower|top|bottom)\s+)?([a-z]+)(?:\s+in\s+the\s+([a-z]+))?", re.I)


@dataclass(frozen=True)
class InstructionSemantics:
    roles: tuple
    goals: tuple
    anonymous_receptacle: bool
    status: str
    relation: str | None


def _noun_phrase(text, role):
    text = text.strip()
    quantified = bool(re.match(r"one\s+of\s+", text, re.I))
    text = re.sub(r"^one\s+of\s+(?:the\s+)?", "", text, flags=re.I)
    text = re.sub(r"^(?:the|a|an)\s+", "", text, flags=re.I)
    indicated = bool(re.match(rf"(?:{_INDICATED})\s+", text, re.I))
    text = re.sub(rf"^(?:{_INDICATED})\s+", "", text, flags=re.I)
    text = re.sub(r"\s+(?:items|objects)$", "", text, flags=re.I)
    match = _NOUN.fullmatch(text)
    if not match:
        return None, indicated
    descriptor, category, location = match.groups()
    if category.lower() in {"it", "them", "something", "one", "other", "anywhere"}:
        return None, indicated
    instance = text if (descriptor or location) and not (indicated or quantified) else None
    return {"role": role, "category": category.lower(), "instance_id": instance}, indicated


def parse_instruction(instruction):
    text = instruction.strip().rstrip(".!")
    match = _PLACEMENT.fullmatch(text)
    if not match:
        return InstructionSemantics((), (), False, "GOAL_PARSE_LIMITED", None)
    obj_text, relation, destination_text = match.groups()
    obj, _ = _noun_phrase(obj_text, "target_object")
    destination, indicated = _noun_phrase(destination_text, "target_receptacle")
    roles = tuple(item for item in (obj, destination) if item is not None)
    if obj is None or destination is None:
        return InstructionSemantics(roles, (), indicated, "GOAL_PARSE_LIMITED", None)
    # EB memory canonicalizes inside to in, and generic at-placement to on.
    predicate = "in" if relation.lower() in {"in", "into"} else "on"
    goal = str(Predicate(predicate, (obj["category"], destination["category"])))
    return InstructionSemantics(roles, (goal,), indicated, "PARSED", predicate)
