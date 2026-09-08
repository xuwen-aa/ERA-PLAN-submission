from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .schema import Predicate, normalize_symbol


HIGH_LEVEL_ACTIONS = ("Navigate", "Pick", "Place", "Open", "Close")

SUPPORT_PREDICATE_NAMES = (
    "holding", "in", "on", "open", "closed", "hand_empty", "visible",
    "reachable", "near", "accessible", "pick_accessible", "robot_at",
    "robot_at_obj", "robot_at_closest",
)
SUPPORT_INDEX = {name: index for index, name in enumerate(SUPPORT_PREDICATE_NAMES)}

_EXCLUSIVE_NAMES = {
    "open": "closed",
    "closed": "open",
    "holding": "hand_empty",
    "hand_empty": "holding",
}


def predicates_conflict(left: Predicate, right: Predicate) -> bool:
    if left.conflicts_with(right):
        return True
    opposite = _EXCLUSIVE_NAMES.get(left.name)
    if opposite != right.name:
        return False
    if left.name == "hand_empty" or right.name == "hand_empty":
        return True
    return left.args == right.args


def compatibility_label(
    required: Iterable[Predicate],
    observed: Iterable[Predicate],
    repairable: Iterable[Predicate] = (),
) -> int:
    """Return bridge-compatible 0, unknown 1, or hard-incompatible 2."""
    state = tuple(observed)
    reachable = set(repairable)
    unknown = False
    for predicate in required:
        if any(predicates_conflict(predicate, item) for item in state):
            if predicate not in reachable:
                return 2
            continue
        if predicate not in state and predicate not in reachable:
            unknown = True
    return 1 if unknown else 0


def support_vector(items: Iterable[Predicate]) -> tuple[int, ...]:
    values = [0] * len(SUPPORT_PREDICATE_NAMES)
    for predicate in items:
        index = SUPPORT_INDEX.get(predicate.name)
        if index is not None:
            values[index] = 1
    return tuple(values)


@dataclass(frozen=True)
class ActionRule:
    action: str
    requires_object: bool
    requires_receptacle: bool = False


ACTION_RULES = {
    rule.action: rule
    for rule in (
        ActionRule("Navigate", True),
        ActionRule("Pick", True),
        ActionRule("Place", True, True),
        ActionRule("Open", True),
        ActionRule("Close", True),
    )
}


def normalize_action(action: str) -> str:
    return action


def object_type_from_id(object_id: str) -> str:
    return normalize_symbol(object_id.split("|", 1)[0])
