from __future__ import annotations

from typing import Iterable

from .goal_support import resolve_goal_support
from .schema import EpisodeQueryView, Predicate, TransitionEvidence


def candidate_bridge_predicates(
    query: EpisodeQueryView,
    candidates: Iterable[TransitionEvidence],
    *,
    max_depth: int = 4,
) -> tuple[Predicate, ...]:
    observed = set(query.observed_state)
    goals = set(query.goal_predicates)
    required = set(goals - observed)
    bridges: set[Predicate] = set()
    transitions = tuple(candidates)
    required_preconditions = {
        predicate for evidence in transitions for predicate in evidence.preconditions
    }
    deleted_predicates = {
        predicate for evidence in transitions for predicate in evidence.delete_effects
    }
    produced_predicates = {
        predicate for evidence in transitions for predicate in evidence.add_effects
    }
    bridges.update(required_preconditions & deleted_predicates & produced_predicates)
    for _ in range(max_depth):
        expanded = set(required)
        for evidence in transitions:
            supports_requirement = bool(set(evidence.add_effects) & required) or any(
                resolve_goal_support(evidence, requirement).support_type != "none"
                for requirement in required
            )
            if supports_requirement:
                expanded.update(item for item in evidence.preconditions if item not in observed)
        new_bridges = expanded - required - goals
        bridges.update(new_bridges)
        if expanded == required:
            break
        required = expanded
    return tuple(sorted(bridges))
