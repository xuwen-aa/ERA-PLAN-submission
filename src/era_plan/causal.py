from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .domain import support_vector
from .memory import bind_transition
from .repair import (
    RepairClosure,
    assess_repair_compatibility,
    bounded_repair_closure,
)
from .schema import EpisodeQueryView, Predicate, TransitionEvidence
from .structural import query_binding_map


def procedural_signature(
    action: str, roles: tuple[str, ...]
) -> tuple[str, tuple[str, ...]]:
    if action not in {"Navigate", "Pick", "Place", "Open", "Close"}:
        return action, roles
    normalized = tuple(
        "object" if "object" in role or role.startswith("obj")
        else "receptacle" if "receptacle" in role or "recep" in role
        else "location" if action == "Navigate"
        else role
        for role in roles
    )
    return action, normalized


@dataclass(frozen=True)
class CausalLabel:
    relevant: int
    compatibility: int
    support: tuple[int, ...]
    supported_predicates: tuple[Predicate, ...]
    required_before: tuple[Predicate, ...]
    bridge_resolvable_conflicts: tuple[str, ...] = ()
    hard_conflicts: tuple[str, ...] = ()
    unknown_preconditions: tuple[Predicate, ...] = ()


def backward_causal_requirements(
    transitions: Iterable[TransitionEvidence], goals: Iterable[Predicate]
) -> dict[str, tuple[tuple[Predicate, ...], tuple[Predicate, ...]]]:
    """Return evidence-id -> (supported requirements, requirements before it)."""

    needed = set(goals)
    labels: dict[str, tuple[tuple[Predicate, ...], tuple[Predicate, ...]]] = {}
    for transition in reversed(tuple(transitions)):
        supported = set(transition.add_effects) & needed
        if supported:
            needed.difference_update(supported)
            needed.update(transition.preconditions)
        labels[transition.evidence_id] = (tuple(sorted(supported)), tuple(sorted(needed)))
    return labels


def label_candidate(
    query: EpisodeQueryView,
    evidence: TransitionEvidence,
    causal_requirements: Iterable[Predicate],
    procedural_signatures: Iterable[tuple[str, tuple[str, ...]]] | None = None,
    repair_closure: RepairClosure | None = None,
) -> CausalLabel:
    bound = bind_transition(evidence, query_binding_map(query))
    required = set(causal_requirements)
    supported = tuple(sorted(set(bound.add_effects) & required))
    signatures = set(procedural_signatures or ())
    relevant = (
        int(procedural_signature(bound.action, bound.argument_roles) in signatures)
        if signatures else int(bool(supported))
    )
    closure = repair_closure or bounded_repair_closure(query, (bound,))
    assessment = assess_repair_compatibility(query, bound, closure)
    return CausalLabel(
        relevant=relevant,
        compatibility=assessment.label,
        support=support_vector(supported),
        supported_predicates=supported,
        required_before=tuple(sorted(required)),
        bridge_resolvable_conflicts=assessment.bridge_resolvable_conflicts,
        hard_conflicts=assessment.hard_conflicts,
        unknown_preconditions=assessment.unknown_preconditions,
    )
