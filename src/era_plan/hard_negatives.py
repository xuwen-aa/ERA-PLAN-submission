from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable

from .memory import bind_transition
from .repair import INCOMPATIBLE, assess_repair_compatibility, bounded_repair_closure
from .schema import EpisodeQueryView, Predicate, RoleBinding, TransitionEvidence
from .structural import query_binding_map, structural_filter


@dataclass(frozen=True)
class RepairVerifiedHardNegative:
    negative_id: str
    query: EpisodeQueryView
    evidence: TransitionEvidence
    category: str
    source_evidence_id: str
    original_roles: tuple[RoleBinding, ...]
    corrupted_roles: tuple[RoleBinding, ...]
    original_observed_state: tuple[Predicate, ...]
    corrupted_observed_state: tuple[Predicate, ...]
    original_available_actions: tuple[str, ...]
    corrupted_available_actions: tuple[str, ...]
    hard_conflicts: tuple[str, ...]


def _replace_observation(
    query: EpisodeQueryView,
    predicate: Predicate,
) -> EpisodeQueryView:
    state = tuple(
        item for item in query.observed_state
        if not item.conflicts_with(predicate) and item != predicate
    )
    return replace(query, observed_state=tuple(sorted((*state, predicate))))


def _proposals(
    query: EpisodeQueryView,
    evidence: TransitionEvidence,
) -> tuple[tuple[str, EpisodeQueryView], ...]:
    bound = bind_transition(evidence, query_binding_map(query))
    visible = tuple(sorted(
        item for item in query.observed_state
        if item.name == "visible" and not item.negated and item.args
    ))
    proposals: list[tuple[str, EpisodeQueryView]] = []
    action_objects = set(bound.arguments)
    own_visible = next(
        (item for item in visible if item.args[0] in action_objects),
        None,
    )
    if own_visible is not None:
        proposals.append((
            "incompatible_object_state_requirement",
            _replace_observation(query, own_visible.opposite()),
        ))

    role_map = query_binding_map(query)
    target = role_map.get("target") or role_map.get("target_object")
    alternative = next(
        (
            item.object_type
            for item in query.roles
            if item.object_type != target
            and item.role == "carrier"
        ),
        None,
    )
    if (
        evidence.action == "Pick"
        and any(role == "target" or "object" in role for role in evidence.argument_roles)
        and alternative is not None
    ):
        roles = tuple(
            replace(item, object_type=alternative) if item.role == "target" else item
            for item in query.roles
        )
        role_query = replace(query, roles=roles)
        proposals.append((
            "wrong_but_structurally_valid_role_binding",
            _replace_observation(
                role_query, Predicate("visible", (alternative,), negated=True)
            ),
        ))

    pickup_action = "Pick"
    if (
        evidence.action != pickup_action
        and pickup_action in query.available_actions
        and any(item.name == "holding" for item in bound.preconditions)
    ):
        proposals.append((
            "unavailable_producer",
            replace(
                query,
                available_actions=tuple(
                    item for item in query.available_actions
                    if item != pickup_action
                ),
            ),
        ))
    return tuple(proposals)


def generate_repair_verified_hard_negatives(
    query: EpisodeQueryView,
    candidates: Iterable[TransitionEvidence],
    *,
    limit: int,
) -> tuple[RepairVerifiedHardNegative, ...]:
    if limit <= 0:
        return ()
    ordered = tuple(sorted(
        candidates,
        key=lambda item: (item.source_task_id, item.transition_index, item.evidence_id),
    ))
    base_pool = structural_filter(query, ordered).accepted
    base_closure = bounded_repair_closure(query, base_pool)
    compatible_base_ids = {
        item.evidence_id for item in base_pool
        if assess_repair_compatibility(query, item, base_closure).label == 0
    }
    proposals_by_category: dict[str, list[tuple[TransitionEvidence, EpisodeQueryView]]] = {}
    for evidence in ordered:
        if evidence.evidence_id not in compatible_base_ids:
            continue
        for category, corrupted_query in _proposals(query, evidence):
            proposals_by_category.setdefault(category, []).append(
                (evidence, corrupted_query)
            )
    verified: list[RepairVerifiedHardNegative] = []
    seen_ids: set[str] = set()
    categories = sorted(proposals_by_category)
    cursor = {category: 0 for category in categories}
    while len(verified) < limit:
        progressed = False
        for category in categories:
            proposals = proposals_by_category[category]
            while cursor[category] < len(proposals):
                source, corrupted_query = proposals[cursor[category]]
                cursor[category] += 1
                negative_id = (
                    f"{query.episode_id}|{source.evidence_id}"
                    f"|repair_verified_negative:{category}"
                )
                if negative_id in seen_ids:
                    continue
                filtered_pool = structural_filter(corrupted_query, ordered)
                by_id = {item.evidence_id: item for item in filtered_pool.accepted}
                if source.evidence_id not in by_id:
                    continue
                closure = bounded_repair_closure(
                    corrupted_query, filtered_pool.accepted
                )
                evidence = by_id[source.evidence_id]
                assessment = assess_repair_compatibility(
                    corrupted_query, evidence, closure
                )
                if assessment.label != INCOMPATIBLE or not assessment.hard_conflicts:
                    continue
                seen_ids.add(negative_id)
                verified.append(RepairVerifiedHardNegative(
                    negative_id=negative_id,
                    query=corrupted_query,
                    evidence=evidence,
                    category=category,
                    source_evidence_id=source.evidence_id,
                    original_roles=query.roles,
                    corrupted_roles=corrupted_query.roles,
                    original_observed_state=query.observed_state,
                    corrupted_observed_state=corrupted_query.observed_state,
                    original_available_actions=query.available_actions,
                    corrupted_available_actions=corrupted_query.available_actions,
                    hard_conflicts=assessment.hard_conflicts,
                ))
                progressed = True
                break
            if len(verified) >= limit:
                break
        if not progressed:
            break
    return tuple(verified)
