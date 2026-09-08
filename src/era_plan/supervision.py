from __future__ import annotations

import random
from dataclasses import replace

import torch

from .causal import backward_causal_requirements, label_candidate, procedural_signature
from .domain import predicates_conflict
from .grounding import GroundingBatch
from .hard_negatives import generate_repair_verified_hard_negatives
from .memory import bind_transition
from .repair import bounded_repair_closure
from .schema import EpisodeQueryView, Predicate, TransitionEvidence
from .structural import structural_filter


def transition_supports_query(evidence: TransitionEvidence, query: EpisodeQueryView) -> tuple[Predicate, ...]:
    goals = set(query.goal_predicates)
    supported = [effect for effect in evidence.add_effects if effect in goals]
    return tuple(supported)


def grounding_labels(query: EpisodeQueryView, evidence: TransitionEvidence) -> tuple[int, int, tuple[int, ...]]:
    """Compatibility shim for tests; formal training uses an expert causal chain."""

    causal_requirements = set(query.goal_predicates)
    causal_requirements.update(
        item for item in bind_transition(evidence, query.role_map()).add_effects
        if item.name in {"holding", "open", "visible", "hand_empty"}
    )
    signature = (evidence.action, evidence.argument_roles)
    label = label_candidate(query, evidence, causal_requirements, (signature,))
    return label.relevant, label.compatibility, label.support


def corrupt_transition(evidence: TransitionEvidence, rng: random.Random) -> TransitionEvidence:
    del rng
    effects = evidence.add_effects or (Predicate("conflict", ("target",), observed=False),)
    corrupted_effects = tuple(item.opposite() for item in effects)
    return replace(
        evidence,
        evidence_id=evidence.evidence_id + ":hard-negative",
        add_effects=corrupted_effects,
        corrupted=True,
        provenance="signed_effect_negative",
    )


def causal_goal_effects(
    evidence: TransitionEvidence,
    goal_predicates: tuple[Predicate, ...],
) -> tuple[Predicate, ...]:
    if evidence.action != "Place" or len(evidence.arguments) != 2:
        return ()
    realized = Predicate("on", (evidence.arguments[0], evidence.arguments[1]))
    return (realized,) if realized in set(goal_predicates) else ()


def _expert_requirements(
    query: EpisodeQueryView, expert: list[TransitionEvidence]
) -> tuple[Predicate, ...]:
    bound = [bind_transition(item, query.role_map()) for item in expert]
    causal_view = [
        replace(
            item,
            add_effects=tuple(sorted(set(item.add_effects) | set(causal_goal_effects(item, query.goal_predicates)))),
        )
        for item in bound
    ]
    causal = backward_causal_requirements(causal_view, query.goal_predicates)
    required: set[Predicate] = set(query.goal_predicates)
    for supported, before in causal.values():
        required.update(supported)
        required.update(before)
    return tuple(sorted(required))


def _procedural_signatures(
    expert: list[TransitionEvidence],
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    return tuple(dict.fromkeys(
        procedural_signature(item.action, item.argument_roles) for item in expert
    ))


def build_grounding_batch(
    queries: list[EpisodeQueryView],
    candidates: list[list[TransitionEvidence]],
    *,
    expert_transitions: list[list[TransitionEvidence]] | None = None,
    hard_negatives_per_query: int,
    seed: int,
) -> GroundingBatch:
    if len(queries) != len(candidates):
        raise ValueError("query/candidate batch length mismatch")
    if expert_transitions is None:
        raise ValueError("formal grounding supervision requires expert_transitions")
    if len(expert_transitions) != len(queries):
        raise ValueError("query/expert transition batch length mismatch")
    rng = random.Random(seed)
    flat_queries: list[EpisodeQueryView] = []
    flat_evidence: list[TransitionEvidence] = []
    labels: list[tuple[int, int, tuple[int, ...]]] = []
    sample_ids: list[str] = []
    base_sample_ids: list[str] = []
    provenance: list[str] = []
    corruption_types: list[str] = []

    def append_sample(
        sample_query: EpisodeQueryView,
        evidence: TransitionEvidence,
        label: tuple[int, int, tuple[int, ...]],
        *,
        sample_id: str,
        base_sample_id: str,
        source: str,
        corruption_type: str,
    ) -> None:
        flat_queries.append(sample_query)
        flat_evidence.append(evidence)
        labels.append(label)
        sample_ids.append(sample_id)
        base_sample_ids.append(base_sample_id)
        provenance.append(source)
        corruption_types.append(corruption_type)

    for query, pool, expert in zip(queries, candidates, expert_transitions):
        requirements = _expert_requirements(query, expert)
        signatures = _procedural_signatures(expert)
        valid_pool = list(structural_filter(query, pool).accepted)
        repair_closure = bounded_repair_closure(query, valid_pool)
        natural_labels: dict[str, tuple[int, int, tuple[int, ...]]] = {}
        usable = [item for item in valid_pool if item.add_effects]
        for evidence in valid_pool:
            label = label_candidate(
                query,
                evidence,
                requirements,
                signatures,
                repair_closure=repair_closure,
            )
            values = (label.relevant, label.compatibility, label.support)
            natural_labels[evidence.evidence_id] = values
            base_id = f"{query.episode_id}|{evidence.evidence_id}"
            append_sample(
                query,
                evidence,
                values,
                sample_id=base_id + "|natural",
                base_sample_id=base_id,
                source="natural_transition",
                corruption_type="natural",
            )
        effect_count = min(hard_negatives_per_query, len(usable))
        for source in rng.sample(usable, effect_count):
            evidence = corrupt_transition(source, rng)
            label = label_candidate(
                query,
                evidence,
                requirements,
                signatures,
                repair_closure=repair_closure,
            )
            base_id = f"{query.episode_id}|{source.evidence_id}"
            append_sample(
                query,
                evidence,
                (label.relevant, label.compatibility, label.support),
                sample_id=base_id + "|signed_effect_negative",
                base_sample_id=base_id,
                source="signed_effect_negative",
                corruption_type="signed_effect_negative",
            )
        verified = generate_repair_verified_hard_negatives(
            query,
            pool,
            limit=hard_negatives_per_query,
        )
        for negative in verified:
            base_values = natural_labels.get(negative.source_evidence_id)
            if base_values is None:
                raise RuntimeError(
                    "repair negative lacks natural base sample: "
                    + negative.source_evidence_id
                )
            base_id = f"{query.episode_id}|{negative.source_evidence_id}"
            append_sample(
                negative.query,
                negative.evidence,
                (base_values[0], 2, base_values[2]),
                sample_id=negative.negative_id,
                base_sample_id=base_id,
                source="repair_verified_negative:" + negative.category,
                corruption_type=negative.category,
            )
            bound = bind_transition(negative.evidence, negative.query.role_map())
            unknown_state = tuple(
                observed
                for observed in negative.query.observed_state
                if not any(
                    predicates_conflict(required, observed)
                    for required in bound.preconditions
                )
            )
            unknown_query = replace(negative.query, observed_state=unknown_state)
            unknown_pool = structural_filter(unknown_query, pool).accepted
            unknown_closure = bounded_repair_closure(unknown_query, unknown_pool)
            unknown_label = label_candidate(
                unknown_query,
                negative.evidence,
                requirements,
                signatures,
                repair_closure=unknown_closure,
            )
            if unknown_label.compatibility == 1:
                append_sample(
                    unknown_query,
                    negative.evidence,
                    (base_values[0], 1, base_values[2]),
                    sample_id=negative.negative_id + "|missing_observation_unknown",
                    base_sample_id=base_id,
                    source="missing_observation_unknown",
                    corruption_type="missing_observation_unknown",
                )
    return GroundingBatch(
        queries=tuple(flat_queries),
        evidence=tuple(flat_evidence),
        relevance=torch.tensor([item[0] for item in labels], dtype=torch.long),
        compatibility=torch.tensor([item[1] for item in labels], dtype=torch.long),
        support=torch.tensor([item[2] for item in labels], dtype=torch.float32),
        sample_ids=tuple(sample_ids),
        base_sample_ids=tuple(base_sample_ids),
        provenance=tuple(provenance),
        corruption_types=tuple(corruption_types),
    )
