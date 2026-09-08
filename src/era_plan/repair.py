from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

from .domain import predicates_conflict
from .memory import bind_transition
from .schema import EpisodeQueryView, Predicate, TransitionEvidence
from .structural import query_binding_map


COMPATIBLE = 0
UNKNOWN = 1
INCOMPATIBLE = 2


@dataclass(frozen=True)
class RepairClosure:
    reachable_predicates: tuple[Predicate, ...]
    predicate_depths: Mapping[Predicate, int]
    producer_evidence_ids: Mapping[Predicate, tuple[str, ...]]
    max_depth: int
    candidate_count: int
    producer_edge_count: int
    expanded_evidence_count: int
    duplicate_predicate_skips: int
    schema_producer_count: int = 0
    uncertain_predicates: tuple[Predicate, ...] = ()

    def repair_depth(self, predicate: Predicate) -> int | None:
        return self.predicate_depths.get(predicate)

    def is_repairable(self, predicate: Predicate) -> bool:
        depth = self.repair_depth(predicate)
        return depth is not None and depth > 0


@dataclass(frozen=True)
class RepairCompatibilityAssessment:
    label: int
    bridge_resolvable_preconditions: tuple[Predicate, ...]
    bridge_resolvable_conflicts: tuple[str, ...]
    unknown_preconditions: tuple[Predicate, ...]
    hard_conflicts: tuple[str, ...]


@dataclass(frozen=True)
class _PredicateProducer:
    producer_id: str
    preconditions: tuple[Predicate, ...]
    effects: tuple[Predicate, ...]
    evidence_id: str | None = None


def _applicability_observations(query: EpisodeQueryView) -> tuple[Predicate, ...]:
    observed = set(query.observed_state)
    for item in query.observed_state:
        if (item.name == "in" and not item.negated and len(item.args) == 2
                and Predicate("closed", (item.args[1],)) in observed):
            observed.discard(Predicate("pick_accessible", (item.args[0],)))
            observed.add(Predicate("pick_accessible", (item.args[0],), negated=True))
    return tuple(sorted(observed))


def _schema_producers(query: EpisodeQueryView) -> tuple[_PredicateProducer, ...]:
    bindings = query_binding_map(query)
    allowed = set(query.available_actions)
    producers: list[_PredicateProducer] = []

    def add(action: str, args: tuple[str, ...], pre: tuple[Predicate, ...], effects: tuple[Predicate, ...]) -> None:
        if action not in allowed:
            return
        producers.append(_PredicateProducer(
            "schema:" + action + ":" + ",".join(args), pre, effects
        ))

    eb_objects = tuple(dict.fromkeys(
        value for role, value in bindings.items() if "object" in role
    ))
    eb_receptacles = tuple(dict.fromkeys(
        value for role, value in bindings.items() if "receptacle" in role
    ))
    if allowed & {"Navigate", "Pick", "Place", "Open", "Close"}:
        for obj in eb_objects:
            producers.append(_PredicateProducer(
                "derived:robot_at_obj:" + obj,
                (Predicate("robot_at_obj", (obj,)),),
                (Predicate("reachable", (obj,)),),
            ))
        for receptacle in eb_receptacles:
            producers.append(_PredicateProducer(
                "derived:robot_at:" + receptacle,
                (Predicate("robot_at", (receptacle,)),),
                (Predicate("near", ("agent", receptacle)),),
            ))
        for entity in eb_receptacles:
            add(
                "Navigate", (entity,), (),
                (Predicate("near", ("agent", entity)),),
            )
        for obj in eb_objects:
            add(
                "Pick", (obj,),
                (Predicate("hand_empty"), Predicate("reachable", (obj,)), Predicate("pick_accessible", (obj,))),
                (Predicate("holding", (obj,)),),
            )
            for receptacle in eb_receptacles:
                add(
                    "Place", (obj, receptacle),
                    (Predicate("holding", (obj,)), Predicate("near", ("agent", receptacle))),
                    (
                        Predicate("on", (obj, receptacle)),
                        Predicate("in", (obj, receptacle)),
                        Predicate("hand_empty"),
                    ),
                )
        for receptacle in eb_receptacles:
            add(
                "Open", (receptacle,),
                (Predicate("near", ("agent", receptacle)), Predicate("closed", (receptacle,))),
                (Predicate("open", (receptacle,)), Predicate("accessible", (receptacle,))),
            )
            add(
                "Close", (receptacle,),
                (Predicate("near", ("agent", receptacle)), Predicate("open", (receptacle,))),
                (Predicate("closed", (receptacle,)),),
            )

    return tuple(sorted(producers, key=lambda item: item.producer_id))


def bounded_repair_closure(
    query: EpisodeQueryView,
    candidates: Iterable[TransitionEvidence],
    *,
    max_depth: int = 4,
) -> RepairClosure:
    if max_depth < 0:
        raise ValueError("max_depth must be non-negative")
    role_map = query_binding_map(query)
    ordered = tuple(sorted(
        (
            bind_transition(item, role_map)
            for item in candidates
            if not item.corrupted and item.action in query.available_actions
        ),
        key=lambda item: (
            item.source_task_id,
            item.transition_index,
            item.evidence_id,
        ),
    ))
    candidate_producers = tuple(
        _PredicateProducer(
            item.evidence_id,
            item.preconditions,
            item.add_effects,
            evidence_id=item.evidence_id,
        )
        for item in ordered
    )
    schema_producers = _schema_producers(query)
    all_producers = tuple(sorted(
        (*candidate_producers, *schema_producers),
        key=lambda item: item.producer_id,
    ))
    initial = _applicability_observations(query)
    reachable = set(initial)
    depths = {predicate: 0 for predicate in reachable}
    producers: dict[Predicate, list[str]] = {}
    producer_edges = sum(
        max(len(item.preconditions), 1) * len(item.effects)
        for item in all_producers
    )
    expanded_ids: set[str] = set()
    duplicate_skips = 0
    for depth in range(1, max_depth + 1):
        new_predicates: list[tuple[Predicate, str]] = []
        for producer in all_producers:
            if not set(producer.preconditions).issubset(reachable):
                continue
            if producer.evidence_id is not None:
                expanded_ids.add(producer.evidence_id)
            for effect in sorted(producer.effects):
                if effect in reachable or any(item[0] == effect for item in new_predicates):
                    duplicate_skips += 1
                    continue
                new_predicates.append((effect, producer.producer_id))
        if not new_predicates:
            break
        for predicate, evidence_id in new_predicates:
            reachable.add(predicate)
            depths[predicate] = depth
            producers.setdefault(predicate, []).append(evidence_id)
    # An unobserved leaf can leave a producer uncertain; it is not proof
    # that the action is unavailable. Keep this separate from true closure.
    possible = set(reachable)
    effects = {p for producer in all_producers for p in producer.effects}
    for producer in all_producers:
        for required in producer.preconditions:
            if required not in effects and not any(
                predicates_conflict(required, observed) for observed in initial
            ):
                possible.add(required)
    if "Open" in query.available_actions:
        possible.update(p.positive() for p in initial
                        if p.name == "pick_accessible" and p.negated)
    for _ in range(max_depth):
        added = {p for producer in all_producers
                 if set(producer.preconditions).issubset(possible)
                 for p in producer.effects} - possible
        if not added:
            break
        possible.update(added)
    return RepairClosure(
        reachable_predicates=tuple(sorted(reachable)),
        predicate_depths=dict(depths),
        producer_evidence_ids={
            predicate: tuple(sorted(values))
            for predicate, values in producers.items()
        },
        max_depth=max_depth,
        candidate_count=len(ordered),
        producer_edge_count=producer_edges,
        expanded_evidence_count=len(expanded_ids),
        duplicate_predicate_skips=duplicate_skips,
        schema_producer_count=len(schema_producers),
        uncertain_predicates=tuple(sorted(possible - reachable)),
    )


def assess_repair_compatibility(
    query: EpisodeQueryView,
    evidence: TransitionEvidence,
    closure: RepairClosure,
) -> RepairCompatibilityAssessment:
    bound = bind_transition(evidence, query_binding_map(query))
    observed = _applicability_observations(query)
    bridge_preconditions: set[Predicate] = set()
    bridge_conflicts: list[str] = []
    unknown: set[Predicate] = set()
    hard: list[str] = []
    for required in bound.preconditions:
        if required.name == "pick_accessible" and required.args:
            closed_containers = [item.args[1] for item in observed
                if item.name == "in" and not item.negated and len(item.args) == 2
                and item.args[0] == required.args[0]
                and Predicate("closed", (item.args[1],)) in observed]
            if closed_containers:
                if "Open" in query.available_actions:
                    unknown.add(required)
                else:
                    hard.extend(f"{required} blocked_by_closed({r}); Open unavailable" for r in closed_containers)
                continue
        conflicts = tuple(
            item for item in observed if predicates_conflict(required, item)
        )
        if conflicts:
            if closure.is_repairable(required):
                bridge_preconditions.add(required)
                bridge_conflicts.extend(
                    f"{required} <> {item}" for item in conflicts
                )
            elif required in closure.uncertain_predicates:
                unknown.add(required)
            else:
                hard.extend(f"{required} <> {item}" for item in conflicts)
            continue
        if required in observed:
            continue
        if closure.is_repairable(required):
            bridge_preconditions.add(required)
        else:
            unknown.add(required)
    label = INCOMPATIBLE if hard else UNKNOWN if unknown else COMPATIBLE
    return RepairCompatibilityAssessment(
        label=label,
        bridge_resolvable_preconditions=tuple(sorted(bridge_preconditions)),
        bridge_resolvable_conflicts=tuple(sorted(bridge_conflicts)),
        unknown_preconditions=tuple(sorted(unknown)),
        hard_conflicts=tuple(sorted(hard)),
    )
