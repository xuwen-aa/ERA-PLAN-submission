from __future__ import annotations

from .compatibility_decision import compatibility_decision

from collections import defaultdict
from dataclasses import dataclass

from .bridges import candidate_bridge_predicates
from .domain import predicates_conflict
from .goal_support import resolve_goal_support
from .memory import bind_transition
from .schema import (
    EpisodeQueryView,
    EvidenceAssembly,
    GroundingPrediction,
    Predicate,
    SelectedTransition,
    TransitionEvidence,
)
from .structural import query_binding_map, unbound_transition_references


@dataclass(frozen=True)
class AssemblyConfig:
    relevance_threshold: float = 0.5
    incompatible_threshold: float = 0.5
    support_threshold: float = 0.5
    max_evidence: int = 10
    token_budget: int = 1500
    enforce_structural_constraints: bool = True
    max_requirement_depth: int = 4
    use_goal_bridge_coverage: bool = True
    use_learned_support: bool = False

    def __post_init__(self) -> None:
        if self.use_learned_support:
            raise ValueError("runtime learned support is not part of the two-head ERA-Plan method")


@dataclass(frozen=True)
class FeasibleEvidencePool:
    eligible: tuple[tuple[TransitionEvidence, GroundingPrediction], ...]
    rejected: dict[str, str]
    bridge_predicates: tuple[Predicate, ...]

    @property
    def evidence_ids(self) -> tuple[str, ...]:
        return tuple(item.evidence_id for item, _ in self.eligible)


def _estimate_tokens(evidence: TransitionEvidence) -> int:
    return max(1, int(len(evidence.retrieval_text().split()) * 1.35))


def _strongly_connected_components(
    node_ids: tuple[str, ...], edges: set[tuple[str, str]]
) -> tuple[tuple[str, ...], ...]:
    outgoing: dict[str, list[str]] = defaultdict(list)
    for source, target in sorted(edges):
        outgoing[source].append(target)
    index = 0
    indices: dict[str, int] = {}
    lowlinks: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    components: list[tuple[str, ...]] = []

    def visit(node: str) -> None:
        nonlocal index
        indices[node] = lowlinks[node] = index
        index += 1
        stack.append(node)
        on_stack.add(node)
        for target in outgoing.get(node, ()):
            if target not in indices:
                visit(target)
                lowlinks[node] = min(lowlinks[node], lowlinks[target])
            elif target in on_stack:
                lowlinks[node] = min(lowlinks[node], indices[target])
        if lowlinks[node] == indices[node]:
            component = []
            while True:
                member = stack.pop()
                on_stack.remove(member)
                component.append(member)
                if member == node:
                    break
            components.append(tuple(sorted(component)))

    for node in sorted(node_ids):
        if node not in indices:
            visit(node)
    return tuple(components)


def _dependency_order(
    selected: list[SelectedTransition],
    edges: set[tuple[str, str]],
    observed: set[Predicate],
) -> tuple[
    list[SelectedTransition],
    tuple[tuple[str, str], ...],
    tuple[tuple[str, ...], ...],
    tuple[tuple[str, ...], ...],
]:
    by_id = {item.evidence.evidence_id: item for item in selected}
    valid_edges = {(a, b) for a, b in edges if a in by_id and b in by_id and a != b}
    components = _strongly_connected_components(tuple(by_id), valid_edges)
    component_by_node = {
        node: component_index
        for component_index, component in enumerate(components)
        for node in component
    }
    cyclic_groups = tuple(component for component in components if len(component) > 1)
    unsupported_groups: list[tuple[str, ...]] = []
    for component in cyclic_groups:
        members = set(component)
        external_effects = set(observed)
        external_effects.update(
            effect
            for evidence_id, item in by_id.items()
            if evidence_id not in members
            for effect in item.evidence.add_effects
        )
        has_entry = False
        for target_id in component:
            target = by_id[target_id]
            cyclic_requirements = {
                predicate
                for source_id in component
                for predicate in by_id[source_id].evidence.add_effects
                if predicate in target.unsupported_preconditions
            }
            if cyclic_requirements and cyclic_requirements <= external_effects:
                has_entry = True
                break
        if not has_entry:
            unsupported_groups.append(component)

    component_edges = {
        (component_by_node[source], component_by_node[target])
        for source, target in valid_edges
        if component_by_node[source] != component_by_node[target]
    }
    incoming = {index: 0 for index in range(len(components))}
    outgoing: dict[int, list[int]] = defaultdict(list)
    for source, target in component_edges:
        outgoing[source].append(target)
        incoming[target] += 1

    def component_key(component_index: int) -> tuple[int, str]:
        items = [by_id[node] for node in components[component_index]]
        return min((item.evidence.transition_index, item.evidence.evidence_id) for item in items)

    ready = sorted((index for index, count in incoming.items() if count == 0), key=component_key)
    ordered_components: list[int] = []
    while ready:
        source = ready.pop(0)
        ordered_components.append(source)
        for target in sorted(outgoing[source], key=component_key):
            incoming[target] -= 1
            if incoming[target] == 0:
                ready.append(target)
                ready.sort(key=component_key)
    if len(ordered_components) != len(components):
        raise RuntimeError("SCC condensation graph must be acyclic")

    ordered = []
    for component_index in ordered_components:
        members = sorted(
            (by_id[node] for node in components[component_index]),
            key=lambda item: (item.evidence.transition_index, item.evidence.evidence_id),
        )
        ordered.extend(members)
    return (
        ordered,
        tuple(sorted(valid_edges)),
        tuple(sorted(cyclic_groups)),
        tuple(sorted(unsupported_groups)),
    )


class ConstraintEvidenceAssembler:
    def __init__(self, config: AssemblyConfig):
        self.config = config

    def assemble(
        self,
        query: EpisodeQueryView,
        candidates: list[TransitionEvidence],
        predictions: list[GroundingPrediction],
        *,
        bridge_predicates: tuple[Predicate, ...] | None = None,
    ) -> EvidenceAssembly:
        pool = self.filter_feasible(
            query,
            candidates,
            predictions,
            bridge_predicates=bridge_predicates,
        )
        return self.assemble_feasible(query, pool)

    def filter_feasible(
        self,
        query: EpisodeQueryView,
        candidates: list[TransitionEvidence],
        predictions: list[GroundingPrediction],
        *,
        bridge_predicates: tuple[Predicate, ...] | None = None,
    ) -> FeasibleEvidencePool:
        if len(candidates) != len(predictions):
            raise ValueError("candidate/prediction length mismatch")
        role_map = query_binding_map(query)
        goals = set(query.goal_predicates)
        rejected: dict[str, str] = {}
        structurally_valid: list[tuple[TransitionEvidence, GroundingPrediction]] = []
        for raw, prediction in zip(candidates, predictions):
            bound = bind_transition(raw, role_map)
            evidence_id = bound.evidence_id
            if self.config.enforce_structural_constraints:
                if bound.action not in query.available_actions:
                    rejected[evidence_id] = "action_not_available"
                    continue
                if raw.corrupted:
                    rejected[evidence_id] = "explicit_conflict"
                    continue
                missing_references = unbound_transition_references(query, raw)
                if missing_references:
                    rejected[evidence_id] = "unbound_role"
                    continue
                if any(
                    any(predicates_conflict(effect, goal) for goal in query.goal_predicates)
                    for effect in bound.add_effects
                ):
                    rejected[evidence_id] = "goal_conflict"
                    continue
            structurally_valid.append((bound, prediction))

        bridges = tuple(sorted(set(
            bridge_predicates
            if bridge_predicates is not None
            else candidate_bridge_predicates(query, (item for item, _ in structurally_valid))
        )))
        required = goals | set(bridges)
        eligible: list[tuple[TransitionEvidence, GroundingPrediction]] = []
        for bound, prediction in structurally_valid:
            evidence_id = bound.evidence_id
            deterministic_support = bool(set(bound.add_effects) & required) or any(
                resolve_goal_support(bound, goal).support_type != "none" for goal in goals
            )
            if compatibility_decision(prediction.compatibility, self.config.incompatible_threshold) == 2:
                rejected[evidence_id] = "hard_state_incompatible"
                continue
            if prediction.relevance < self.config.relevance_threshold:
                rejected[evidence_id] = "low_relevance"
                continue
            if not deterministic_support:
                rejected[evidence_id] = "no_deterministic_goal_or_bridge_support"
                continue
            eligible.append((bound, prediction))
        return FeasibleEvidencePool(tuple(eligible), rejected, bridges)

    def assemble_feasible(
        self,
        query: EpisodeQueryView,
        pool: FeasibleEvidencePool,
    ) -> EvidenceAssembly:
        role_map = query_binding_map(query)
        observed = set(query.observed_state)
        goals = set(query.goal_predicates)
        rejected = dict(pool.rejected)
        eligible = list(pool.eligible)
        support_proofs = {
            evidence.evidence_id: tuple(resolve_goal_support(evidence, goal) for goal in sorted(goals))
            for evidence, _ in eligible
        }
        goal_coverage = {
            evidence_id: {proof.goal for proof in proofs if proof.support_type != 'none'}
            for evidence_id, proofs in support_proofs.items()
        }
        support_trace = tuple(
            row
            for evidence_id, proofs in support_proofs.items()
            for row in ([proof.to_trace(evidence_id) for proof in proofs] or [{
                'evidence_id': evidence_id, 'goal': None, 'support_type': 'none',
                'supported_goal': None, 'spatial_witness': None,
                'completion_witness': None, 'rejection_reason': 'no_goal_predicates'}])
        )
        bridges = set(pool.bridge_predicates)
        unmet = set(query.goal_predicates) - observed
        requirement_trace: list[tuple[Predicate, ...]] = [tuple(sorted(unmet))]
        requirement_depth = {item: 0 for item in unmet}
        visited_requirements = set(unmet)
        unresolved_requirements: set[Predicate] = set()
        selected: list[SelectedTransition] = []
        selected_ids: set[str] = set()
        produced = set(observed)
        token_count = 0
        while unmet and len(selected) < self.config.max_evidence:
            ranked = []
            all_effects = {effect for evidence, _ in eligible for effect in evidence.add_effects}
            for evidence, prediction in eligible:
                if evidence.evidence_id in selected_ids:
                    continue
                covered = (set(evidence.add_effects) | goal_coverage[evidence.evidence_id]) & unmet
                if not covered:
                    continue
                unsupported = {
                    item for item in evidence.preconditions if item not in produced and item not in all_effects
                }
                direct_goals = len(covered & goals)
                bridge_coverage = len(covered & bridges)
                estimate = _estimate_tokens(evidence)
                objective = (
                    direct_goals if self.config.use_goal_bridge_coverage else 0,
                    bridge_coverage if self.config.use_goal_bridge_coverage else 0,
                    -len(unsupported),
                    -(len(selected) + 1),
                    -(token_count + estimate),
                )
                support_confidence = max(prediction.support, default=0.0)
                confidence = prediction.relevance + prediction.compatible_or_unknown + support_confidence
                key = (
                    objective,
                    confidence,
                    -evidence.transition_index,
                    evidence.evidence_id,
                )
                ranked.append((key, evidence, prediction, covered))
            if not ranked:
                break
            _, evidence, prediction, covered = max(ranked, key=lambda item: item[0])
            estimate = _estimate_tokens(evidence)
            if token_count + estimate > self.config.token_budget:
                rejected[evidence.evidence_id] = "token_budget"
                eligible = [(item, score) for item, score in eligible if item.evidence_id != evidence.evidence_id]
                continue
            unsupported = tuple(item for item in evidence.preconditions if item not in produced)
            selected.append(
                SelectedTransition(
                    evidence=evidence,
                    prediction=prediction,
                    bound_arguments=evidence.arguments,
                    supported_predicates=tuple(sorted(covered)),
                    unsupported_preconditions=unsupported,
                )
            )
            selected_ids.add(evidence.evidence_id)
            token_count += estimate
            produced.update(evidence.add_effects)
            unmet.difference_update(covered)
            next_depth = min(
                (requirement_depth.get(item, 0) for item in covered),
                default=0,
            ) + 1
            for item in evidence.preconditions:
                if item in produced:
                    continue
                if item in visited_requirements:
                    unmet.add(item)
                    continue
                visited_requirements.add(item)
                requirement_depth[item] = next_depth
                if next_depth <= self.config.max_requirement_depth:
                    unmet.add(item)
                else:
                    unresolved_requirements.add(item)
            requirement_trace.append(tuple(sorted(unmet)))

        edges: set[tuple[str, str]] = set()
        for source in selected:
            for downstream in selected:
                if source is downstream:
                    continue
                # Only preconditions that were unresolved when the target was
                # selected induce a bridge dependency. Using every mutable
                # precondition creates false cycles such as Put(hand_empty)
                # -> Pickup -> Put.
                if set(source.evidence.add_effects) & set(downstream.unsupported_preconditions):
                    edges.add((source.evidence.evidence_id, downstream.evidence.evidence_id))
        ordered, ordered_edges, dependency_groups, unsupported_groups = _dependency_order(
            selected, edges, observed
        )
        if unsupported_groups:
            unsupported_ids = {evidence_id for group in unsupported_groups for evidence_id in group}
            for evidence_id in unsupported_ids:
                rejected[evidence_id] = "unresolved_dependency_cycle"
            selected = [
                item for item in selected if item.evidence.evidence_id not in unsupported_ids
            ]
            selected_ids.difference_update(unsupported_ids)
            ordered, ordered_edges, dependency_groups, remaining_unsupported = _dependency_order(
                selected, edges, observed
            )
            if remaining_unsupported:
                raise RuntimeError("unresolved dependency cycle survived deterministic rejection")
        achieved = observed | {effect for item in ordered for effect in item.evidence.add_effects}
        unresolved_requirements.update(unmet)
        unresolved_requirements.update(
            predicate
            for item in ordered
            for predicate in item.unsupported_preconditions
            if predicate not in achieved
        )
        covered_goals = {goal for item in ordered for goal in goal_coverage[item.evidence.evidence_id]}
        uncovered_goals = tuple(goal for goal in query.goal_predicates if goal not in achieved | covered_goals)
        for evidence, _ in eligible:
            if evidence.evidence_id not in selected_ids and evidence.evidence_id not in rejected:
                rejected[evidence.evidence_id] = "redundant_or_not_required"
        return EvidenceAssembly(
            selected=tuple(ordered),
            dependency_edges=ordered_edges,
            rejected=rejected,
            uncovered_goals=uncovered_goals,
            token_estimate=token_count,
            requirement_trace=tuple(requirement_trace),
            unresolved_requirements=tuple(sorted(unresolved_requirements)),
            feasible_evidence_ids=pool.evidence_ids,
            goal_support_trace=support_trace,
            dependency_groups=dependency_groups,
            selection_order=tuple(item.evidence.evidence_id for item in selected),
        )
