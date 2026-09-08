"""Closed-loop ERA decision-step orchestration; no environment or evaluator access."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import time
from typing import Any, Mapping

from .eb_observation_adapter import EB_ACTIONS
from .ipc import ALLOWED_ACTIONS, validate_request
from .schema import EvidenceAssembly, Predicate, build_episode_query
from .structural import query_binding_map, unbound_transition_references


@dataclass(frozen=True)
class PipelineTrace:
    retrieved_demo_ids: tuple
    retrieval_scores: tuple
    source_episode_ids: tuple
    candidate_transition_ids: tuple
    filtered_transition_ids: tuple
    post_egn_ids: tuple
    selected_transition_ids: tuple
    selected_source_episode_ids: tuple
    relevance_scores: Mapping
    compatibility_predictions: Mapping
    support_source: Mapping
    supported_predicates: Mapping
    dependency_edges: tuple
    dependency_groups: tuple
    ordered_transition_ids: tuple
    selected_provenance: Mapping
    rejection_reasons: Mapping
    evidence_text: str
    query_snapshot: Mapping
    events: tuple
    prompt_token_count: int
    qwen_model_call_count: int
    retrieval_calls: int
    egn_calls: int
    assembly_calls: int
    ordering_calls: int
    structural_details: Mapping
    assembly_details: Mapping
    query_grounding: Mapping = field(default_factory=dict)

    def to_dict(self):
        result = asdict(self)
        result["post_structural_filter_ids"] = result["filtered_transition_ids"]
        return result


@dataclass(frozen=True)
class EraQwenResult:
    response: Any
    trace: PipelineTrace
    diagnostics: Mapping
    generation_trace: Mapping


def trace_checks(trace):
    ids = trace.get("selected_transition_ids", [])
    provenance = trace.get("selected_provenance", {})
    candidates = set(trace.get("candidate_transition_ids", []))
    if not ids:
        provenance_status = "NOT_EXERCISED"
    elif not provenance or not candidates:
        provenance_status = "NOT_VERIFIED"
    else:
        provenance_status = "PASS" if len(set(ids)) == len(ids) and all(
            i in candidates and provenance.get(i, {}).get("source_episode_id")
            and provenance[i].get("evidence_id") == i
            and provenance[i].get("source_episode_id") in trace.get("retrieved_demo_ids", [])
            and provenance[i].get("transition_index") is not None for i in ids) else "FAIL"
    edges = trace.get("dependency_edges", [])
    order = trace.get("ordered_transition_ids", [])
    positions = {value: index for index, value in enumerate(order)}
    groups = trace.get("dependency_groups", [])
    group_by_id = {
        evidence_id: group_index
        for group_index, group in enumerate(groups)
        for evidence_id in group
    }
    order_status = "NOT_EXERCISED" if not edges else (
        "PASS" if len(positions) == len(ids) and set(order) == set(ids) and all(
            a in positions and b in positions and (
                (a in group_by_id and group_by_id.get(a) == group_by_id.get(b))
                or positions[a] < positions[b]
            ) for a, b in edges)
        else "FAIL")
    return {"evidence_provenance_status": provenance_status, "dependency_order_status": order_status}


class EraQwenPlanner:
    def __init__(self, *, retrieve, structural_filter, egn, assemble, qwen_service,
                 deterministic_support=None, order=None, method='era'):
        self.retrieve, self.structural_filter, self.egn = retrieve, structural_filter, egn
        self.assemble, self.qwen_service = assemble, qwen_service
        self.method = method
        self.seen_requests = set()

    def plan(self, payload):
        planning_start = time.monotonic()
        request = validate_request(payload)
        if set(request.available_actions) != set(EB_ACTIONS) or set(EB_ACTIONS) != ALLOWED_ACTIONS:
            raise ValueError("prompt/schema/IPC action vocabulary mismatch")
        if not request.request_id or request.request_id in self.seen_requests:
            raise ValueError("duplicate/stale planner request")
        self.seen_requests.add(request.request_id)
        interpreted, grounding_trace = self.qwen_service.prepare_query(request)
        state = interpreted['observed_state'] if interpreted is not None else request.observation.get("observed_state", {})
        roles = interpreted['roles'] if interpreted is not None else request.roles
        goals = interpreted['goal_predicates'] if interpreted is not None else request.goal_predicates
        positive = [Predicate.parse(x) for x in state.get("positive", ())]
        negative = [Predicate.parse(x).positive().opposite() for x in state.get("negative", ())]
        query = build_episode_query({
            "episode_id": request.episode_id, "instruction": request.instruction,
            "roles": [{k: v for k, v in item.items() if k != "source"} for item in roles],
            "observed_state": positive + negative,
            "observed_object_types": interpreted['objects'] if interpreted is not None else request.observation.get("objects", ()),
            "unknown_predicates": state.get("unknown", ()),
            "anonymous_receptacle": request.observation.get("anonymous_receptacle", False),
            "goal_predicates": goals, "available_actions": request.available_actions})
        events = []
        retrieved, ranking = self.retrieve(query)
        retrieved, ranking = list(retrieved), tuple(ranking)
        events.append("retrieval_returned")
        filtered = self.structural_filter(query, retrieved)
        accepted = list(filtered.accepted)
        events.append("structural_filter_returned")
        predictions = list(self.egn(query, accepted))
        if len(predictions) != len(accepted):
            raise ValueError("candidate/prediction length mismatch")
        events.append("egn_returned")
        assembled = self.assemble(query, accepted, predictions, None)
        if not isinstance(assembled, EvidenceAssembly):
            raise TypeError("assembler must return EvidenceAssembly with its dependency order")
        events.append("assembly_returned")
        evidence_text = assembled.serialize()
        ids = tuple(item.evidence.evidence_id for item in assembled.selected)
        provenance, support, support_sources = {}, {}, {}
        for item in assembled.selected:
            evidence = item.evidence
            provenance[evidence.evidence_id] = {
                "evidence_id": evidence.evidence_id, "source_episode_id": evidence.source_task_id,
                "transition_index": evidence.transition_index, "provenance": evidence.provenance}
            support[evidence.evidence_id] = tuple(map(str, item.supported_predicates))
            support_sources[evidence.evidence_id] = {
                str(p): "direct_effect" if p in evidence.add_effects else "schema_producer"
                for p in item.supported_predicates}
        rejected = {**filtered.rejected, **assembled.rejected}
        cmp = {}
        for item, pred in zip(accepted, predictions):
            probs = tuple(pred.compatibility)
            cmp[item.evidence_id] = {
                "class": ("compatible", "unknown", "incompatible")[max(range(3), key=probs.__getitem__)],
                "probabilities": probs,
                "kept_or_rejected": "kept" if item.evidence_id in assembled.feasible_evidence_ids else "rejected",
                "rejection_reason": rejected.get(item.evidence_id)}
        response, generation = self.qwen_service.handle(request.to_dict(), assembled_evidence=evidence_text,
                                                       structured_query=interpreted)
        generation['query_grounding'] = grounding_trace
        generation['total_model_call_count'] = generation.get('model_call_count', 0) + grounding_trace['model_call_count']
        generation['total_planning_latency_seconds'] = time.monotonic() - planning_start
        events.append("qwen_returned")
        sources = tuple(dict.fromkeys(item.evidence.source_task_id for item in assembled.selected))
        trace = PipelineTrace(
            retrieved_demo_ids=tuple(str(x[0]) for x in ranking), retrieval_scores=ranking, source_episode_ids=sources,
            candidate_transition_ids=tuple(x.evidence_id for x in retrieved),
            filtered_transition_ids=tuple(x.evidence_id for x in accepted), post_egn_ids=assembled.feasible_evidence_ids,
            selected_transition_ids=ids, selected_source_episode_ids=sources,
            relevance_scores={} if self.method == 'semantic_only' else {item.evidence_id: pred.relevance for item, pred in zip(accepted, predictions)},
            compatibility_predictions={} if self.method == 'semantic_only' else cmp, support_source=support_sources, supported_predicates=support,
            dependency_edges=assembled.dependency_edges,
            dependency_groups=assembled.dependency_groups,
            ordered_transition_ids=ids,
            selected_provenance=provenance, rejection_reasons=rejected, evidence_text=evidence_text,
            query_snapshot={"observed_state": list(map(str, query.observed_state)),
                            "observed_object_types": query.observed_object_types,
                            "unknown": list(map(str, query.unknown_predicates)), "roles": list(request.roles),
                            "snapshot_roles": list(request.roles), "query_roles": [asdict(x) for x in query.roles],
                            "snapshot_goals": list(request.goal_predicates), "query_goals": list(map(str, query.goal_predicates)),
                            "snapshot_state": dict(state), "query_state": {
                                "positive": [str(x) for x in query.observed_state if not x.negated],
                                "negative": [str(x.positive()) for x in query.observed_state if x.negated],
                                "unknown": list(map(str, query.unknown_predicates))},
                            "snapshot_anonymous_receptacle": request.observation.get("anonymous_receptacle", False),
                            "query_anonymous_receptacle": query.anonymous_receptacle},
            events=tuple(events), prompt_token_count=generation.get("prompt_token_count", 0),
            qwen_model_call_count=generation['total_model_call_count'],
            retrieval_calls=events.count("retrieval_returned"), egn_calls=int(self.method != 'semantic_only'),
            assembly_calls=int(self.method not in {'semantic_only','wo_assembly'}),
            ordering_calls=int(self.method not in {'semantic_only','wo_ordering'}),
            structural_details={"binding_map": query_binding_map(query), "rejected": filtered.rejected,
                "candidates": [{"transition_id": item.evidence_id, "source_episode_id": item.source_task_id,
                    "action": item.action, "arguments": item.arguments, "argument_roles": item.argument_roles,
                    "preconditions": list(map(str, item.preconditions)), "effects": list(map(str, item.add_effects)),
                    "decision": "rejected" if item.evidence_id in filtered.rejected else "accepted",
                    "missing_references": unbound_transition_references(query, item)
                        if filtered.rejected.get(item.evidence_id) == "unbound_role" else ()}
                    for item in retrieved]},
            assembly_details={"variant":self.method, "selection_order":assembled.selection_order,
                "uncovered_goals": list(map(str, assembled.uncovered_goals)),
                "unresolved_requirements": list(map(str, assembled.unresolved_requirements)),
                "requirement_trace": [list(map(str, row)) for row in assembled.requirement_trace],
                "goal_support_trace": assembled.goal_support_trace,
                "dependency_groups": assembled.dependency_groups,
                "token_estimate": assembled.token_estimate, "rejected": assembled.rejected},
            query_grounding=grounding_trace)
        diagnostics = {**trace_checks(trace.to_dict()),
            "plan_status": plan_status(query, response.plan, response.valid, generation),
            "completeness": "NOT_ASSESSED" if not query.goal_predicates else plan_status(query, response.plan, response.valid, generation),
            "semantic_warnings": generation.get("semantic_warnings", []),
            "evidence_count": len(ids), "empty_evidence": not ids,
            "structured_query_limited": not query.roles or not query.goal_predicates or not query.observed_state,
            "query_grounding_status": grounding_trace['status'],
            "action_selection_call_count": generation.get('model_call_count', 0),
            "unknown_preserved_as_unasserted": list(state.get("unknown", ())),
            "empty_evidence_stage": None if ids else (
                "retrieval" if not retrieved else "structural" if not accepted else
                "egn_feasibility" if not assembled.feasible_evidence_ids else "assembly"),
            "one_action_selection_call": generation.get('model_call_count', 0) == 1,
            "context_interpreter_call_count": grounding_trace['model_call_count']}
        return EraQwenResult(response, trace, diagnostics, generation)


def plan_status(query, plan, response_valid, generation=None):
    generation = generation or {}
    if not response_valid:
        status = generation.get("parse_status", "PARSE_FAILURE")
        if status == "UNSUPPORTED_ACTION":
            return status
        try:
            raw = json.loads(generation.get("raw_generation", ""))
            rows = raw.get("plan") if isinstance(raw, dict) else raw
            if rows == []:
                return "EMPTY_PLAN"
            if isinstance(rows, list) and rows:
                return "ARGUMENT_ERROR"
        except (ValueError, TypeError):
            pass
        return status if status != "ok" else "PARSE_FAILURE"
    if not plan:
        return "EMPTY_PLAN"
    if not query.goal_predicates:
        return "NOT_ASSESSED"
    if generation.get("semantic_warnings"):
        return "SEMANTIC_PRECONDITION_WARNING"
    if any(g.name != "on" or g.negated for g in query.goal_predicates):
        return "NOT_ASSESSED"
    produced = {Predicate(name, (step["object"], step["receptacle"]))
                for step in plan if step["action"] == "Place" for name in ("on",)}
    return "PLAN_COMPLETE" if set(query.goal_predicates) <= produced else "INCOMPLETE_PLAN"
