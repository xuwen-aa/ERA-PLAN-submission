from __future__ import annotations

from dataclasses import dataclass, replace
import re
from typing import Iterable

from .memory import bind_transition
from .schema import EpisodeQueryView, TransitionEvidence, normalize_symbol


@dataclass(frozen=True)
class StructuralFilterResult:
    accepted: tuple[TransitionEvidence, ...]
    rejected: dict[str, str]


_ROLE_PLACEHOLDERS = frozenset(
    {
        "target",
        "carrier",
        "destination",
        "switch",
        "tool",
        "workspace",
        "container",
        "location",
        "object",
    }
)
_AUXILIARY_ROLE_RE = re.compile(r"^auxiliary_[0-9]+$")


def query_binding_map(query: EpisodeQueryView) -> dict[str, str]:
    bindings = query.role_map()
    if "destination" in bindings:
        bindings.setdefault("workspace", bindings["destination"])
    if set(query.available_actions) & {"Navigate", "Pick", "Place", "Open", "Close"}:
        objects = tuple(dict.fromkeys(
            value
            for role, value in bindings.items()
            if "object" in role or role.startswith("obj")
        ))
        receptacles = tuple(dict.fromkeys(
            value
            for role, value in bindings.items()
            if "receptacle" in role or "recep" in role
        ))
        for index, value in enumerate(objects, start=1):
            bindings.setdefault(f"object{index}", value)
            bindings.setdefault(f"target_object{index}", value)
        for index, value in enumerate(receptacles, start=1):
            bindings.setdefault(f"receptacle{index}", value)
            bindings.setdefault(f"target_receptacle{index}", value)
        if objects:
            bindings.setdefault("object", objects[0])
            bindings.setdefault("target_object", objects[0])
        if receptacles:
            bindings.setdefault("receptacle", receptacles[0])
            bindings.setdefault("target_receptacle", receptacles[0])
    return bindings


def _is_role_placeholder(symbol: str) -> bool:
    return symbol in _ROLE_PLACEHOLDERS or _AUXILIARY_ROLE_RE.fullmatch(symbol) is not None


def unbound_transition_references(
    query: EpisodeQueryView,
    evidence: TransitionEvidence,
) -> tuple[str, ...]:
    evidence = project_navigation_context(query, evidence)
    bindings = query_binding_map(query)
    observed_types = set(query.observed_object_types)
    resolved_roles = set(bindings)
    resolved_objects = set(bindings.values()) | observed_types | {"agent"}
    missing: set[str] = set()
    for role, argument in zip(evidence.argument_roles, evidence.arguments):
        normalized_argument = normalize_symbol(argument)
        if role in bindings:
            resolved_roles.add(role)
            resolved_objects.add(bindings[role])
        elif normalized_argument in observed_types:
            resolved_roles.add(role)
            resolved_objects.add(normalized_argument)
        else:
            missing.add("role:" + role)
    bound = bind_transition(evidence, bindings)
    resolved_objects.update(bound.arguments)
    predicates = (
        *bound.preconditions,
        *bound.add_effects,
        *bound.delete_effects,
    )
    for predicate in predicates:
        for argument in predicate.args:
            if _is_role_placeholder(argument) and argument not in resolved_roles:
                missing.add("role:" + argument)
            elif not _is_role_placeholder(argument) and argument not in resolved_objects:
                missing.add("object:" + argument)
    return tuple(sorted(missing))


def unbound_role_references(
    query: EpisodeQueryView,
    evidence: TransitionEvidence,
) -> tuple[str, ...]:
    return unbound_transition_references(query, evidence)


def project_navigation_context(query, evidence):
    if (evidence.action != "Navigate"
            or evidence.provenance != "validated_language_rearrangement_subgoal_path"):
        return evidence
    bindings = query_binding_map(query)
    known = set(bindings.values()) | set(query.observed_object_types) | {"agent"}
    spatial = {"robot_at", "robot_at_obj", "robot_at_closest", "near"}
    observed = set(evidence.observed_delete_effects)
    # Retain raw historical deltas, but do not transfer unbound old locations.
    deletes = tuple(p for p in evidence.delete_effects if not (
        p in observed and p.name in spatial
        and any(bindings.get(a, a) not in known for a in p.args)))
    return replace(evidence, delete_effects=deletes)


def structural_filter(
    query: EpisodeQueryView,
    candidates: Iterable[TransitionEvidence],
) -> StructuralFilterResult:
    bindings = query_binding_map(query)
    accepted: list[TransitionEvidence] = []
    rejected: dict[str, str] = {}
    for raw in candidates:
        if raw.corrupted:
            rejected[raw.evidence_id] = "explicit_conflict"
            continue
        if raw.action not in query.available_actions:
            rejected[raw.evidence_id] = "action_not_available"
            continue
        if raw.action == "Navigate" and any("object" in role and "receptacle" not in role for role in raw.argument_roles):
            rejected[raw.evidence_id] = "nav_target_invalid"
            continue
        if raw.action == "Pick" and any("receptacle" in role for role in raw.argument_roles):
            rejected[raw.evidence_id] = "action_type_invalid"
            continue
        if raw.action == "Place" and raw.argument_roles and "object" not in raw.argument_roles[0]:
            rejected[raw.evidence_id] = "action_type_invalid"
            continue
        raw = project_navigation_context(query, raw)
        missing_references = unbound_transition_references(query, raw)
        if missing_references:
            rejected[raw.evidence_id] = "unbound_role"
            continue
        bound = bind_transition(raw, bindings)
        accepted.append(bound)
    return StructuralFilterResult(tuple(accepted), rejected)
