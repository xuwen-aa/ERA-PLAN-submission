from __future__ import annotations

import hashlib
import json
import pickle
import random
import re
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .memory import TransitionEvidenceMemory
from .schema import EpisodeQueryView, Predicate, RoleBinding, TransitionEvidence, normalize_symbol


EB_ACTIONS = ("Navigate", "Pick", "Place", "Open", "Close")
EB_PREDICATES = (
    "visible",
    "reachable",
    "open",
    "closed",
    "inside",
    "on",
    "holding",
    "hand_empty",
    "near",
    "accessible",
    "robot_at",
    "robot_at_obj",
    "robot_at_closest",
    "pick_accessible",
)

_ROLE_BY_KEY = {
    "source_receptacle_name": "source_receptacle",
    "target_receptacle_name": "target_receptacle",
    "target_object_name": "target_object",
    "object1": "object1",
    "object2": "object2",
    "receptacle1": "receptacle1",
    "receptacle2": "receptacle2",
    "source_recep_1": "source_receptacle1",
    "source_recep_2": "source_receptacle2",
    "targ_recep": "target_receptacle",
}

_PREDICATE_ALIASES = {
    "not_holding": "hand_empty",
    "on_top": "on",
    "at": "on",
    "opened_cab": "open",
    "opened_fridge": "open",
    "closed_cab": "closed",
    "closed_fridge": "closed",
}

_SPATIAL_NAMES = {"near", "robot_at", "robot_at_obj", "robot_at_closest"}
_ENTITY_ALIASES = {"rubriks_cube": "rubiks_cube", "077_rubiks_cube_:0000": "rubiks_cube"}


def _entity_symbol(value: str) -> str:
    value = normalize_symbol(value)
    return _ENTITY_ALIASES.get(value, value)


@dataclass(frozen=True)
class EBSplit:
    memory: tuple[dict[str, Any], ...]
    egn_train: tuple[dict[str, Any], ...]
    development: tuple[dict[str, Any], ...]
    template_groups: Mapping[str, tuple[str, ...]]


@dataclass(frozen=True)
class LeakageAudit:
    passed: bool
    episode_overlap: int
    exact_instruction_overlap: int
    parameterized_tuple_overlap: int
    template_group_overlap: int
    partition_sizes: Mapping[str, int]


@dataclass(frozen=True)
class ReferenceGraph:
    transitions: tuple[TransitionEvidence, ...]
    edges: tuple[tuple[str, str], ...]
    unresolved_steps: tuple[int, ...]


@dataclass(frozen=True)
class ObservationAdapterOutput:
    episode_id: str
    instruction: str
    detected_objects: tuple[str, ...]
    detected_receptacles: tuple[str, ...]
    observable_predicates: tuple[Predicate, ...]
    unknown_predicates: tuple[Predicate, ...]
    roles: tuple[RoleBinding, ...]
    goal_predicates: tuple[Predicate, ...]
    reference_candidates: Mapping[str, tuple[str, ...]]


def load_episode_pickle(path: str | Path) -> dict[str, Any]:
    with Path(path).open("rb") as handle:
        payload = pickle.load(handle)
    if not isinstance(payload, dict) or not isinstance(payload.get("all_eps"), list):
        raise ValueError("unsupported Language Rearrangement dataset payload")
    return payload


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _instruction_key(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _parameter_tuple(episode: Mapping[str, Any]) -> tuple[str, ...]:
    entities = episode.get("sampled_entities") or {}
    return (
        str(episode.get("instruct_id", "")),
        *(f"{key}={normalize_symbol(value)}" for key, value in sorted(entities.items())),
    )


def partition_training_episodes(
    episodes: Sequence[dict[str, Any]],
    *,
    seed: int,
) -> EBSplit:
    by_template: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for episode in episodes:
        by_template[str(episode.get("instruct_id", "unknown"))].append(episode)
    if len(by_template) < 3:
        raise ValueError("at least three instruction-template groups are required")

    groups = list(by_template)
    random.Random(seed).shuffle(groups)
    targets = {"memory": 0.70, "egn_train": 0.15, "development": 0.15}
    assigned: dict[str, list[str]] = {name: [] for name in targets}
    counts = {name: 0 for name in targets}
    total = len(episodes)
    for group in sorted(groups, key=lambda key: (-len(by_template[key]), groups.index(key))):
        destination = min(
            targets,
            key=lambda name: (
                counts[name] / max(total * targets[name], 1),
                len(assigned[name]),
                name,
            ),
        )
        assigned[destination].append(group)
        counts[destination] += len(by_template[group])

    partitions = {
        name: tuple(episode for group in assigned[name] for episode in by_template[group])
        for name in targets
    }
    return EBSplit(
        memory=partitions["memory"],
        egn_train=partitions["egn_train"],
        development=partitions["development"],
        template_groups={name: tuple(sorted(values)) for name, values in assigned.items()},
    )


def audit_split(split: EBSplit) -> LeakageAudit:
    partitions = {
        "memory": split.memory,
        "egn_train": split.egn_train,
        "development": split.development,
    }

    def overlap_count(projector) -> int:
        seen: set[Any] = set()
        overlap: set[Any] = set()
        for rows in partitions.values():
            current = {projector(row) for row in rows}
            overlap.update(seen & current)
            seen.update(current)
        return len(overlap)

    template_sets = [set(values) for values in split.template_groups.values()]
    template_overlap = sum(
        len(template_sets[i] & template_sets[j])
        for i in range(len(template_sets))
        for j in range(i + 1, len(template_sets))
    )
    result = LeakageAudit(
        passed=False,
        episode_overlap=overlap_count(lambda row: str(row["episode_id"])),
        exact_instruction_overlap=overlap_count(lambda row: _instruction_key(row["instruction"])),
        parameterized_tuple_overlap=overlap_count(_parameter_tuple),
        template_group_overlap=template_overlap,
        partition_sizes={name: len(rows) for name, rows in partitions.items()},
    )
    return LeakageAudit(
        passed=not any(
            (
                result.episode_overlap,
                result.exact_instruction_overlap,
                result.parameterized_tuple_overlap,
                result.template_group_overlap,
            )
        ),
        episode_overlap=result.episode_overlap,
        exact_instruction_overlap=result.exact_instruction_overlap,
        parameterized_tuple_overlap=result.parameterized_tuple_overlap,
        template_group_overlap=result.template_group_overlap,
        partition_sizes=result.partition_sizes,
    )


def _parse_raw_predicate(value: str) -> Predicate:
    parsed = Predicate.parse(value, observed=False)
    name = _PREDICATE_ALIASES.get(parsed.name, parsed.name)
    args = parsed.args
    if name == "near" and len(args) == 1:
        args = ("agent", args[0])
    if name == "inside":
        name = "in"
    return Predicate(name, args, parsed.negated, observed=False)


def _state(values: Iterable[str]) -> frozenset[Predicate]:
    return frozenset(_parse_raw_predicate(value) for value in values)


def _entity_role_map(episode: Mapping[str, Any]) -> dict[str, str]:
    roles: dict[str, str] = {}
    entities = episode.get("sampled_entities") or {}
    for key, value in entities.items():
        role = _ROLE_BY_KEY.get(key)
        if role is None:
            match = re.fullmatch(r"(?:target_)?obj(?:ect)?_?(\d+)", key)
            if match:
                role = f"target_object{match.group(1)}"
            else:
                match = re.fullmatch(r"(?:targ|target)_?recep(?:tacle)?_?(\d+)", key)
                if match:
                    role = f"target_receptacle{match.group(1)}"
        if role is None:
            match = re.fullmatch(r"source_?recep(?:tacle)?_?(\d+)", key)
            if match:
                role = f"source_receptacle{match.group(1)}"
        role = role or normalize_symbol(key)
        normalized = _entity_symbol(value)
        roles[normalized] = role
        if key.startswith("object") or key == "target_object_name":
            roles[normalized.replace("_", "")] = role
    return roles


def _abstract_arg(value: str, role_map: Mapping[str, str]) -> str:
    normalized = _entity_symbol(value)
    if normalized in role_map:
        return role_map[normalized]
    compact = normalized.replace("_", "")
    matches = [role for token, role in role_map.items() if token and token.replace("_", "") in compact]
    return sorted(set(matches))[0] if matches else normalized


def _abstract_predicate(item: Predicate, role_map: Mapping[str, str]) -> Predicate:
    args = tuple("agent" if arg == "agent" else _abstract_arg(arg, role_map) for arg in item.args)
    return Predicate(item.name, args, item.negated, observed=False)


def _primary_near_argument(
    states: Sequence[frozenset[Predicate]],
    index: int,
    role_map: Mapping[str, str],
) -> str | None:
    current = states[index]
    previous = states[index - 1] if index else frozenset()
    current_added = current - previous
    placement = next(
        (
            item
            for item in current_added
            if item.name in {"on", "in"} and len(item.args) == 2
        ),
        None,
    )
    if placement:
        return _abstract_arg(placement.args[1], role_map)
    for future in states[index + 1 :]:
        added = future - current
        holding = next((item for item in added if item.name == "holding"), None)
        if holding:
            # A pickup identifies the object, not a navigation destination.
            # Recover the preceding container only when it is explicitly present.
            obj = holding.args[0]
            source = next((item.args[1] for item in current
                           if item.name in {"on", "in"} and len(item.args) == 2
                           and item.args[0] == obj), None)
            if source is not None:
                return _abstract_arg(source, role_map)
            source_roles = sorted(
                value for value, role in role_map.items()
                if role.startswith("source_receptacle")
            )
            if source_roles:
                return _abstract_arg(source_roles[0], role_map)
            return None
        placement = next((item for item in added if item.name in {"on", "in"} and len(item.args) == 2), None)
        if placement:
            return _abstract_arg(placement.args[1], role_map)
        articulation = next((item for item in added if item.name in {"open", "closed"}), None)
        if articulation:
            return _abstract_arg(articulation.args[0], role_map)
        if any(item.name not in _SPATIAL_NAMES | {"holding"} for item in added):
            break
    near = sorted(item.args[-1] for item in current if item.name in _SPATIAL_NAMES and item.args)
    return _abstract_arg(near[0], role_map) if near else None


def _infer_step(
    episode: Mapping[str, Any],
    states: Sequence[frozenset[Predicate]],
    index: int,
) -> TransitionEvidence | None:
    previous = states[index - 1] if index else frozenset({Predicate("hand_empty", observed=False)})
    current = states[index]
    added = current - previous
    deleted = previous - current
    role_map = _entity_role_map(episode)
    persisted = tuple(
        _abstract_predicate(item, role_map) for item in current & previous
    )

    holding = next((item for item in added if item.name == "holding"), None)
    released = next((item for item in deleted if item.name == "holding"), None)
    opened = next((item for item in added if item.name == "open"), None)
    closed = next((item for item in added if item.name == "closed"), None)

    action: str
    arguments: tuple[str, ...]
    roles: tuple[str, ...]
    preconditions: tuple[Predicate, ...]
    effects: tuple[Predicate, ...]
    deletes: tuple[Predicate, ...]
    derived: tuple[Predicate, ...] = ()

    if holding:
        obj = _abstract_arg(holding.args[0], role_map)
        action, arguments, roles = "Pick", (obj,), (obj,)
        preconditions = (Predicate("hand_empty", observed=False), Predicate("reachable", (obj,), observed=False), Predicate("pick_accessible", (obj,), observed=False))
        effects = (Predicate("holding", (obj,), observed=False),)
        deletes = (Predicate("hand_empty", observed=False),)
    elif released:
        obj = _abstract_arg(released.args[0], role_map)
        goal_relations = [
            item
            for item in _goal_predicates(episode, role_map)
            if item.name in {"on", "in"} and item.args and item.args[0] == obj
        ]
        state_relations = [
            _abstract_predicate(item, role_map)
            for item in current | previous
            if item.name in {"on", "in"} and item.args
            and _abstract_arg(item.args[0], role_map) == obj
        ]
        relation = next(iter(sorted(goal_relations or state_relations)), None)
        if relation is None:
            return None
        receptacle = relation.args[1]
        action, arguments, roles = "Place", (obj, receptacle), (obj, receptacle)
        preconditions = (
            Predicate("holding", (obj,), observed=False),
            Predicate("near", ("agent", receptacle), observed=False),
        )
        effects = (
            relation,
            Predicate("hand_empty", observed=False),
        )
        deletes = (Predicate("holding", (obj,), observed=False),)
    elif opened or closed:
        effect = opened or closed
        assert effect is not None
        receptacle = _abstract_arg(effect.args[0], role_map)
        action = "Open" if opened else "Close"
        arguments, roles = (receptacle,), (receptacle,)
        required = "closed" if action == "Open" else "open"
        preconditions = (
            Predicate("near", ("agent", receptacle), observed=False),
            Predicate(required, (receptacle,), observed=False),
        )
        effects = (Predicate(effect.name, (receptacle,), observed=False),)
        deletes = (Predicate(required, (receptacle,), observed=False),)
    elif any(item.name in _SPATIAL_NAMES for item in added | deleted):
        destination = _primary_near_argument(states, index, role_map)
        if destination is None:
            return None
        action, arguments, roles = "Navigate", (destination,), (destination,)
        preconditions = ()
        effects = (Predicate("near", ("agent", destination), observed=False),)
        deletes = tuple(_abstract_predicate(item, role_map) for item in deleted if item.name in _SPATIAL_NAMES)
        derived = tuple(
            sorted(
                _abstract_predicate(item, role_map)
                for item in added
                if (
                    item.name in {"on", "in"}
                    or (
                        item.name in _SPATIAL_NAMES
                        and _abstract_arg(item.args[-1], role_map) != destination
                    )
                )
            )
        )
    else:
        return None

    # Subgoal states are cumulative; predicates that remain true across the
    # transition are frame conditions, not effects caused by this action.
    effects = tuple(item for item in effects if item not in persisted)

    source_id = str(episode["episode_id"])
    evidence_id = f"lr:{source_id}:{index}"
    goals = tuple(sorted(_goal_predicates(episode, role_map)))
    return TransitionEvidence(
        evidence_id=evidence_id,
        source_task_id=source_id,
        source_instruction=str(episode["instruction"]),
        task_type=str(episode.get("instruct_id", "language_rearrangement")),
        transition_index=index,
        action=action,
        arguments=arguments,
        argument_roles=roles,
        preconditions=preconditions,
        add_effects=effects,
        delete_effects=deletes,
        source_goals=goals,
        successful=True,
        provenance="validated_language_rearrangement_subgoal_path",
        source_trajectory=f"lr_train:{source_id}",
        scene=str(episode.get("scene_id", "")),
        simulator_version="habitat_0.3.0",
        replay_status="validated_success_path",
        observed_add_effects=tuple(sorted(_abstract_predicate(item, role_map) for item in added)),
        observed_delete_effects=tuple(sorted(_abstract_predicate(item, role_map) for item in deleted)),
        derived_add_effects=derived,
        persisted_predicates=tuple(sorted(_abstract_predicate(item, role_map) for item in persisted)),
        effect_semantics_version="eb_habitat_validated_subgoal_delta_v1",
    )


def _goal_predicates(episode: Mapping[str, Any], role_map: Mapping[str, str]) -> set[Predicate]:
    goal = episode.get("goal_preds") or {}
    values = goal.get("sub_exprs") or []
    variables = {
        normalize_symbol(item.get("name")): role_map.get(_entity_symbol(item.get("expr_type")))
        for item in goal.get("inputs", ())
        if item.get("name") and item.get("expr_type")
    }
    result: set[Predicate] = set()
    for value in values:
        parsed = _parse_raw_predicate(str(value))
        parsed = Predicate(
            parsed.name,
            tuple(variables.get(argument) or argument for argument in parsed.args),
            parsed.negated,
            observed=False,
        )
        result.add(_abstract_predicate(parsed, role_map))
    return result


def training_query_from_episode(episode: Mapping[str, Any]) -> EpisodeQueryView:
    """Build supervision-only input from Language Rearrangement annotations."""

    role_map = _entity_role_map(episode)
    role_values: dict[str, str] = {}
    for entity, role in role_map.items():
        role_values.setdefault(role, entity)
    roles = tuple(
        RoleBinding(role=role, object_type=entity)
        for role, entity in sorted(role_values.items())
    )

    def bind(item: Predicate) -> Predicate:
        abstracted = _abstract_predicate(item, role_map)
        return Predicate(
            abstracted.name,
            tuple(role_values.get(argument, argument) for argument in abstracted.args),
            abstracted.negated,
            observed=abstracted.observed,
        )

    initial_values = {
        bind(item) for item in _state((episode.get("subgoals") or [[]])[0])
    }
    if not any(item.name == "holding" for item in initial_values):
        initial_values.add(Predicate("hand_empty"))
    initial = tuple(sorted(initial_values))
    goals = tuple(sorted(bind(item) for item in _goal_predicates(episode, role_map)))
    return EpisodeQueryView(
        episode_id=str(episode["episode_id"]),
        instruction=str(episode["instruction"]),
        roles=roles,
        observed_state=initial,
        goal_predicates=goals,
        available_actions=EB_ACTIONS,
        task_type=str(episode.get("instruct_id", "language_rearrangement")),
        observed_object_types=tuple(sorted(set(role_map))),
    )


def adapter_output_from_json(payload: Mapping[str, Any]) -> ObservationAdapterOutput:
    forbidden = {
        "goal_preds", "subgoals", "expert_plan", "trajectory", "simulator_state",
        "object_instance_ids", "future_observation",
    }
    leaked = sorted(forbidden & set(payload))
    if leaked:
        raise ValueError(f"privileged fields in observation-adapter output: {leaked}")
    roles = tuple(
        RoleBinding(
            role=str(item["role"]),
            object_type=str(item["object_type"]),
            object_id=None,
        )
        for item in payload.get("roles", ())
    )
    return ObservationAdapterOutput(
        episode_id=str(payload["episode_id"]),
        instruction=str(payload["instruction"]),
        detected_objects=tuple(normalize_symbol(item) for item in payload.get("detected_objects", ())),
        detected_receptacles=tuple(normalize_symbol(item) for item in payload.get("detected_receptacles", ())),
        observable_predicates=tuple(Predicate.parse(item) for item in payload.get("observable_predicates", ())),
        unknown_predicates=tuple(Predicate.parse(item, observed=False) for item in payload.get("unknown_predicates", ())),
        roles=roles,
        goal_predicates=tuple(Predicate.parse(item, observed=False) for item in payload.get("goal_predicates", ())),
        reference_candidates={
            normalize_symbol(role): tuple(normalize_symbol(value) for value in values)
            for role, values in payload.get("reference_candidates", {}).items()
        },
    )


def query_from_adapter_output(output: ObservationAdapterOutput) -> EpisodeQueryView:
    return EpisodeQueryView(
        episode_id=output.episode_id,
        instruction=output.instruction,
        roles=output.roles,
        observed_state=output.observable_predicates,
        goal_predicates=output.goal_predicates,
        available_actions=EB_ACTIONS,
        observed_object_types=tuple(sorted(set(output.detected_objects + output.detected_receptacles))),
    )


def transitions_from_episode(episode: Mapping[str, Any]) -> tuple[TransitionEvidence, ...]:
    raw_subgoals = episode.get("subgoals") or []
    states = tuple(_state(values) for values in raw_subgoals)
    inferred = [step for index in range(len(states)) if (step := _infer_step(episode, states, index))]
    entries: list[TransitionEvidence] = []
    for index, item in enumerate(inferred):
        entries.append(
            replace(
                item,
                previous_evidence_id=inferred[index - 1].evidence_id if index else None,
                next_evidence_id=inferred[index + 1].evidence_id if index + 1 < len(inferred) else None,
            )
        )
    return tuple(entries)


def action_chain(episode: Mapping[str, Any]) -> tuple[str, ...]:
    return tuple(item.action for item in transitions_from_episode(episode))


def stratified_memory_sample(
    episodes: Sequence[dict[str, Any]],
    *,
    size: int,
    seed: int,
) -> tuple[dict[str, Any], ...]:
    buckets: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for episode in episodes:
        chain = action_chain(episode)
        if chain:
            entities = episode.get("sampled_entities") or {}
            objects = tuple(sorted(
                normalize_symbol(value)
                for key, value in entities.items()
                if "obj" in key
            ))
            receptacles = tuple(sorted(
                normalize_symbol(value)
                for key, value in entities.items()
                if "recep" in key
            ))
            scene = Path(str(episode.get("scene_id", "unknown"))).stem
            bucket = (
                chain,
                objects,
                receptacles,
                len(chain),
                scene,
                "multi" if len(objects) > 1 else "single",
            )
            buckets[bucket].append(episode)
    rng = random.Random(seed)
    # Reserve one deterministic representative for every action family before
    # filling the remaining budget.  Lexicographic bucket order otherwise lets
    # large single-skill buckets exhaust the memory and erase manipulation
    # coverage.
    mandatory: list[dict[str, Any]] = []
    mandatory_ids: set[str] = set()
    for family in EB_ACTIONS:
        candidates = [episode for episode in episodes if family in action_chain(episode)]
        if candidates:
            chosen = min(candidates, key=lambda episode: str(episode["episode_id"]))
            mandatory.append(chosen)
            mandatory_ids.add(str(chosen["episode_id"]))
    for rows in buckets.values():
        rng.shuffle(rows)
    queues = {key: deque(rows) for key, rows in buckets.items()}
    selected: list[dict[str, Any]] = list(mandatory)
    ordered_keys = sorted(queues, key=str)
    while len(selected) < size and ordered_keys:
        next_keys: list[tuple[str, ...]] = []
        for key in ordered_keys:
            if queues[key] and len(selected) < size:
                candidate = queues[key].popleft()
                if str(candidate["episode_id"]) not in mandatory_ids:
                    selected.append(candidate)
            if queues[key]:
                next_keys.append(key)
        ordered_keys = next_keys
    if len(selected) < size:
        raise RuntimeError(f"only {len(selected)} usable trajectories for requested memory size {size}")
    return tuple(selected)


def build_memory(episodes: Sequence[dict[str, Any]]) -> TransitionEvidenceMemory:
    entries = [transition for episode in episodes for transition in transitions_from_episode(episode)]
    return TransitionEvidenceMemory(entries)


def build_reference_graph(episode: Mapping[str, Any]) -> ReferenceGraph:
    transitions = transitions_from_episode(episode)
    edges: set[tuple[str, str]] = set()
    for target_index, target in enumerate(transitions):
        for requirement in target.preconditions:
            for source in reversed(transitions[:target_index]):
                if requirement in source.add_effects:
                    edges.add((source.evidence_id, target.evidence_id))
                    break
    unresolved = tuple(index for index, item in enumerate(transitions) if not item.add_effects)
    return ReferenceGraph(transitions, tuple(sorted(edges)), unresolved)


def reference_graph_from_query(query: EpisodeQueryView) -> ReferenceGraph:
    """Construct evaluator-only dependencies from schemas, never a test trajectory."""

    entries: list[TransitionEvidence] = []
    edges: list[tuple[str, str]] = []
    observed = set(query.observed_state)
    for goal_index, goal in enumerate(query.goal_predicates):
        if goal.name not in {"on", "in"} or len(goal.args) != 2:
            continue
        obj, receptacle = goal.args
        chain: list[tuple[str, tuple[str, ...], tuple[Predicate, ...], tuple[Predicate, ...]]] = []
        source = next(
            (
                item.args[1]
                for item in observed
                if item.name in {"on", "in"} and len(item.args) == 2 and item.args[0] == obj
            ),
            None,
        )
        if source:
            chain.append(("Navigate", (source,), (), (Predicate("near", ("agent", source), observed=False),)))
            if Predicate("closed", (source,)) in observed:
                chain.append((
                    "Open", (source,),
                    (Predicate("near", ("agent", source), observed=False), Predicate("closed", (source,), observed=False)),
                    (Predicate("open", (source,), observed=False),),
                ))
        chain.extend((
            (
                "Pick", (obj,),
                (Predicate("hand_empty", observed=False), Predicate("reachable", (obj,), observed=False), Predicate("pick_accessible", (obj,), observed=False)),
                (Predicate("holding", (obj,), observed=False),),
            ),
            ("Navigate", (receptacle,), (), (Predicate("near", ("agent", receptacle), observed=False),)),
            (
                "Place", (obj, receptacle),
                (Predicate("holding", (obj,), observed=False), Predicate("near", ("agent", receptacle), observed=False)),
                (goal, Predicate("hand_empty", observed=False)),
            ),
        ))
        previous_id: str | None = None
        for step_index, (action, arguments, preconditions, effects) in enumerate(chain):
            evidence_id = f"reference:{query.episode_id}:{goal_index}:{step_index}"
            entry = TransitionEvidence(
                evidence_id=evidence_id,
                source_task_id=query.episode_id,
                source_instruction=query.instruction,
                task_type=query.task_type or "eb_habitat",
                transition_index=step_index,
                action=action,
                arguments=arguments,
                argument_roles=arguments,
                preconditions=preconditions,
                add_effects=effects,
                source_goals=(goal,),
                previous_evidence_id=previous_id,
                provenance="evaluator_only_schema_reference",
            )
            if previous_id:
                edges.append((previous_id, evidence_id))
            entries.append(entry)
            previous_id = evidence_id
    return ReferenceGraph(tuple(entries), tuple(edges), ())


def memory_audit(memory: TransitionEvidenceMemory) -> dict[str, Any]:
    actions = Counter(item.action for item in memory.entries)
    sources = {item.source_task_id for item in memory.entries}
    scenes = {item.scene for item in memory.entries}
    chain_by_source: dict[str, list[str]] = defaultdict(list)
    for item in memory.entries:
        chain_by_source[item.source_task_id].append(item.action)
    chains = Counter("->".join(values) for values in chain_by_source.values())
    object_roles = Counter()
    receptacle_roles = Counter()
    objects_by_source: dict[str, set[str]] = defaultdict(set)
    for item in memory.entries:
        for role, argument in zip(item.argument_roles, item.arguments):
            if "object" in role:
                object_roles[argument] += 1
                objects_by_source[item.source_task_id].add(argument)
            if "receptacle" in role:
                receptacle_roles[argument] += 1
    skill_counts = Counter(len(values) for values in chain_by_source.values())
    single_multi = Counter(
        "multi" if len(objects_by_source[source]) > 1 else "single"
        for source in sources
    )
    producer_counts = Counter(
        predicate
        for item in memory.entries
        for predicate in item.add_effects
    )
    required = {"Pick", "Place", "Open", "Close", "Navigate"}
    return {
        "passed": bool(memory.entries) and required.issubset(actions),
        "trajectory_count": len(sources),
        "transition_count": len(memory.entries),
        "scene_count": len(scenes),
        "object_role_counts": dict(sorted(object_roles.items())),
        "receptacle_role_counts": dict(sorted(receptacle_roles.items())),
        "skill_count_distribution": dict(sorted(skill_counts.items())),
        "single_multi_distribution": dict(sorted(single_multi.items())),
        "action_counts": dict(sorted(actions.items())),
        "action_family_coverage": sorted(actions),
        "missing_action_families": sorted(required - set(actions)),
        "chain_counts": dict(chains.most_common()),
        "cross_source_producer_predicates": sorted(
            {
                predicate.name
                for predicate, count in producer_counts.items()
                if count > 1
            }
        ),
    }


def save_split_manifest(split: EBSplit, path: str | Path, *, seed: int) -> None:
    payload = {
        "seed": seed,
        "template_groups": split.template_groups,
        "partitions": {
            "memory": [str(item["episode_id"]) for item in split.memory],
            "egn_train": [str(item["episode_id"]) for item in split.egn_train],
            "development": [str(item["episode_id"]) for item in split.development],
        },
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
