from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Mapping


_PREDICATE_RE = re.compile(r"^(?P<name>[a-zA-Z_][\w-]*)\((?P<args>.*)\)$")
FORBIDDEN_QUERY_FIELDS = frozenset(
    {
        "actions",
        "expert_actions",
        "expert_plan",
        "high_pddl",
        "low_actions",
        "plan",
        "subgoal_graph",
        "target_actions",
        "trajectory",
    }
)


def normalize_symbol(value: object) -> str:
    return re.sub(r"\s+", "_", str(value or "").strip().lower())


@dataclass(frozen=True, order=True)
class Predicate:
    name: str
    args: tuple[str, ...] = ()
    negated: bool = False
    # Provenance metadata only: whether a literal came from current observation
    # must not change its logical identity or hash.
    observed: bool = field(default=True, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", normalize_symbol(self.name))
        object.__setattr__(self, "args", tuple(normalize_symbol(arg) for arg in self.args))

    @classmethod
    def parse(cls, value: str, *, observed: bool = True) -> "Predicate":
        text = value.strip()
        negated = False
        if text.startswith("not "):
            negated = True
            text = text[4:].strip()
        match = _PREDICATE_RE.match(text)
        if match is None:
            return cls(text, (), negated=negated, observed=observed)
        raw_args = match.group("args").strip()
        args = tuple(part.strip() for part in raw_args.split(",") if part.strip())
        return cls(match.group("name"), args, negated=negated, observed=observed)

    def positive(self) -> "Predicate":
        return Predicate(self.name, self.args, negated=False, observed=self.observed)

    def opposite(self) -> "Predicate":
        return Predicate(self.name, self.args, negated=not self.negated, observed=self.observed)

    def conflicts_with(self, other: "Predicate") -> bool:
        return self.name == other.name and self.args == other.args and self.negated != other.negated

    def __str__(self) -> str:
        core = self.name if not self.args else f"{self.name}({','.join(self.args)})"
        return f"not {core}" if self.negated else core


def predicates(values: Iterable[str | Predicate], *, observed: bool = True) -> tuple[Predicate, ...]:
    return tuple(value if isinstance(value, Predicate) else Predicate.parse(value, observed=observed) for value in values)


@dataclass(frozen=True)
class RoleBinding:
    role: str
    object_type: str
    object_id: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "role", normalize_symbol(self.role))
        object.__setattr__(self, "object_type", normalize_symbol(self.object_type))


@dataclass(frozen=True)
class TransitionEvidence:
    evidence_id: str
    source_task_id: str
    source_instruction: str
    task_type: str
    transition_index: int
    action: str
    arguments: tuple[str, ...]
    argument_roles: tuple[str, ...]
    preconditions: tuple[Predicate, ...]
    add_effects: tuple[Predicate, ...]
    delete_effects: tuple[Predicate, ...] = ()
    source_goals: tuple[Predicate, ...] = ()
    previous_evidence_id: str | None = None
    next_evidence_id: str | None = None
    successful: bool = True
    corrupted: bool = False
    provenance: str = "unspecified"
    source_trajectory: str = ""
    scene: str = ""
    simulator_version: str = ""
    replay_status: str = ""
    observed_add_effects: tuple[Predicate, ...] = ()
    observed_delete_effects: tuple[Predicate, ...] = ()
    derived_add_effects: tuple[Predicate, ...] = ()
    derived_delete_effects: tuple[Predicate, ...] = ()
    persisted_predicates: tuple[Predicate, ...] = ()
    effect_semantics_version: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "task_type", normalize_symbol(self.task_type))
        object.__setattr__(self, "arguments", tuple(normalize_symbol(arg) for arg in self.arguments))
        object.__setattr__(self, "argument_roles", tuple(normalize_symbol(role) for role in self.argument_roles))

    def retrieval_text(self) -> str:
        return "; ".join(
            (
                f"instruction {self.source_instruction}",
                f"task {self.task_type}",
                f"action {self.action} {' '.join(self.argument_roles)}",
                "preconditions " + " ".join(map(str, self.preconditions)),
                "effects " + " ".join(map(str, self.add_effects)),
                "goals " + " ".join(map(str, self.source_goals)),
            )
        )


@dataclass(frozen=True)
class EpisodeQueryView:
    episode_id: str
    instruction: str
    roles: tuple[RoleBinding, ...]
    observed_state: tuple[Predicate, ...]
    goal_predicates: tuple[Predicate, ...]
    available_actions: tuple[str, ...]
    task_type: str | None = None
    observed_object_types: tuple[str, ...] = ()
    unknown_predicates: tuple[Predicate, ...] = ()
    anonymous_receptacle: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "observed_object_types", tuple(normalize_symbol(x) for x in self.observed_object_types))
        if self.task_type is not None:
            object.__setattr__(self, "task_type", normalize_symbol(self.task_type))

    def retrieval_text(self) -> str:
        role_text = " ".join(f"{item.role}={item.object_type}" for item in self.roles)
        return "; ".join(
            (
                f"instruction {self.instruction}",
                f"roles {role_text}",
                "goals " + " ".join(map(str, self.goal_predicates)),
            )
        )

    def grounding_text(self, tokenizer=None, max_seq_length: int | None = None) -> str:
        from .grounding_serialization import serialize_grounding_query

        return serialize_grounding_query(self, tokenizer, max_seq_length)

    def role_map(self) -> dict[str, str]:
        return {item.role: item.object_type for item in self.roles}


def build_episode_query(payload: Mapping[str, Any]) -> EpisodeQueryView:
    forbidden = sorted(FORBIDDEN_QUERY_FIELDS.intersection(payload))
    if forbidden:
        raise ValueError(f"forbidden expert fields in episode query: {forbidden}")
    roles = tuple(RoleBinding(**item) if isinstance(item, Mapping) else item for item in payload.get("roles", ()))
    return EpisodeQueryView(
        episode_id=str(payload["episode_id"]),
        instruction=str(payload["instruction"]),
        roles=roles,
        observed_state=predicates(payload.get("observed_state", ())),
        goal_predicates=predicates(payload.get("goal_predicates", ())),
        available_actions=tuple(str(x) for x in payload.get("available_actions", ())),
        task_type=payload.get("task_type"),
        observed_object_types=tuple(str(x) for x in payload.get("observed_object_types", ())),
        unknown_predicates=predicates(payload.get("unknown_predicates", ()), observed=False),
        anonymous_receptacle=bool(payload.get("anonymous_receptacle", False)),
    )


@dataclass(frozen=True)
class GroundingPrediction:
    relevance: float
    compatibility: tuple[float, float, float]
    support: tuple[float, ...]

    @property
    def compatible_or_unknown(self) -> float:
        return self.compatibility[0] + self.compatibility[1]


@dataclass(frozen=True)
class SelectedTransition:
    evidence: TransitionEvidence
    prediction: GroundingPrediction
    bound_arguments: tuple[str, ...]
    supported_predicates: tuple[Predicate, ...]
    unsupported_preconditions: tuple[Predicate, ...]


@dataclass(frozen=True)
class EvidenceAssembly:
    selected: tuple[SelectedTransition, ...]
    dependency_edges: tuple[tuple[str, str], ...]
    rejected: Mapping[str, str]
    uncovered_goals: tuple[Predicate, ...]
    token_estimate: int
    evidence_block: str | None = None
    requirement_trace: tuple[tuple[Predicate, ...], ...] = ()
    unresolved_requirements: tuple[Predicate, ...] = ()
    feasible_evidence_ids: tuple[str, ...] = ()
    goal_support_trace: tuple[Mapping[str, Any], ...] = ()
    dependency_groups: tuple[tuple[str, ...], ...] = ()
    selection_order: tuple[str, ...] = ()

    def serialize(self) -> str:
        if self.evidence_block is not None:
            return self.evidence_block
        lines = ["ORDERED TRANSITION EVIDENCE:"]
        incoming: dict[str, list[str]] = {}
        for source, target in self.dependency_edges:
            incoming.setdefault(target, []).append(source)
        group_by_id = {
            evidence_id: group_index
            for group_index, group in enumerate(self.dependency_groups, start=1)
            for evidence_id in group
        }
        for index, item in enumerate(self.selected, start=1):
            evidence = item.evidence
            deps = ",".join(incoming.get(evidence.evidence_id, ())) or "none"
            group = group_by_id.get(evidence.evidence_id)
            lines.append(
                f"{index}. id={evidence.evidence_id}; pre=[{', '.join(map(str, evidence.preconditions))}]; "
                f"action={evidence.action}({', '.join(item.bound_arguments)}); "
                f"effects=[{', '.join(map(str, evidence.add_effects))}]; depends_on={deps}; "
                f"dependency_group={group or 'none'}; "
                f"source={evidence.source_task_id}:{evidence.transition_index}"
            )
        if self.uncovered_goals:
            lines.append("UNSUPPORTED GOALS: " + ", ".join(map(str, self.uncovered_goals)))
        if self.unresolved_requirements:
            lines.append(
                "UNRESOLVED REQUIREMENTS: "
                + ", ".join(map(str, self.unresolved_requirements))
            )
        return "\n".join(lines)


@dataclass(frozen=True)
class HighLevelAction:
    action: str
    object: str | None = None
    receptacle: str | None = None


@dataclass(frozen=True)
class PlanValidation:
    valid: bool
    errors: tuple[str, ...]
    final_state: tuple[Predicate, ...]
    goal_coverage: float


def dataclass_json(value: object) -> str:
    return json.dumps(asdict(value), ensure_ascii=False, sort_keys=True)
