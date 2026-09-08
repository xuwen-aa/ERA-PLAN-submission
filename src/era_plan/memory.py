from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from typing import Iterable

from .schema import Predicate, TransitionEvidence


class TransitionEvidenceMemory:
    def __init__(self, entries: Iterable[TransitionEvidence]):
        self.entries = tuple(entry for entry in entries if entry.successful)
        self.by_id = {entry.evidence_id: entry for entry in self.entries}
        if len(self.by_id) != len(self.entries):
            raise ValueError("duplicate transition evidence id")

    def source_task_ids(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(item.source_task_id for item in self.entries))

    def for_sources(self, source_ids: Iterable[str]) -> list[TransitionEvidence]:
        wanted = set(source_ids)
        return [item for item in self.entries if item.source_task_id in wanted]

    def require_provenance(self, expected: str) -> None:
        invalid = Counter(item.provenance for item in self.entries if item.provenance != expected)
        if invalid:
            raise RuntimeError(
                f"transition memory requires provenance={expected!r}; invalid entries={dict(invalid)}"
            )

    def save_jsonl(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as handle:
            for item in self.entries:
                handle.write(json.dumps(asdict(item), ensure_ascii=False) + "\n")

    @classmethod
    def load_jsonl(cls, path: str | Path) -> "TransitionEvidenceMemory":
        entries: list[TransitionEvidence] = []
        with Path(path).open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                for key in (
                    "preconditions", "add_effects", "delete_effects", "source_goals",
                    "observed_add_effects", "observed_delete_effects",
                    "derived_add_effects", "derived_delete_effects", "persisted_predicates",
                ):
                    row[key] = tuple(Predicate(**value) for value in row.get(key, ()))
                for key in ("arguments", "argument_roles"):
                    row[key] = tuple(row.get(key, ()))
                entries.append(TransitionEvidence(**row))
        return cls(entries)


def bind_transition(evidence: TransitionEvidence, role_map: dict[str, str]) -> TransitionEvidence:
    replacements = dict(role_map)
    replacements.update(
        {
            role: role_map.get(role, value)
            for role, value in zip(evidence.argument_roles, evidence.arguments)
        }
    )

    def bind_predicate(item: Predicate) -> Predicate:
        return replace(item, args=tuple(replacements.get(arg, arg) for arg in item.args))

    arguments = tuple(
        role_map.get(role, value)
        for role, value in zip(evidence.argument_roles, evidence.arguments)
    )
    return replace(
        evidence,
        arguments=arguments,
        preconditions=tuple(bind_predicate(item) for item in evidence.preconditions),
        add_effects=tuple(bind_predicate(item) for item in evidence.add_effects),
        delete_effects=tuple(bind_predicate(item) for item in evidence.delete_effects),
        observed_add_effects=tuple(bind_predicate(item) for item in evidence.observed_add_effects),
        observed_delete_effects=tuple(bind_predicate(item) for item in evidence.observed_delete_effects),
        derived_add_effects=tuple(bind_predicate(item) for item in evidence.derived_add_effects),
        derived_delete_effects=tuple(bind_predicate(item) for item in evidence.derived_delete_effects),
        persisted_predicates=tuple(bind_predicate(item) for item in evidence.persisted_predicates),
    )
