"""Small, explicit IPC contracts for the ERA planner and Habitat executor.

The planner and executor are sibling processes.  This module contains only
serialization and validation; it does not import Habitat, Qwen, or a planner.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping
from .official_actions import official_action_entries


IPC_SCHEMA_VERSION = "era-plan-ebhabitat-ipc-1"
ALLOWED_ACTIONS = frozenset({"Navigate", "Pick", "Place", "Open", "Close"})


def _fields(payload: Mapping[str, Any], allowed: set[str], context: str) -> None:
    if not isinstance(payload, Mapping):
        raise ValueError(f"{context} must be an object")
    unknown = set(payload) - allowed
    if unknown:
        raise ValueError(f"unexpected {context} fields: {sorted(unknown)}")


def _strings(value: Any, context: str) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)) or any(not isinstance(x, str) or not x for x in value):
        raise ValueError(f"{context} must be a list of strings")
    return tuple(value)


@dataclass(frozen=True)
class PlannerRequest:
    episode_id: str
    instruction: str
    observation: Mapping[str, Any]
    roles: tuple[Mapping[str, Any], ...] = ()
    goal_predicates: tuple[str, ...] = ()
    available_actions: tuple[str, ...] = tuple(sorted(ALLOWED_ACTIONS))
    schema_version: str = IPC_SCHEMA_VERSION
    request_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "request_id": self.request_id,
            "episode_id": self.episode_id,
            "instruction": self.instruction,
            "observation": dict(self.observation),
            "roles": [dict(role) for role in self.roles],
            "goal_predicates": list(self.goal_predicates),
            "available_actions": list(self.available_actions),
        }


@dataclass(frozen=True)
class PlannerResponse:
    episode_id: str
    plan: tuple[Mapping[str, Any], ...]
    valid: bool
    errors: tuple[str, ...] = ()
    request_id: str = ""
    schema_version: str = IPC_SCHEMA_VERSION
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "request_id": self.request_id,
            "episode_id": self.episode_id,
            "plan": [dict(step) for step in self.plan],
            "valid": self.valid,
            "errors": list(self.errors),
            "metadata": dict(self.metadata),
        }


def validate_request(payload: Mapping[str, Any]) -> PlannerRequest:
    _fields(payload, {"schema_version", "request_id", "episode_id", "instruction",
                      "observation", "roles", "goal_predicates", "available_actions"}, "request")
    if payload.get("schema_version", IPC_SCHEMA_VERSION) != IPC_SCHEMA_VERSION:
        raise ValueError("unsupported IPC schema version")
    episode_id = payload.get("episode_id", "")
    instruction = payload.get("instruction", "")
    if not isinstance(episode_id, str) or not isinstance(instruction, str) or not episode_id.strip() or not instruction.strip():
        raise ValueError("episode_id and instruction are required")
    actions = _strings(payload.get("available_actions", ()), "available_actions")
    if not actions or len(set(actions)) != len(actions) or not set(actions).issubset(ALLOWED_ACTIONS):
        raise ValueError("available_actions contains unsupported EB action")
    observation = payload.get("observation", {})
    _fields(observation, {"objects", "predicates", "rgb_path", "sensor_key", "step_index",
                          "observed_state", "anonymous_receptacle", "action_feedback",
                          "official_actions", "action_history"}, "observation")
    for name in ("objects", "predicates"):
        if name in observation:
            _strings(observation[name], name)
    if "observed_state" in observation:
        state = observation["observed_state"]
        _fields(state, {"positive", "negative", "unknown"}, "observed_state")
        for name in ("positive", "negative", "unknown"):
            _strings(state.get(name, ()), name)
        sets = [set(state.get(name, ())) for name in ("positive", "negative", "unknown")]
        if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
            raise ValueError("positive, negative and unknown must be disjoint")
    step_index = observation.get("step_index", 0)
    if type(step_index) is not int or step_index < 0:
        raise ValueError("step_index must be a nonnegative integer")
    vocabulary = None
    if 'official_actions' in observation:
        vocabulary = _strings(observation['official_actions'], 'official_actions')
        official_action_entries(vocabulary)
    if 'action_history' in observation:
        history = observation['action_history']
        if not isinstance(history, (list, tuple)) or len(history) != step_index or vocabulary is None:
            raise ValueError('action history must match executed step count and official vocabulary')
        for index, row in enumerate(history):
            _fields(row, {'step_index', 'action_id', 'official_action', 'feedback'}, 'action history')
            if type(row.get('step_index')) is not int or row['step_index'] != index:
                raise ValueError('action history is not monotonic')
            action_id = row.get('action_id')
            if type(action_id) is not int or not 0 <= action_id < len(vocabulary):
                raise ValueError('action history contains invalid official action ID')
            if row.get('official_action') != vocabulary[action_id] or not isinstance(row.get('feedback'), str):
                raise ValueError('action history official string/feedback mismatch')
        if history and history[-1]['feedback'] != observation.get('action_feedback'):
            raise ValueError('action history and current official feedback disagree')
    if "action_feedback" in observation and not isinstance(observation["action_feedback"], str):
        raise ValueError("action_feedback must be a string")
    for name in ("rgb_path", "sensor_key"):
        if name in observation and (not isinstance(observation[name], str) or not observation[name]):
            raise ValueError(f"{name} must be a nonempty string")
    if "anonymous_receptacle" in observation and type(observation["anonymous_receptacle"]) is not bool:
        raise ValueError("anonymous_receptacle must be boolean")
    raw_roles = payload.get("roles", ())
    if not isinstance(raw_roles, (list, tuple)):
        raise ValueError("roles must be a list")
    for item in raw_roles:
        _fields(item, {"role", "object_type", "object_id", "source"}, "role")
        for name in ("role", "object_type"):
            if not isinstance(item.get(name), str) or not item[name]:
                raise ValueError(f"role {name} must be a nonempty string")
        if item.get("object_id") is not None and not isinstance(item["object_id"], str):
            raise ValueError("object_id must be a string or null")
        if "source" in item and item["source"] != "instruction":
            raise ValueError("unsupported role provenance")
    roles = tuple(dict(item) for item in raw_roles)
    goals = _strings(payload.get("goal_predicates", ()), "goal_predicates")
    return PlannerRequest(
        episode_id=episode_id,
        instruction=instruction,
        observation=dict(observation),
        roles=roles,
        goal_predicates=goals,
        available_actions=actions,
        request_id=str(payload.get("request_id", "")),
    )


def validate_response(payload: Mapping[str, Any], *, episode_id: str | None = None,
                      request_id: str | None = None) -> PlannerResponse:
    _fields(payload, {"schema_version", "request_id", "episode_id", "plan", "valid", "errors", "metadata"}, "response")
    if payload.get("schema_version", IPC_SCHEMA_VERSION) != IPC_SCHEMA_VERSION:
        raise ValueError("unsupported IPC schema version")
    actual_episode = payload.get("episode_id", "")
    if not isinstance(actual_episode, str) or not actual_episode or (episode_id is not None and actual_episode != episode_id):
        raise ValueError("response episode_id does not match request")
    if request_id is not None and (not request_id or payload.get("request_id") != request_id):
        raise ValueError("response request_id does not match request")
    if type(payload.get("valid")) is not bool:
        raise ValueError("response valid must be boolean")
    if not isinstance(payload.get("plan"), list):
        raise ValueError("response plan must be present as a list")
    plan = tuple(payload["plan"])
    if payload["valid"] and not plan:
        raise ValueError("valid response cannot contain an empty plan")
    for step in plan:
        _fields(step, {"action", "object", "receptacle"}, "plan action")
        if step.get("action") not in ALLOWED_ACTIONS:
            raise ValueError(f"unsupported plan action: {step.get('action')!r}")
        native_place = (payload.get('metadata', {}).get('planner') == 'qwen_action_id'
                        and step['action'] == 'Place' and step.get('object') is None)
        if not native_place and (not isinstance(step.get("object"), str) or not step["object"].strip()):
            raise ValueError("plan action requires object/target reference")
        if step["action"] == "Place":
            if not isinstance(step.get("receptacle"), str) or not step["receptacle"].strip():
                raise ValueError("Place requires receptacle")
        elif step.get("receptacle") is not None:
            raise ValueError("only Place accepts receptacle")
    _fields(payload.get("metadata", {}), {"planner"}, "response metadata")
    errors = _strings(payload.get("errors", ()), "errors")
    if payload["valid"] and errors:
        raise ValueError("valid response cannot have validation errors")
    return PlannerResponse(
        episode_id=actual_episode,
        plan=plan,
        valid=bool(payload.get("valid", False)),
        errors=errors,
        request_id=str(payload.get("request_id", "")),
        metadata=payload.get("metadata", {}),
    )


def write_json_atomic(path: str | Path, payload: Mapping[str, Any]) -> None:
    """Write one IPC message without exposing a partial JSON file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(dict(payload), handle, ensure_ascii=False, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, target)
    except BaseException:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise


def read_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError("IPC payload must be a JSON object")
    return payload


def consume_response(path: str | Path, request: PlannerRequest,
                     consumed_request_ids: set[str]) -> PlannerResponse:
    if not request.request_id or request.request_id in consumed_request_ids:
        raise ValueError("duplicate/stale response")
    response = validate_response(read_json(path), episode_id=request.episode_id,
                                 request_id=request.request_id)
    consumed_request_ids.add(request.request_id)
    return response
