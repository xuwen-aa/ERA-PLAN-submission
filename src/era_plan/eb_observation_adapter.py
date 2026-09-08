from __future__ import annotations

from collections.abc import Mapping, Sequence
import re
from typing import Any

from .ipc import PlannerRequest, validate_request
from .eb_instruction_parser import parse_instruction
from .schema import Predicate


EB_ACTIONS = ("Navigate", "Pick", "Place", "Open", "Close")
EPISODE_FIELD_WHITELIST = frozenset({"episode_id"})


def public_episode_id(current_episode: Any) -> str:
    value = (current_episode.get("episode_id") if isinstance(current_episode, Mapping)
             else getattr(current_episode, "episode_id", None))
    if isinstance(value, bool) or not isinstance(value, (str, int)) or not str(value).strip():
        raise ValueError("current_episode.episode_id must be a nonempty public identifier")
    return str(value)


def _instruction_mentions(instruction: str, value: str) -> bool:
    text = re.sub(r"[_\s]+", " ", instruction.lower())
    token = re.sub(r"[_\s]+", " ", value.lower())
    return bool(re.search(r"(?<!\w)" + re.escape(token) + r"(?!\w)", text))


def build_t0_request(
    *, current_episode: Any, episode_id: str, instruction: str,
    observation: Mapping[str, Any], request_id: str, rgb_path: str,
    step_index: int = 0, sensor_key: str = "head_rgb",
    instruction_roles: Sequence[Mapping[str, Any]] = (),
    instruction_goals: Sequence[str] = (),
) -> PlannerRequest:
    if step_index != 0:
        raise ValueError("observation adapter is t=0 only")
    if str(episode_id) != public_episode_id(current_episode):
        raise ValueError("current_episode / episode_id mismatch")
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("natural-language instruction is required")
    if not isinstance(observation, Mapping) or sensor_key != "head_rgb":
        raise ValueError("expected official head_rgb observation")
    rgb = observation.get(sensor_key)
    shape = getattr(rgb, "shape", ())
    if (len(shape) != 3 or shape[2] != 3 or min(shape[:2]) <= 0
            or str(getattr(rgb, "dtype", "")) != "uint8"):
        raise ValueError("head_rgb must be an HxWx3 uint8 array")
    if not rgb_path:
        raise ValueError("saved first-person RGB path is required")
    parsed = parse_instruction(instruction)
    supplied = list(instruction_roles)
    supplied_names = {item.get("role") for item in supplied if isinstance(item, Mapping)}
    role_inputs = supplied + [item for item in parsed.roles if item["role"] not in supplied_names]
    roles = []
    anonymous = parsed.anonymous_receptacle
    for item in role_inputs:
        if not isinstance(item, Mapping) or set(item) - {"role", "category", "instance_id"}:
            raise ValueError("unexpected instruction parser role field")
        role, category = item.get("role"), item.get("category")
        if not isinstance(role, str) or not role:
            raise ValueError("role is required")
        instance = item.get("instance_id")
        if instance is not None and (not isinstance(instance, str) or not _instruction_mentions(instruction, instance)):
            raise ValueError("instance reference is not public in the instruction")
        if category in (None, "unknown", "anonymous"):
            if role != "target_receptacle" or not instance:
                raise ValueError("anonymous receptacle requires a public instance reference")
            category = "unknown"
            anonymous = True
        elif not isinstance(category, str) or not category or not _instruction_mentions(instruction, category):
            raise ValueError("category is not explicitly grounded in the instruction")
        roles.append({"role": role, "object_type": category, "object_id": instance,
                      "source": "instruction"})
    if instruction_goals and tuple(str(Predicate.parse(x)) for x in instruction_goals) != parsed.goals:
        raise ValueError("only independently instruction-derived goals are accepted; evaluator goals prohibited")
    parsed_roles = {item["role"]: item["category"] for item in parsed.roles}
    roles_consistent = all(item["object_type"] == parsed_roles.get(item["role"], item["object_type"]) for item in roles)
    goals = parsed.goals if roles_consistent else ()
    payload = PlannerRequest(
        episode_id=str(episode_id), request_id=request_id, instruction=instruction,
        observation={"rgb_path": rgb_path, "sensor_key": sensor_key, "step_index": 0,
                     "observed_state": {"positive": [], "negative": [], "unknown": []},
                     "anonymous_receptacle": anonymous},
        roles=tuple(roles), goal_predicates=goals, available_actions=EB_ACTIONS,
    ).to_dict()
    return validate_request(payload)


def build_step_request(*, step_index, official_info=None, confirmed_state=None,
                       official_actions=None, action_history=None, **kwargs):
    if type(step_index) is not int or step_index < 0:
        raise ValueError("step_index must be a nonnegative integer")
    payload = build_t0_request(**kwargs).to_dict()
    payload["observation"]["step_index"] = step_index
    if step_index:
        if not isinstance(official_info, Mapping) or not isinstance(official_info.get("env_feedback"), str):
            raise ValueError("official env_feedback is required after execution")
        payload["observation"]["action_feedback"] = official_info["env_feedback"]
    elif official_info is not None:
        raise ValueError("t=0 cannot have execution feedback")
    if confirmed_state is not None:
        payload["observation"]["observed_state"] = {k:list(confirmed_state.get(k, ())) for k in ("positive", "negative", "unknown")}
    if official_actions is not None:
        payload['observation']['official_actions'] = list(official_actions)
    if action_history is not None:
        payload['observation']['action_history'] = [dict(row) for row in action_history]
    return validate_request(payload)
