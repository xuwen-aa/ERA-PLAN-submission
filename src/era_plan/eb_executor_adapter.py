from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any
import time
from .official_actions import official_action_entries


class ReferenceResolutionError(ValueError):
    pass


def action_id_for(step: Mapping[str, Any], language_skill_set: Sequence[str]) -> int:
    entries = official_action_entries(language_skill_set)
    name = step.get("action")
    if name not in {"Navigate", "Pick", "Place", "Open", "Close"}:
        raise ValueError("action_contract_mismatch: unsupported action")
    reference = step.get("receptacle") if name == "Place" else step.get("object")
    if not isinstance(reference, str) or not reference.strip():
        raise ValueError("action_contract_mismatch: missing reference")
    matches = [entry['action_id'] for entry in entries
               if entry['action'] == name and entry['reference'] == reference]
    if len(matches) != 1:
        raise ReferenceResolutionError(f"expected one exact official {name} reference {reference!r}, found {len(matches)}")
    return matches[0]


def evaluator_record(info: Mapping[str, Any]) -> dict[str, Any]:
    keys = ("task_success", "task_progress", "was_prev_action_invalid", "env_step")
    if not isinstance(info, Mapping) or any(key not in info for key in keys):
        raise ValueError("evaluator_failure: missing official metric")
    return {"task_success": bool(info["task_success"]), "task_progress": float(info["task_progress"]),
            "was_prev_action_invalid": bool(info["was_prev_action_invalid"]), "env_step": int(info["env_step"])}


def skill_failure_type(action: str, invalid: bool) -> str | None:
    if not invalid:
        return None
    return "navigation_failure" if action == "Navigate" else "manipulation_failure"


class EBActionExecutor:
    def __init__(self, interface):
        self.interface = interface
        self.index = 0

    def execute(self, action):
        started = time.monotonic()
        result = {"episode_id": self.interface.episode_id, "step_index": self.index,
                  "action": dict(action), "action_id": None, "accepted": False,
                  "skill_success": None, "failure_type": None, "failure_reason": None,
                  "done": None, "metrics_ref": None, "step_returned": False}
        self.index += 1
        stage = "action_contract_mismatch"
        try:
            action_id = action_id_for(action, self.interface.language_skill_set)
            result.update(action_id=action_id, accepted=True)
            stage = "env_exception"
            _, done, info = self.interface.execute_action(action_id)
            result.update(step_returned=True, done=bool(done))
            stage = "evaluator_failure"
            metrics = evaluator_record(info)
            result.update(skill_success=not metrics["was_prev_action_invalid"],
                          metrics_ref=f"metrics_steps/{self.index - 1}.json", metrics=metrics)
            result["failure_type"] = skill_failure_type(action["action"], metrics["was_prev_action_invalid"])
            if result["failure_type"]:
                result["failure_reason"] = str(info.get("env_feedback", "official action invalid"))
        except ReferenceResolutionError as exc:
            result.update(failure_type="reference_resolution_failure", failure_reason=str(exc))
        except Exception as exc:
            result.update(failure_type=stage, failure_reason=f"{type(exc).__name__}: {exc}")
        result["elapsed_seconds"] = time.monotonic() - started
        return result
