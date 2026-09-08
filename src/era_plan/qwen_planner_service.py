from __future__ import annotations

import hashlib
import copy
import json
import os
from pathlib import Path
import re
import time
from typing import Any

from .eb_observation_adapter import EB_ACTIONS
from .ipc import ALLOWED_ACTIONS, PlannerResponse, validate_request, validate_response
from .eb_executor_adapter import action_id_for, ReferenceResolutionError
from .qwen_config import MODEL_PATH, QwenConfig, model_class_for
from .official_actions import official_action_entries, canonical_action_for_id
from .schema import Predicate, normalize_symbol
from .eb_query_grounding import QUERY_PROMPT, grounding_prompt, interpret_grounding


DECODING = {"max_new_tokens": 384, "do_sample": False, "temperature": None, "top_p": None, "top_k": None}
ACTION_SCHEMAS = {
    "Navigate": "object names an official navigation receptacle/location only; never a movable object; receptacle is null.",
    "Pick": "object names the item; receptacle is null; requires an empty hand and an accessible nearby item.",
    "Place": "object names the held item; receptacle names its destination; requires holding that item and being near the destination.",
    "Open": "object names the receptacle; receptacle is null; requires being near a closed receptacle.",
    "Close": "object names the receptacle; receptacle is null; requires being near an open receptacle.",
}
SYSTEM_PROMPT = """You are a high-level household robot task planner.
Use only the supplied action vocabulary and current task references. Treat unobserved facts as unknown.
Transition evidence is advisory, not an action whitelist. If it is empty or incomplete, independently plan from the instruction, RGB and official feedback; do not wait for evidence or limit actions to it.
Current observations and goal predicates take precedence over supplied transition evidence.
Select actions to advance the current instruction's unsatisfied goals. Grounded evidence may suggest how to achieve those goals; a visible or available object is not itself a task goal.
When selecting Pick, the item must correspond to an unsatisfied goal object or be needed for an intermediate action supporting an unsatisfied goal. Do not pick an unrelated item merely because it appears in the image or action candidates. Empty evidence does not remove this task relevance requirement.
The interpreted task/scene contains model estimates, not oracle facts. Official feedback and current RGB take precedence when these estimates conflict; missing entries mean unknown, not impossible.
Preserve required intermediate bridge actions when needed to satisfy later preconditions.
Given the current instruction, current planner-visible observation and currently grounded ordered evidence,
select exactly ONE next action from action_candidates by its action_id. Account for the last official action feedback.
Choose the next action based on its preconditions in the current observation.
Return only the final JSON object, without reasoning or prose:
{"action_id":0}
The example ID is illustrative: choose the ID of the appropriate supplied candidate. Do not generate action names, arguments, or a plan list.
Place acts on the currently held item; choose it only after a successful Pick and when near its destination.
AVAILABLE ACTIONS: Navigate, Pick, Place, Open, Close
NAVIGATE TARGET CONTRACT: Navigate may target only an official navigation receptacle/location; never a movable object. Use only exact available destination names.
action_candidates is the official action vocabulary, not a list of currently applicable actions or detected objects. Its references do not establish visibility, location, proximity, or satisfaction of action preconditions. Return only the chosen candidate's numeric ID.
Use the current RGB and action_history with official feedback to locate the requested item. If its location is unknown, search available navigation locations; do not assume the goal destination is the item's source or repeat a failed action without a relevant state change.
STATIC ACTION RULES:
""" + "\n".join(f"{name}: {rule}" for name, rule in ACTION_SCHEMAS.items())
def assert_prompt_actions(prompt: str = SYSTEM_PROMPT) -> None:
    match = re.search(r"^AVAILABLE ACTIONS: (.+)$", prompt, re.M)
    declared = match.group(1).split(", ") if match else []
    if (len(declared) != 5 or set(declared) != set(ACTION_SCHEMAS)
            or set(declared) != set(EB_ACTIONS) or set(declared) != ALLOWED_ACTIONS):
        raise ValueError("PROMPT_ACTION_SCHEMA_FAIL")


def eligible_action_entries(request, structured_query=None):
    entries = official_action_entries(request.observation.get("official_actions", ()))
    positive = request.observation.get("observed_state", {}).get("positive", ())
    predicates = [Predicate.parse(value) for value in positive]
    holdings = {predicate.args[0] for predicate in predicates
                if predicate.name == "holding" and len(predicate.args) == 1}
    near_locations = {normalize_symbol(predicate.args[1]) for predicate in predicates
                      if predicate.name in {"near", "robot_at"} and len(predicate.args) == 2
                      and normalize_symbol(predicate.args[0]) == "agent"}
    active_objects, active_destinations, active_sources = set(), set(), set()
    if structured_query is not None:
        for role in structured_query.get("roles", ()):
            if role.get("role") == "target_object":
                active_objects.add(normalize_symbol(role.get("object_id")))
            elif role.get("role") == "target_receptacle":
                active_destinations.add(normalize_symbol(role.get("object_id")))
            elif role.get("role") == "source_receptacle":
                active_sources.add(normalize_symbol(role.get("object_id")))
    failed_by_location = {}
    navigation_failures = set()
    location = None
    history_holding = None
    for event in request.observation.get("action_history", ()):
        entry = entries[event["action_id"]]
        success = str(event.get("feedback", "")).startswith("Last action executed successfully")
        if success and entry["action"] == "Pick":
            history_holding = normalize_symbol(entry["reference"])
        elif success and entry["action"] == "Place":
            history_holding = None
        if entry["action"] == "Navigate" and success:
            location = entry["reference"]
            navigation_failures.clear()
        elif success:
            failed_by_location.clear()
        elif not success:
            if entry["action"] == "Navigate":
                navigation_failures.add(entry["action_id"])
            else:
                failed_by_location.setdefault(location, set()).add(entry["action_id"])
    failed_action_ids = navigation_failures | failed_by_location.get(location, set())
    if history_holding is not None:
        holdings.add(history_holding)
    history = request.observation.get("action_history", ())
    successful_nav_ids = {event["action_id"] for event in history
                          if entries[event["action_id"]]["action"] == "Navigate"
                          and str(event.get("feedback", "")).startswith("Last action executed successfully")}
    nav_entries = [entry for entry in entries if entry["action"] == "Navigate"]
    navigable_references = {normalize_symbol(entry["reference"]) for entry in nav_entries}
    searchable_nav_ids = {entry["action_id"] for entry in nav_entries
                          if "push point" not in entry["reference"].lower()}
    unvisited_nav_ids = searchable_nav_ids - successful_nav_ids
    source_nav_ids = {entry["action_id"] for entry in nav_entries
                      if normalize_symbol(entry["reference"]) in active_sources}
    unvisited_source_ids = source_nav_ids - successful_nav_ids
    last = history[-1] if history else None
    last_entry = entries[last["action_id"]] if last else None
    last_success = bool(last and str(last.get("feedback", "")).startswith("Last action executed successfully"))
    repeat_all = bool(re.search(r"\ball\b", request.instruction, flags=re.IGNORECASE))
    active_task = None if structured_query is None else structured_query.get("active_task")
    tasks = () if structured_query is None else structured_query.get("tasks", ())
    active_relation = tasks[active_task].get("relation") if type(active_task) is int and active_task < len(tasks) else None
    active_goal = bool(structured_query and structured_query.get("goal_predicates"))
    eligible = []
    for entry in entries:
        action, reference = entry["action"], normalize_symbol(entry["reference"])
        if holdings and action == "Pick":
            continue
        if not holdings and action == "Place":
            continue
        if (structured_query is None or not active_goal) and action in {"Pick", "Place"}:
            continue
        if entry["action_id"] in failed_action_ids:
            continue
        if active_relation in {"open", "closed"}:
            required = "Open" if active_relation == "open" else "Close"
            if action == "Navigate" and active_destinations and reference not in active_destinations:
                continue
            if action != "Navigate" and (action != required or reference not in active_destinations):
                continue
            if (action == required and active_destinations & navigable_references
                    and not (active_destinations & near_locations)):
                continue
        elif active_relation == "holding" and action == "Place":
            continue
        elif active_goal and active_relation not in {"open", "closed"} and action in {"Open", "Close"}:
            if action == "Close" or reference not in active_sources | active_destinations:
                continue
        if action == "Pick" and active_objects and reference not in active_objects:
            continue
        if (action == "Pick" and repeat_all and last_success and last_entry is not None
                and last_entry["action"] == "Place"
                and normalize_symbol(last_entry["reference"]) in active_destinations):
            continue
        if action == "Place" and active_destinations and reference not in active_destinations:
            continue
        if (action == "Place" and active_destinations & navigable_references
                and not (active_destinations & near_locations)):
            continue
        if active_relation in {"open", "closed"}:
            if action == "Navigate" and entry["action_id"] in successful_nav_ids:
                continue
        elif action == "Navigate" and holdings and active_destinations:
            if reference not in active_destinations:
                continue
            if (last_entry is not None and last_entry["action"] == "Navigate"
                    and normalize_symbol(last_entry["reference"]) == reference and last_success):
                continue
        elif action == "Navigate" and not holdings and unvisited_source_ids:
            if entry["action_id"] not in unvisited_source_ids:
                continue
        elif action == "Navigate" and not holdings:
            if entry["action_id"] not in unvisited_nav_ids:
                continue
            if active_destinations and reference in active_destinations and len(unvisited_nav_ids) > 1:
                continue
        eligible.append(entry)
    if not eligible and structured_query is None:
        return entries
    if not eligible and active_goal and not holdings:
        retry_navigation = [entry for entry in nav_entries
                            if entry["action_id"] in searchable_nav_ids]
        if retry_navigation:
            return retry_navigation
    if not eligible:
        raise ValueError("NO_ELIGIBLE_OFFICIAL_ACTION")
    return eligible


def serialize_prompt(request, assembled_evidence: str = "", structured_query=None) -> str:
    if not isinstance(assembled_evidence, str):
        raise ValueError("assembled_evidence must be text")
    if set(request.available_actions) != ALLOWED_ACTIONS:
        raise ValueError("request action space must equal EB schema")
    observation = {key: value for key, value in request.observation.items() if key != 'official_actions'}
    interpreted = ({key: value for key, value in structured_query.items() if key != 'official_references'}
                   if structured_query is not None else None)
    content = json.dumps({"instruction": request.instruction,
        "goal_predicates": structured_query['goal_predicates'] if structured_query is not None else request.goal_predicates,
        "roles": structured_query['roles'] if structured_query is not None else request.roles,
        "observation": observation,
        "interpreted_task_and_scene": interpreted,
        "assembled_evidence": assembled_evidence,
        "action_candidates": eligible_action_entries(request, structured_query)}, ensure_ascii=False)
    if not request.observation.get("official_actions"):
        raise ValueError("official action candidates are required")
    return content


class PlanParseError(ValueError):
    pass


class UnsupportedAction(PlanParseError):
    pass


def parse_action_selection(text, request):
    try:
        selection = json.loads(text)
    except (ValueError, TypeError) as exc:
        raise PlanParseError('INVALID_ACTION_ID') from exc
    if not isinstance(selection, dict) or set(selection) != {'action_id'}:
        raise PlanParseError('INVALID_ACTION_ID')
    vocabulary = request.observation['official_actions']
    action_id = selection['action_id']
    if type(action_id) is not int or not 0 <= action_id < len(vocabulary):
        raise PlanParseError('INVALID_ACTION_ID')
    holdings = [p[8:-1] for p in request.observation.get('observed_state', {}).get('positive', ())
                if p.startswith('holding(') and p.endswith(')')]
    if official_action_entries(vocabulary)[action_id]['action'] != 'Place':
        holdings = []
    held = None
    if len(holdings) == 1:
        matches = [e['reference'] for e in official_action_entries(vocabulary)
                   if e['action'] == 'Pick' and normalize_symbol(e['reference']) == normalize_symbol(holdings[0])]
        if len(matches) == 1:
            held = matches[0]
        else:
            raise PlanParseError('INVALID_HOLDING_REFERENCE')
    elif holdings:
        raise PlanParseError('INVALID_HOLDING_REFERENCE')
    try:
        action = canonical_action_for_id(selection['action_id'], vocabulary, held_object=held, native_place=True)
        if action_id_for(action, vocabulary) != selection['action_id']:
            raise ValueError('INVALID_ACTION_ID')
    except ValueError as exc:
        raise PlanParseError(str(exc)) from exc
    return selection['action_id'], [action]


def candidate_prefix_constraint(token_sequences, prompt_length, eos_token_id):
    trie = {}
    for sequence in token_sequences:
        node = trie
        for token in [*sequence, eos_token_id]:
            node = node.setdefault(int(token), {})
    def allowed_tokens(batch_id, input_ids):
        node = trie
        for token in input_ids[prompt_length:].tolist():
            if int(token) not in node:
                raise ValueError('candidate decoding prefix mismatch')
            node = node[int(token)]
        if not node:
            raise ValueError('candidate decoding exceeded terminal token')
        return list(node)
    return allowed_tokens


def validate_action_types(request, plan):
    def value(row, name): return row.get(name) if hasattr(row, "get") else getattr(row, name)
    objects = {str(value(row, "object_type")).strip().lower() for row in request.roles
               if "object" in str(value(row, "role")) and "receptacle" not in str(value(row, "role"))}
    receptacles = {str(value(row, "object_type")).strip().lower() for row in request.roles
                   if "receptacle" in str(value(row, "role"))}
    for step in plan:
        ref = str(step.get("receptacle") if step.get("action") == "Place" else step.get("object", "")).strip().lower()
        if step.get("action") == "Navigate" and ref in objects:
            raise PlanParseError("INVALID_NAV_TARGET")
        if step.get("action") == "Pick" and ref in receptacles:
            raise PlanParseError("INVALID_PICK_TARGET")
        if step.get("action") == "Place" and str(step.get("object", "")).strip().lower() in receptacles:
            raise PlanParseError("INVALID_PLACE_OBJECT")
        if "official_actions" in request.observation:
            try:
                action_id_for(step, request.observation["official_actions"])
            except (ValueError, ReferenceResolutionError) as exc:
                raise PlanParseError("INVALID_OFFICIAL_REFERENCE") from exc


def final_json_fragment(raw: str) -> str:
    if not isinstance(raw, str):
        return ""
    text = raw.strip()
    if re.search(r"<think\b", text, re.I):
        if not re.search(r"</think>", text, re.I):
            return ""
        text = re.split(r"</think>", text, flags=re.I)[-1].strip()
    starts = [pos for pos in (text.find("{"), text.find("[")) if pos >= 0]
    if not starts:
        return ""
    text = text[min(starts):]
    try:
        _, end = json.JSONDecoder().raw_decode(text)
        return text[:end]
    except json.JSONDecodeError:
        return ""


def parse_canonical_plan(final_text: str) -> list[dict[str, Any]]:
    try:
        data = json.loads(final_text)
    except (ValueError, TypeError) as exc:
        raise PlanParseError("final generation is not JSON") from exc
    if isinstance(data, dict):
        if set(data) != {"plan"}:
            raise PlanParseError("expected only plan field")
        data = data["plan"]
    if not isinstance(data, list) or not data:
        raise PlanParseError("expected nonempty plan list")
    if len(data) != 1:
        raise PlanParseError("MULTI_ACTION_OUTPUT")
    plan = []
    for row in data:
        if not isinstance(row, dict) or set(row) - {"action", "object", "receptacle", "target"}:
            raise PlanParseError("unexpected plan fields")
        item = {key: value.strip() if isinstance(value, str) else value for key, value in row.items()}
        if item.get("action") not in ALLOWED_ACTIONS:
            raise UnsupportedAction("generated action is outside EB vocabulary")
        if "target" in item:
            key = "receptacle" if item["action"] == "Place" else "object"
            if key in item and item[key] != item["target"]:
                raise PlanParseError("conflicting target aliases")
            item[key] = item.pop("target")
        item.setdefault("receptacle", None)
        plan.append(item)
    try:
        validate_response({"episode_id": "parse", "request_id": "parse", "valid": True, "plan": plan})
    except ValueError as exc:
        raise PlanParseError("generated plan violates IPC action schema") from exc
    return plan


def semantic_warnings(request, plan) -> list[dict[str, Any]]:
    state = request.observation.get("observed_state", {})
    positive = list(state.get("positive", ())) + list(request.observation.get("predicates", ()))
    closed, holding, containers = set(), set(), {}
    for value in positive:
        match = re.fullmatch(r"(closed|open|holding|in|inside)\(([^()]*)\)", value)
        if not match:
            continue
        name, args = match.group(1), [x.strip() for x in match.group(2).split(",")]
        if name == "closed" and len(args) == 1:
            closed.add(args[0])
        if name == "holding" and len(args) == 1:
            holding.add(args[0])
        if name in {"in", "inside"} and len(args) == 2:
            containers[args[0]] = args[1]
    warnings = []
    for index, step in enumerate(plan):
        action, obj = step["action"], step["object"]
        reason = None
        if action == "Open":
            closed.discard(obj)
        elif action == "Close":
            closed.add(obj)
            if any(later["action"] == "Pick" and containers.get(later["object"]) == obj for later in plan[index + 1:]):
                reason = "close_before_later_pick"
        elif action == "Pick":
            if containers.get(obj) in closed:
                reason = "pick_from_closed_receptacle"
            elif holding:
                reason = "pick_while_holding"
            else:
                holding.add(obj)
        elif action == "Place":
            if obj not in holding:
                reason = "place_without_prior_pick_or_holding"
            else:
                holding.discard(obj)
                containers[obj] = step["receptacle"]
        if reason:
            warnings.append({"type": "SEMANTIC_PRECONDITION_WARNING", "step_index": index, "reason": reason})
    return warnings


class QwenBackend:
    def __init__(self, model_path: str | None = None, *, config: QwenConfig | None = None):
        import torch
        import transformers
        from transformers import AutoConfig, AutoProcessor
        assert_prompt_actions()
        if model_path is not None and config is not None:
            raise ValueError("pass either model_path or config, not both")
        config_path = os.environ.get("ERA_QWEN_CONFIG")
        self.config = config if config is not None else (
            QwenConfig(model_path=model_path) if model_path is not None else
            QwenConfig.from_json(config_path) if config_path else QwenConfig())
        model_path = self.config.model_path
        if not Path(model_path).is_dir():
            raise FileNotFoundError("existing local Qwen model directory required")
        self.model_type = AutoConfig.from_pretrained(model_path, local_files_only=True).model_type
        self.model = model_class_for(self.model_type, transformers).from_pretrained(
            model_path, **self.config.load_kwargs(torch))
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        self.model.eval()
        self.model.requires_grad_(False)
        self.info = {"model_path": model_path, "model_name": Path(model_path).name,
                     "loading_config": self.config.to_dict(), "model_type": self.model_type,
                     "dtype": str(self.model.dtype), "device": str(self.model.device), "decoding": dict(DECODING),
                     "output_mode":"official_action_id", "decoding_constraint":"candidate_token_trie"}

    def generate_query(self, system, user, rgb_path):
        return self.generate(system, user, rgb_path, candidate_selection=False)

    def generate(self, system: str, user: str, rgb_path: str | None = None, *, candidate_selection=True):
        import torch
        from qwen_vl_utils import process_vision_info
        content = [{"type": "text", "text": user}]
        if rgb_path:
            content.insert(0, {"type": "image", "image": rgb_path})
        messages = [{"role": "system", "content": system}, {"role": "user", "content": content}]
        if self.model_type == 'qwen3_vl':
            messages[0]['content'] = [{'type': 'text', 'text': system}]
            inputs = self.processor.apply_chat_template(messages, tokenize=True,
                add_generation_prompt=True, return_dict=True, return_tensors='pt').to(self.model.device)
        else:
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            images, videos = process_vision_info(messages)
            inputs = self.processor(text=[text], images=images, videos=videos, padding=True,
                                    return_tensors="pt").to(self.model.device)
        self.last_vision_trace = {"rgb_path":rgb_path, "multimodal_input_attached":
            bool(rgb_path) and "pixel_values" in inputs and "image_grid_thw" in inputs,
            "pixel_values_shape":list(inputs["pixel_values"].shape) if "pixel_values" in inputs else None}
        if not self.last_vision_trace["multimodal_input_attached"]:
            raise ValueError("QWEN_VISION_CHANNEL_NOT_CONNECTED")
        prompt_tokens = inputs.input_ids.shape[-1]
        evidence_tokens = len(self.processor.tokenizer.encode(json.loads(user).get('assembled_evidence', ''), add_special_tokens=False))
        self.last_vision_trace.update(prompt_token_count=int(prompt_tokens), evidence_token_count=evidence_tokens,
                                     max_context_tokens=self.config.max_context_tokens,
                                     max_evidence_tokens=self.config.max_evidence_tokens)
        self.config.validate_input_budget(prompt_tokens, evidence_tokens, DECODING['max_new_tokens'])
        kwargs = {}
        if candidate_selection:
            choices = [json.dumps({'action_id':e['action_id']}, separators=(',', ':'))
                       for e in json.loads(user)['action_candidates']]
            if not choices:
                raise ValueError('no official action candidates')
            sequences = [self.processor.tokenizer.encode(choice, add_special_tokens=False) for choice in choices]
            if any(self.processor.tokenizer.decode(seq) != choice for seq, choice in zip(sequences, choices)):
                raise ValueError('candidate token round-trip mismatch')
            if max(map(len, sequences)) + 1 > DECODING['max_new_tokens']:
                raise ValueError('candidate exceeds generation budget')
            kwargs['prefix_allowed_tokens_fn'] = candidate_prefix_constraint(
                sequences, prompt_tokens, self.processor.tokenizer.eos_token_id)
        with torch.inference_mode():
            output = self.model.generate(**inputs, **DECODING, **kwargs)
        generated = output[:, prompt_tokens:]
        raw = self.processor.batch_decode(generated, skip_special_tokens=True,
                                          clean_up_tokenization_spaces=False)[0]
        return raw, int(prompt_tokens), int(generated.shape[-1])


class QwenPlannerService:
    def __init__(self, backend):
        assert_prompt_actions()
        self.backend = backend
        self.seen_requests, self.episode_steps, self.episode_queries = set(), {}, {}

    @staticmethod
    def _successful_actions(request):
        entries = official_action_entries(request.observation.get("official_actions", ()))
        held, completed = None, set()
        for event in request.observation.get("action_history", ()):
            if not str(event.get("feedback", "")).startswith("Last action executed successfully"):
                continue
            entry = entries[event["action_id"]]
            if entry["action"] == "Pick":
                held = entry["reference"]
                completed.add(("holding", held, None))
            elif entry["action"] == "Place":
                if held is not None:
                    completed.add(("on", held, entry["reference"]))
                    completed.add(("in", held, entry["reference"]))
                held = None
            elif entry["action"] == "Navigate":
                completed.add(("near", None, entry["reference"]))
            elif entry["action"] == "Open":
                completed.add(("open", None, entry["reference"]))
            elif entry["action"] == "Close":
                completed.add(("closed", None, entry["reference"]))
        return completed

    @classmethod
    def _activate_cached_query(cls, cached, request, *, current_view=None):
        result = copy.deepcopy(cached)
        state = request.observation.get("observed_state", {})
        result["objects"], result["placements"], result["ignored_placements"] = [], [], []
        result["observed_state"] = {key: list(state.get(key, ()))
                                    for key in ("positive", "negative", "unknown")}
        if current_view is not None:
            for key in ("objects", "placements", "ignored_placements", "observed_state"):
                result[key] = copy.deepcopy(current_view[key])
        conditional = result.get("conditional")
        if conditional is not None:
            entries = official_action_entries(request.observation.get("official_actions", ()))
            reached = False
            branch = None
            for event in request.observation.get("action_history", ()):
                entry = entries[event["action_id"]]
                success = str(event.get("feedback", "")).startswith("Last action executed successfully")
                if entry["action"] == "Navigate" and entry["reference"] == conditional["target"] and success:
                    reached = True
                elif entry["action"] == "Close" and entry["reference"] == conditional["target"]:
                    if success:
                        branch = "then"
                    elif reached:
                        branch = "else"
            result["tasks"] = [conditional[branch]] if branch is not None else [conditional["probe"]]
            result["conditional_branch"] = branch
        completed = cls._successful_actions(request)
        repeat_all = " all " in f" {request.instruction.lower()} "
        unfinished = []
        for index, task in enumerate(result["tasks"]):
            key = (task["relation"], task["object"], task["destination"])
            if repeat_all or key not in completed:
                unfinished.append(index)
        active = unfinished[0] if unfinished else None
        order = unfinished
        roles = []
        for ordinal, index in enumerate(order):
            task = result["tasks"][index]
            suffix = "" if ordinal == 0 else str(ordinal + 1)
            for name, value in (("target_object", task["object"]),
                                ("target_receptacle", task["destination"])):
                if value is not None:
                    roles.append({"role": name + suffix, "object_type": value, "object_id": value})
            sources = list(dict.fromkeys(item["location"] for item in result.get("placements", ())
                                         if item["object"] == task["object"]))
            if len(sources) == 1:
                roles.append({"role": "source_receptacle" + suffix,
                              "object_type": sources[0], "object_id": sources[0]})
        result["active_task"] = active
        result["roles"] = roles
        result["goal_predicates"] = [result["tasks"][index]["goal"] for index in unfinished]
        return result

    def prepare_query(self, request):
        if not hasattr(self.backend, 'generate_query'):
            return None, {"status": "UNAVAILABLE", "model_call_count": 0}
        cached = self.episode_queries.get(request.episode_id)
        user = grounding_prompt(request)
        trace = {"status": "ERROR", "system_prompt": QUERY_PROMPT, "user_prompt": user,
                 "model_call_count": 1, "rgb_path": request.observation.get('rgb_path'),
                 "input_provenance": "instruction/current_rgb/official_feedback/action_vocabulary"}
        start = time.monotonic()
        result = None
        try:
            raw, prompt_tokens, generated_tokens = self.backend.generate_query(
                QUERY_PROMPT, user, request.observation.get('rgb_path'))
            trace.update(raw_generation=final_json_fragment(raw), prompt_token_count=prompt_tokens,
                         generation_token_count=generated_tokens)
            result = interpret_grounding(trace['raw_generation'], request)
            if cached is None and result.get("tasks"):
                self.episode_queries[request.episode_id] = copy.deepcopy(result)
                result = self._activate_cached_query(result, request, current_view=result)
            elif cached is not None:
                result = self._activate_cached_query(cached, request, current_view=result)
            trace.update(status="OK", interpretation=result)
        except (ValueError, TypeError, KeyError) as exc:
            if cached is None:
                trace.update(status="INVALID_INTERPRETATION", error=str(exc))
            else:
                result = self._activate_cached_query(cached, request)
                trace.update(status="CACHED_STATIC_DYNAMIC_INVALID", error=str(exc), interpretation=result)
        finally:
            trace['latency_seconds'] = time.monotonic() - start
        return result, trace

    def handle(self, payload, *, assembled_evidence="", structured_query=None):
        request = validate_request(payload)
        user = serialize_prompt(request, assembled_evidence, structured_query)
        step = request.observation.get("step_index", 0)
        if not request.request_id or request.request_id in self.seen_requests or step != self.episode_steps.get(request.episode_id, -1) + 1:
            raise ValueError("duplicate/stale planner request")
        self.seen_requests.add(request.request_id)
        self.episode_steps[request.episode_id] = step
        trace = {"request_id": request.request_id, "episode_id": request.episode_id,
                 "instruction": request.instruction, **self.backend.info,
                 "planning_step":step, "rgb_path":request.observation.get("rgb_path"),
                 "system_prompt":SYSTEM_PROMPT, "user_prompt":user,
                 "prompt_hash": hashlib.sha256((SYSTEM_PROMPT + "\n" + user).encode()).hexdigest(),
                 "model_call_count": 1, "prompt_token_count": 0, "generation_token_count": 0,
                 "raw_generation": "", "parsed_plan": [], "semantic_warnings": [],
                 "selected_action_id":None,
                 "action_candidates":json.loads(user)["action_candidates"]}
        start = time.monotonic()
        status, plan, error = "ok", [], None
        try:
            raw, trace["prompt_token_count"], trace["generation_token_count"] = self.backend.generate(
                SYSTEM_PROMPT, user, request.observation.get("rgb_path"))
            trace["raw_generation"] = final_json_fragment(raw)
            trace['selected_action_id'], plan = parse_action_selection(trace['raw_generation'], request)
            validate_action_types(request, plan)
            trace["semantic_warnings"] = semantic_warnings(request, plan)
        except UnsupportedAction:
            status, error = "UNSUPPORTED_ACTION", "generated action is outside EB vocabulary"
        except PlanParseError as exc:
            status = str(exc) if str(exc).startswith("INVALID_") else "MULTI_ACTION_OUTPUT" if str(exc) == "MULTI_ACTION_OUTPUT" else "PARSE_FAILURE"
            error = "final output does not satisfy the single-action schema"
        except Exception as exc:
            status, error = "GENERATION_ERROR", type(exc).__name__
        trace.update(latency_seconds=time.monotonic() - start, parse_status=status,
                     parsed_plan=plan, action_validation=status == "ok")
        response = PlannerResponse(episode_id=request.episode_id, request_id=request.request_id,
            plan=tuple(plan), valid=status == "ok", errors=() if error is None else (status + ": " + error,),
            metadata={"planner": "qwen_action_id"})
        validate_response(response.to_dict(), episode_id=request.episode_id, request_id=request.request_id)
        return response, trace
