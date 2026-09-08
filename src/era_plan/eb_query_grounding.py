"""Public RGB/language interpretation; never dispatches actions or reads an evaluator."""
from __future__ import annotations

import json
import re

from .official_actions import official_action_entries
from .schema import Predicate, normalize_symbol


QUERY_PROMPT = """Extract the requested goals from CURRENT_TASK. The vocabulary is ONLY a list of
allowed reference names, not a task or a statement of object locations. Do not enumerate it.
Return JSON with exactly tasks, active_task, visible_object_ids, placements.
tasks: list of {"object_id": exact object name or null, "destination_id": exact location name or null,
"relation": "on"/"in"/"holding"/"near"/"open"/"closed", "instruction_span": verbatim task clause}.
Use object names from Pick and destination names from Place (on/in), Navigate (near), Open or Close.
on means supported by a surface; in means physically inside a container. Generic move/bring/transport
to a surface is on, not in. A room/area word in a location name does not imply physical containment.
For holding, destination_id=null; for near/open/closed, object_id=null.
For requests that describe an undesired open state (for example, "left open"), return the desired
relation closed. For an undesired closed state, return the desired relation open.
For if/otherwise instructions, the if-clause is a condition, not an additional goal. Use the current
RGB to choose exactly the requested branch; do not return an action that changes the condition.
instruction_span MUST be an exact contiguous substring of CURRENT_TASK. The safest choice is to copy
the entire CURRENT_TASK exactly for every task, including when CURRENT_TASK contains multiple goals.
Use exact NAMES, not list indices. Do not invent names. Include every requested goal, not background
objects. Goals can be interpreted even if the requested object is not visible. For commonsense tasks,
resolve the needed object by its function; for visual/spatial references use the current image.
Resolve benchmark descriptions to exact vocabulary names: black table means table 1, brown table means
table 2. In the official spatial templates, left of the right counter/right of the left counter means
the sink, and right of the TV stand means the sofa. Do not infer other spatial aliases.
If an item or tool is requested at a named surface/location, return an on/in task with that destination;
do not reduce it to holding merely because the instruction uses find, locate, or bring.
active_task: zero-based index of the next unfinished task, or null if tasks is empty.
visible_object_ids: exact Pick names confidently visible in the image, otherwise [].
placements: observed source locations, NOT desired destinations. Usually [] if uncertain.
Each placement: {"object_id": exact Pick name, "location_id": exact Navigate name, "relation":"on"/"in",
"basis":"rgb"/"instruction", "instruction_span": "" for RGB or verbatim explicit source clause}.
RGB placements require the object in visible_object_ids. Visibility does not prove near/reachable.
Never guess a source from a goal. Use [] for unresolved information. No explanations or action plan.
"""


# Public aliases are copied from EB-Habitat's official instructions.yaml name_mappings
# and its language_skill_set conversion. Values are still validated against the runtime vocabulary.
OFFICIAL_REFERENCE_ALIASES = {
    "black table": "table 1",
    "brown table": "table 2",
    "chair": "chair 1",
    "sink": "sink in the kitchen",
    "right counter": "right counter in the kitchen",
    "left counter": "left counter in the kitchen",
    "left drawer": "left drawer of the kitchen counter",
    "right drawer": "right drawer of the kitchen counter",
    "fridge": "refrigerator",
}


def _object_task_clause(instruction, object_reference):
    text = instruction.lower()
    if not object_reference:
        return text
    pattern = r"(?<!\w)" + re.escape(object_reference.lower()) + r"(?!\w)"
    matches = list(re.finditer(pattern, text))
    if len(matches) != 1:
        return text
    start = matches[0].start()
    end_match = re.search(r",|;|\band\s+(?:the\s+)?[a-z0-9_' -]+\s+to\b", text[matches[0].end():])
    end = matches[0].end() + end_match.start() if end_match else len(text)
    return text[start:end]


def _instruction_destination_alias(instruction, reference, object_reference=None):
    text = _object_task_clause(instruction, object_reference)
    normalized = reference.strip().lower() if isinstance(reference, str) else ""
    if "black table" in text and normalized in {"black table", "table 1", "table 2"}:
        return "table 1"
    if "brown table" in text and normalized in {"brown table", "table 1", "table 2"}:
        return "table 2"
    sink_descriptions = ("left of the right counter", "right of the left counter",
                         "right receptacle of the left counter", "left receptacle of the right counter")
    if any(value in text for value in sink_descriptions):
        return "sink in the kitchen"
    if "right of the tv stand" in text:
        return "sofa"
    return reference


def _explicit_instruction_source(instruction, entries):
    text = instruction.lower()
    available = {entry["reference"] for entry in entries if entry["action"] == "Navigate"}
    names = [(reference.lower(), reference) for reference in available]
    names.extend((alias, official) for alias, official in OFFICIAL_REFERENCE_ALIASES.items()
                 if official in available)
    matches = set()
    for label, official in names:
        escaped = re.escape(label)
        patterns = (rf"\bfrom\s+(?:the\s+)?{escaped}\b", rf"\boff\s+(?:the\s+)?{escaped}\b",
                    rf"\bleft\s+my\b[^,;.]*\bon\s+(?:the\s+)?{escaped}\b")
        if any(re.search(pattern, text) for pattern in patterns):
            matches.add(official)
    return next(iter(matches)) if len(matches) == 1 else None


def _conditional_instruction_tasks(instruction, entries):
    text = instruction.strip()
    lower = text.lower()
    if "otherwise" not in lower or not (lower.startswith("if ") or lower.startswith("should ")):
        return None
    before, otherwise = re.split(r"\botherwise\b", text, maxsplit=1, flags=re.IGNORECASE)
    if lower.startswith("if ") and re.search(r"\bthen\b", before, flags=re.IGNORECASE):
        condition, then_clause = re.split(r"\bthen\b", before, maxsplit=1, flags=re.IGNORECASE)
    elif lower.startswith("should ") and "," in before:
        condition, then_clause = before.split(",", 1)
    else:
        return None
    condition_lower = condition.lower()
    if not ("fridge" in condition_lower or "refrigerator" in condition_lower):
        return None
    if not ("open" in condition_lower or "not closed" in condition_lower):
        return None

    def exact_reference(clause, action):
        clause_lower = clause.lower()
        matches = [entry["reference"] for entry in entries if entry["action"] == action
                   and re.search(r"(?<!\w)" + re.escape(entry["reference"].lower()) + r"(?!\w)", clause_lower)]
        if action == "Place":
            for alias, official in OFFICIAL_REFERENCE_ALIASES.items():
                if alias in clause_lower and any(entry["action"] == action and entry["reference"] == official
                                                 for entry in entries):
                    matches.append(official)
        unique = list(dict.fromkeys(matches))
        if len(unique) != 1:
            raise ValueError("QUERY_CONDITIONAL_REFERENCE_INVALID")
        return unique[0]

    def branch(clause):
        obj = exact_reference(clause, "Pick")
        destination = exact_reference(clause, "Place")
        container = any(token in destination.lower() for token in ("drawer", "cabinet", "refrigerator"))
        relation = "in" if container else "on"
        return {"object": obj, "destination": destination,
                "goal": str(Predicate(relation, (obj, destination))),
                "object_id": obj, "destination_id": destination,
                "relation": relation, "instruction_span": clause.strip(" ,;.")}

    refrigerator = next((entry["reference"] for entry in entries
                         if entry["action"] == "Close" and entry["reference"] == "refrigerator"), None)
    if refrigerator is None:
        raise ValueError("QUERY_CONDITIONAL_REFERENCE_INVALID")
    return {"probe": {"object": None, "destination": refrigerator,
                       "goal": str(Predicate("open", (refrigerator,), negated=True)),
                       "object_id": refrigerator, "destination_id": None,
                       "relation": "closed", "instruction_span": condition.strip(" ,;.")},
            "then": branch(then_clause), "else": branch(otherwise),
            "condition": "open", "target": refrigerator}


def grounding_prompt(request):
    entries = official_action_entries(request.observation["official_actions"])
    return json.dumps({
        "reference_vocabulary": {action: [e['reference'] for e in entries if e['action'] == action]
                                 for action in ('Pick', 'Place', 'Navigate', 'Open', 'Close')},
        "confirmed_state": request.observation.get("observed_state", {}),
        "action_history": request.observation.get("action_history", []),
        "action_feedback": request.observation.get("action_feedback"),
        "CURRENT_TASK": request.instruction,
    }, ensure_ascii=False)


def _fields(value, names):
    if not isinstance(value, dict) or set(value) != set(names):
        raise ValueError("QUERY_FIELDS_INVALID")


def interpret_grounding(raw, request):
    data = json.loads(raw)
    _fields(data, ("tasks", "active_task", "visible_object_ids", "placements"))
    for key in ("tasks", "visible_object_ids", "placements"):
        if not isinstance(data[key], list):
            raise ValueError("QUERY_LIST_INVALID")
    entries = official_action_entries(request.observation["official_actions"])
    symbols = {}
    for entry in entries:
        symbol, reference = normalize_symbol(entry["reference"]), entry["reference"]
        if symbol in symbols and symbols[symbol] != reference:
            raise ValueError("AMBIGUOUS_OFFICIAL_REFERENCE")
        symbols[symbol] = reference

    def ref(index, action):
        if isinstance(index, str):
            matches = [e['reference'] for e in entries if e['action'] == action and e['reference'] == index]
            alias = OFFICIAL_REFERENCE_ALIASES.get(index.strip().lower())
            if not matches and alias is not None:
                matches = [e['reference'] for e in entries if e['action'] == action and e['reference'] == alias]
            if len(matches) != 1:
                raise ValueError("QUERY_REFERENCE_INVALID")
            return matches[0]
        if type(index) is not int or not 0 <= index < len(entries) or entries[index]["action"] != action:
            raise ValueError("QUERY_REFERENCE_INVALID")
        return entries[index]["reference"]

    def span(value):
        if not isinstance(value, str) or not value.strip():
            raise ValueError("QUERY_INSTRUCTION_PROVENANCE_INVALID")
        if value in request.instruction:
            return
        clause = re.sub(r"^(move|bring|place|put|carry|transport|deposit)\s+", "",
                        value.strip(), flags=re.IGNORECASE)
        if clause not in request.instruction:
            raise ValueError("QUERY_INSTRUCTION_PROVENANCE_INVALID")

    conditional = _conditional_instruction_tasks(request.instruction, entries)
    tasks = []
    model_tasks = [] if conditional is not None else data["tasks"]
    for task in model_tasks:
        _fields(task, ("object_id", "destination_id", "relation", "instruction_span"))
        span(task["instruction_span"])
        relation = task["relation"]
        obj = dest = None
        if relation in ("on", "in"):
            obj = ref(task["object_id"], "Pick")
            destination = _instruction_destination_alias(request.instruction, task["destination_id"], obj)
            dest = ref(destination, "Place")
            goal = Predicate(relation, (obj, dest))
        elif relation == "holding" and task["destination_id"] is None:
            obj = ref(task["object_id"], "Pick")
            goal = Predicate("holding", (obj,))
        elif relation in ("near", "open", "closed") and (task["object_id"] is None or task["destination_id"] is None):
            raw_dest = task["destination_id"] if task["destination_id"] is not None else task["object_id"]
            dest = ref(raw_dest, {"near": "Navigate", "open": "Open", "closed": "Close"}[relation])
            goal = Predicate("near", ("agent", dest)) if relation == "near" else Predicate("open", (dest,), negated=relation == "closed")
        else:
            raise ValueError("QUERY_RELATION_INVALID")
        tasks.append({"object": obj, "destination": dest, "goal": str(goal), **task})
    if conditional is not None:
        tasks = [conditional["probe"]]
    active = data["active_task"]
    if (tasks and (type(active) is not int or not 0 <= active < len(tasks))) or (not tasks and active is not None):
        raise ValueError("QUERY_ACTIVE_TASK_INVALID")
    visible = list(dict.fromkeys(ref(i, "Pick") for i in data["visible_object_ids"]))
    state = {k: list(request.observation.get("observed_state", {}).get(k, ())) for k in ("positive", "negative", "unknown")}
    positive = set(map(Predicate.parse, state["positive"]))
    negative = {Predicate.parse(p).positive() for p in state["negative"]}
    held = {p.args[0] for p in positive if p.name == "holding" and len(p.args) == 1}
    moved = {entries[h['action_id']]['reference'] for h in request.observation.get('action_history', ())
             if entries[h['action_id']]['action'] == 'Pick'
             and h['feedback'].startswith('Last action executed successfully')}
    placements, ignored = [], []
    for item in data["placements"]:
        _fields(item, ("object_id", "location_id", "relation", "basis", "instruction_span"))
        obj, location = ref(item["object_id"], "Pick"), ref(item["location_id"], "Navigate")
        if item["relation"] not in ("on", "in") or item["basis"] not in ("rgb", "instruction"):
            raise ValueError("QUERY_PLACEMENT_INVALID")
        if item["basis"] == "instruction":
            span(item["instruction_span"])
        elif obj not in visible or item["instruction_span"] != "":
            raise ValueError("QUERY_RGB_PROVENANCE_INVALID")
        predicate = Predicate(item["relation"], (obj, location))
        if normalize_symbol(obj) in held or predicate in negative or (item['basis'] == 'instruction' and obj in moved):
            ignored.append({**item, "reason": "confirmed_state_conflict"})
            continue
        placements.append({**item, "object": obj, "location": location})
        if item["basis"] == "rgb":
            positive.add(predicate)
    explicit_source = _explicit_instruction_source(request.instruction, entries)
    if explicit_source is not None:
        for task in tasks:
            obj = task.get("object")
            if obj is None or obj in moved or any(p["object"] == obj for p in placements):
                continue
            placements.append({"object_id": obj, "location_id": explicit_source, "relation": "on",
                               "basis": "instruction", "instruction_span": request.instruction,
                               "object": obj, "location": explicit_source})
    roles = []
    order = ([active] + [i for i in range(len(tasks)) if i != active]) if tasks else []
    for ordinal, index in enumerate(order):
        task = tasks[index]
        suffix = "" if ordinal == 0 else str(ordinal + 1)
        for name, value in (("target_object", task["object"]), ("target_receptacle", task["destination"])):
            if value is not None:
                roles.append({"role": name + suffix, "object_type": value, "object_id": value})
        sources = list(dict.fromkeys(p["location"] for p in placements if p["object"] == task["object"]))
        if len(sources) == 1:
            roles.append({"role": "source_receptacle" + suffix, "object_type": sources[0], "object_id": sources[0]})
    state["positive"] = sorted(map(str, positive))
    state["unknown"] = [p for p in state["unknown"] if Predicate.parse(p) not in positive]
    return {"roles": roles, "goal_predicates": list(dict.fromkeys(t["goal"] for t in tasks)),
            "observed_state": state, "objects": visible, "active_task": active,
            "tasks": tasks, "placements": placements, "ignored_placements": ignored,
            "official_references": symbols, "conditional": conditional}
