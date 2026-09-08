from __future__ import annotations

from .schema import EpisodeQueryView, Predicate


_PRIORITY = {
    'holding': 0, 'hand_empty': 0, 'not_holding': 0,
    'near': 1, 'robot_at': 1, 'robot_at_obj': 1, 'robot_at_closest': 1,
    'reachable': 1, 'pick_accessible': 2,
    'open': 3, 'closed': 3, 'accessible': 3,
    'in': 4, 'inside': 4, 'contains': 4, 'containment': 4,
    'on': 4, 'on_top': 4,
}


def ordered_observations(query: EpisodeQueryView) -> tuple[Predicate, ...]:
    entities = {r.object_type for r in query.roles}
    entities.update(r.object_id for r in query.roles if r.object_id)
    objects = {r.object_type for r in query.roles if 'object' in r.role}
    related_containers = {
        p.args[1] for p in query.observed_state
        if p.name in {'in', 'inside', 'on', 'on_top'} and len(p.args) == 2
        and p.args[0] in objects
    }

    def key(p):
        relevant = (bool(entities.intersection(p.args)) or 'agent' in p.args
                    or p.name in {'holding', 'hand_empty', 'not_holding'}
                    or (p.name in {'open', 'closed'} and bool(related_containers.intersection(p.args))))
        return (not relevant, _PRIORITY.get(p.name, 5), str(p))

    return tuple(sorted(set(query.observed_state), key=key))


def serialize_grounding_query(query: EpisodeQueryView, tokenizer=None,
                              max_seq_length: int | None = None) -> str:
    # Aliases are lossless local text references, never execution identifiers.
    aliases = {}
    roles = []
    for i, role in enumerate(query.roles):
        alias = f'r{i}'
        aliases.setdefault(role.object_type, alias)
        if role.object_id:
            aliases.setdefault(role.object_id, alias)
        value = role.object_type
        if role.object_id:
            value += f' [{role.object_id}]'
        roles.append(f'{alias}:{role.role}={value}')

    def literal(p):
        args = tuple(aliases.get(a, a) for a in p.args)
        return str(Predicate(p.name, args, p.negated, p.observed))

    prefix = '; '.join((
        f'instruction {query.instruction}',
        'roles ' + ' '.join(roles),
        'goals ' + ' '.join(literal(p) for p in query.goal_predicates),
        'available actions ' + ' '.join(query.available_actions),
        'observed',
    ))
    observations = ordered_observations(query)
    if tokenizer is None:
        return prefix + (' ' + ' '.join(literal(p) for p in observations) if observations else '')
    if max_seq_length is None:
        raise ValueError('actual encoder max_seq_length is required')

    def fits(text):
        return len(tokenizer.encode(text, add_special_tokens=True, truncation=False)) <= max_seq_length

    if not fits(prefix):
        raise ValueError(f'grounding mandatory fields exceed encoder budget: {query.episode_id}')
    text = prefix
    for p in observations:
        proposed = text + ' ' + literal(p)
        if not fits(proposed):
            break
        text = proposed
    return text
