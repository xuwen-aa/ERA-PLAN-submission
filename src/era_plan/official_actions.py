from collections.abc import Sequence


ACTION_PREFIXES = {
    'Navigate': 'navigate to the ', 'Pick': 'pick up the ',
    'Place': 'place at the ', 'Open': 'open the ', 'Close': 'close the ',
}


def official_action_entries(vocabulary: Sequence[str]):
    if isinstance(vocabulary, str):
        raise ValueError('official vocabulary must be a sequence of strings')
    entries = []
    for index, name in enumerate(vocabulary):
        matches = [(action, name[len(prefix):]) for action, prefix in ACTION_PREFIXES.items()
                   if isinstance(name, str) and name.startswith(prefix) and name[len(prefix):]]
        if len(matches) != 1:
            raise ValueError(f'unsupported official action string: {name!r}')
        action, reference = matches[0]
        entries.append({'action_id': index, 'official_action': name, 'action': action, 'reference': reference})
    return entries


def canonical_action_for_id(action_id, vocabulary, *, held_object=None, native_place=False):
    entries = official_action_entries(vocabulary)
    if type(action_id) is not int or not 0 <= action_id < len(entries):
        raise ValueError('INVALID_ACTION_ID')
    entry = entries[action_id]
    if entry['action'] == 'Place':
        if native_place and held_object is None:
            return {'action':'Place', 'object':None, 'receptacle':entry['reference']}
        if held_object is None or sum(e['action'] == 'Pick' and e['reference'] == held_object for e in entries) != 1:
            raise ValueError('INVALID_HOLDING_REFERENCE')
        return {'action':'Place', 'object':held_object, 'receptacle':entry['reference']}
    return {'action':entry['action'], 'object':entry['reference'], 'receptacle':None}
