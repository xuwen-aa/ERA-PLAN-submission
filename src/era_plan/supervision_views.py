from __future__ import annotations

import random
from dataclasses import replace

from .repair import assess_repair_compatibility, bounded_repair_closure
from .schema import EpisodeQueryView, Predicate, TransitionEvidence
from .structural import structural_filter


OBSERVATION_VIEWS = (('empty', 0), ('one', 1), ('two', 2),
                     ('small_sparse', 4), ('medium_sparse', 16), ('dense', None))


def observation_masks(snapshot: EpisodeQueryView, seed: int = 17):
    ordered = sorted(set(snapshot.observed_state))
    random.Random(f'{seed}:{snapshot.episode_id}').shuffle(ordered)
    return {name: frozenset(ordered if count is None else ordered[:count])
            for name, count in OBSERVATION_VIEWS}


def apply_observation_mask(query: EpisodeQueryView, retained: frozenset[Predicate]):
    return replace(query, observed_state=tuple(p for p in query.observed_state if p in retained))


def assess_observation_view(query: EpisodeQueryView, evidence: TransitionEvidence,
                            candidate_pool: list[TransitionEvidence]):
    valid_pool = structural_filter(query, candidate_pool).accepted
    closure = bounded_repair_closure(query, valid_pool)
    return assess_repair_compatibility(query, evidence, closure)
