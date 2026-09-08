from __future__ import annotations

from dataclasses import dataclass

from .schema import Predicate, TransitionEvidence


def _equivalent(left: Predicate, right: Predicate) -> bool:
    def relation(name: str) -> str:
        return 'on' if name == 'on_top' else name
    return (relation(left.name), left.args, left.negated) == (
        relation(right.name), right.args, right.negated)


@dataclass(frozen=True)
class GoalSupport:
    goal: Predicate
    support_type: str
    spatial_witness: Predicate | None = None
    completion_witness: str | None = None
    rejection_reason: str | None = None

    def to_trace(self, evidence_id: str) -> dict:
        return {
            'evidence_id': evidence_id,
            'goal': str(self.goal),
            'support_type': self.support_type,
            'supported_goal': str(self.goal) if self.support_type != 'none' else None,
            'spatial_witness': str(self.spatial_witness) if self.spatial_witness else None,
            'completion_witness': self.completion_witness,
            'rejection_reason': self.rejection_reason,
        }


def resolve_goal_support(evidence: TransitionEvidence, goal: Predicate) -> GoalSupport:
    """Resolve coverage for already-bound evidence, without changing its effects."""
    if any(_equivalent(effect, goal) for effect in evidence.add_effects):
        return GoalSupport(goal, 'direct')

    def reject(reason: str, spatial: Predicate | None = None) -> GoalSupport:
        return GoalSupport(goal, 'none', spatial_witness=spatial, rejection_reason=reason)

    if evidence.action != 'Place':
        return reject('completion_requires_place')
    if goal.negated or goal.name not in {'on', 'on_top'} or len(goal.args) != 2:
        return reject('unsupported_completion_relation')
    if len(evidence.arguments) != 2:
        return reject('invalid_place_arguments')
    obj, destination = evidence.arguments
    if obj != goal.args[0]:
        return reject('object_mismatch')
    if destination != goal.args[1]:
        return reject('destination_mismatch')
    spatial = next((item for item in sorted(set(
        evidence.persisted_predicates + evidence.derived_add_effects))
        if _equivalent(item, goal)), None)
    if spatial is None:
        return reject('missing_spatial_witness')
    holding = Predicate('holding', (obj,))
    if holding in evidence.add_effects:
        return reject('contradictory_holding_effect', spatial)
    release = next((item for item in sorted(evidence.add_effects)
                    if item == holding.opposite()
                    or item == Predicate('not_holding', (obj,))), None)
    if release is not None:
        completion = f'add:{release}'
    elif holding in evidence.delete_effects:
        completion = f'delete:{holding}'
    else:
        return reject('missing_object_release_effect', spatial)
    return GoalSupport(goal, 'completion', spatial, completion)
