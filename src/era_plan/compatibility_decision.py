from __future__ import annotations

import numpy as np


def compatibility_decision(probabilities, threshold: float):
    p = np.asarray(probabilities)
    if p.shape[-1] != 3:
        raise ValueError('ternary compatibility requires three probabilities')
    winner = np.argmax(p, axis=-1)
    reject = (winner == 2) & (p[..., 2] >= threshold)
    result = np.where(reject, 2, np.argmax(p[..., :2], axis=-1))
    return int(result) if result.ndim == 0 else result


def select_incompatible_threshold(probabilities, labels) -> float:
    p, truth = np.asarray(probabilities), np.asarray(labels) == 2
    eligible = np.argmax(p, axis=1) == 2
    scores, positives = p[eligible, 2], truth[eligible]
    order = np.argsort(scores, kind='stable')
    scores, positives = scores[order], positives[order]
    prefix = np.r_[0, np.cumsum(positives)]
    choices = np.unique(np.r_[scores, 0.0, 0.5, 1.0])
    starts = np.searchsorted(scores, choices, side='left')
    tp = prefix[-1] - prefix[starts]
    predicted = len(scores) - starts
    denominator = predicted + truth.sum()
    f1 = np.divide(2 * tp, denominator, out=np.zeros_like(choices), where=denominator > 0)
    index = max(range(len(choices)), key=lambda i: (f1[i], -abs(float(choices[i]) - 0.5)))
    selected = float(choices[index])
    actual = compatibility_decision(p, selected) == 2
    assert np.array_equal(actual, eligible & (p[:, 2] >= selected))
    return selected
