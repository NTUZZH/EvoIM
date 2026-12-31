"""Deterioration models with another speed and another inspection quality."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from evoim.envs._beliefs import DamageModel

MAX_DETECTION = 0.99


def scaled_transition(P: np.ndarray, speed: float) -> np.ndarray:
    """Transition matrices ``(ages, S, S)`` when one step covers ``speed`` steps of the original model.

    Step ``a`` is the product of the original matrices over the interval ``[speed a, speed (a + 1)]``. A part ``f``
    of an original step uses ``(1 - f) I + f P``. Beyond the last matrix the last one is repeated.
    """
    if speed == 1.0:
        return P.copy()
    ages, S = P.shape[:2]
    unit, out = np.eye(S), np.empty_like(P)
    for a in range(ages):
        begin, end, M = speed * a, speed * (a + 1), unit
        for j in range(int(np.floor(begin)), int(np.ceil(end))):
            f = min(end, j + 1) - max(begin, j)
            if f > 1e-12:
                M = M @ ((1.0 - f) * unit + f * P[min(j, ages - 1)])
        out[a] = M / M.sum(axis=1, keepdims=True)
    return out


def altered_model(model: DamageModel, speed: float = 1.0, detection: float = 1.0) -> DamageModel:
    """The model with changed speed and with detection probabilities multiplied by ``detection`` (at most 0.99)."""
    transition = np.stack([scaled_transition(P, speed) for P in model.transition])
    if detection == 1.0:
        return replace(model, transition=transition)
    seen = np.minimum(model.detection * detection, np.maximum(MAX_DETECTION, model.detection))
    return replace(model, transition=transition, detection=seen, no_detection=1.0 - seen)
