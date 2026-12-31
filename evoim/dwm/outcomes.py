"""Variant O: deterioration models learned from actions, inspection outcomes and failures only.

The damage state is not logged. ``Records`` holds what is: the action of every step, the outcome of every inspection
and whether the component is failed. The model is a hidden Markov model with ``K`` states. The last one is failure,
which is observed; the others are hidden. Damage never decreases without a repair, so the transition matrix is upper
triangular, and the detection probability does not decrease with the state. The matrix does not depend on the time
since repair; hidden states that differ in their speed take over this role. A repair starts a new sequence with the
distribution of a new component. Parameters are fitted by expectation maximization from ten random starts; the
number of states is the one with the highest likelihood of left-out histories.

What the records identify
    The likelihood depends on the model only through the probabilities of observable sequences: outcomes at
    the inspected steps and the time of failure, for the sequences of actions that occur in the log. These include
    all quantities that enter the cost of a rule: the failure belief after a history of outcomes, the next one and
    the probability of a detection. They are identified for action sequences that the logging policy produces with
    positive probability; the expert heuristic alone inspects at fixed intervals, so the correlation of outcomes at
    short intervals rests on its share of random actions.
What the records do not identify
    The number of hidden states, their order between two states with equal detection probability and their physical
    size. Models with different hidden states can give the same probabilities of all observable sequences. The feature
    ``cond_mean`` is therefore an index on the scale of the fitted states and has no meaning outside the fitted model.
    A component that is never inspected (level 2 of a turbine) identifies the distribution of its time to failure and
    nothing else; its detection probability is set to the lowest value.
"""
from __future__ import annotations

from dataclasses import dataclass

import numba as nb
import numpy as np

from evoim.dwm.hidden import MEMBERS, MIN_RATE, Ensemble, Histories, bootstrap_weights, isotonic
from evoim.envs._beliefs import DamageModel
from evoim.settings import get_setting

STATES = (4, 6, 9, 13)                                # numbers of states that are compared, failure included
RESTARTS, KEPT = 10, 2                                # random starts, and those that are continued to the end
SHORT, LONG, MEMBER_STEPS = 40, 400, 60               # steps of the first round, of the second one, of a member
FIRST_ROUND = 4000                                    # sequences in the first round
TOLERANCE = 1e-7                                      # gain of log-likelihood per sequence that ends the iteration
PRIOR = 0.02                                          # pseudo-transitions of every possible jump
LEFT_OUT = 0.2


# ------------------------------------------------------------------------------------------ records
@dataclass(frozen=True)
class Records:
    """What variant O may use. ``failed[h, c, t]`` refers to the start of step ``t``."""

    action: np.ndarray
    outcome: np.ndarray
    failed: np.ndarray
    kinds: np.ndarray

    def __len__(self) -> int:
        return self.action.shape[0]


def records(data: Histories) -> Records:
    """Remove the damage state from the logs."""
    return Records(data.action, data.outcome, data.state == data.states - 1, data.kinds)


@dataclass(frozen=True)
class Sequences:
    """Distinct observation sequences between start or repair and repair, failure or end of the horizon.

    ``rows[q]`` holds the number ``L`` of steps survived, whether the component failed in the next step, and the
    outcomes of the ``L`` steps (padded with 2). ``count[q]`` is the weight of the sequence. ``failed`` holds the
    number of inspections of failed components without and with a detection.
    """

    rows: np.ndarray
    count: np.ndarray
    failed: np.ndarray


@nb.njit(cache=True)
def _split(action, outcome, failed, kinds, kind, weight, rows, owner, hits):
    """Write all sequences of one type into ``rows``; returns their number."""
    N, C, T = action.shape
    q = 0
    for h in range(N):
        if weight[h] == 0:
            continue
        for c in range(C):
            if kinds[c] != kind:
                continue
            length, over = 0, False
            for t in range(T + 1):
                repair = t < T and action[h, c, t] == 2
                if t == T or repair:
                    if not over:
                        rows[q, 0], rows[q, 1], owner[q] = length, 0, h
                        q += 1
                    length, over = 0, False
                    if t == T:
                        break
                else:
                    o = outcome[h, c, t]
                    if over:
                        if o < 2:
                            hits[o] += weight[h]
                    elif failed[h, c, t + 1]:
                        rows[q, 0], rows[q, 1], owner[q] = length, 1, h
                        q += 1
                        over = True
                        if o < 2:
                            hits[o] += weight[h]
                    else:
                        rows[q, 2 + length] = o
                        length += 1
    return q


def sequences(data: Records, kind: int, weight: np.ndarray | None = None) -> Sequences:
    w = np.ones(len(data)) if weight is None else np.asarray(weight, float)
    N, C, T = data.action.shape
    most = int((data.kinds == kind).sum()) * N + int((data.action[:, data.kinds == kind] == 2).sum())
    rows, owner, hits = np.full((most, T + 2), 2, np.int8), np.zeros(most, np.int64), np.zeros(2)
    q = _split(data.action, data.outcome, data.failed, data.kinds, kind, w, rows, owner, hits)
    rows = rows[:q]
    view = np.ascontiguousarray(rows).view(np.dtype((np.void, rows.shape[1]))).reshape(-1)
    _, first, index = np.unique(view, return_index=True, return_inverse=True)
    return Sequences(rows[first], np.bincount(index.reshape(-1), w[owner[:q]]), hits)


# ------------------------------------------------------------------------------------------ likelihood
@nb.njit(cache=True)
def _forward(rows, count, P, start, detect):
    """Log-likelihood of the sequences under a model with ages, transition ``P[age, i, j]``; the last state is failure."""
    S = start.size - 1
    total = 0.0
    a, b = np.empty(S), np.empty(S)
    for q in range(rows.shape[0]):
        L = rows[q, 0]
        a[:] = start[:S]
        value = np.log(max(a.sum(), 1e-300))
        a /= max(a.sum(), 1e-300)
        for t in range(L):
            b[:] = 0.0
            for i in range(S):
                if a[i] > 0:
                    for j in range(i, S):
                        b[j] += a[i] * P[t, i, j]
            o = rows[q, 2 + t]
            if o < 2:
                for j in range(S):
                    b[j] *= detect[j] if o == 1 else 1.0 - detect[j]
            c = max(b.sum(), 1e-300)
            value += np.log(c)
            a[:] = b / c
        if rows[q, 1]:
            c = 0.0
            for i in range(S):
                c += a[i] * P[L, i, S]
            value += np.log(max(c, 1e-300))
        total += count[q] * value
    return total


def record_likelihood(model: DamageModel, data: Records) -> float:
    """Log-likelihood of the records under any model with these component types, learned or true."""
    total = 0.0
    for kind in range(len(model.initial)):
        s = sequences(data, kind)
        rate = np.clip(model.detection[kind], 1e-6, 1.0 - 1e-6)
        total += _forward(s.rows, s.count, np.ascontiguousarray(model.transition[kind]),
                          np.ascontiguousarray(model.initial[kind]), rate)
        total += s.failed[0] * np.log(1.0 - rate[-1]) + s.failed[1] * np.log(rate[-1])
    return total


# ------------------------------------------------------------------------------------------ fit
@nb.njit(cache=True)
def _expect(rows, count, A, start, detect, moves, first, seen):
    """Expected counts of the hidden events; returns the log-likelihood. ``A`` is ``(M, M + 1)`` for ``M`` live states."""
    M = start.size
    total = 0.0
    longest = rows.shape[1] - 2
    alpha, beta, weight = np.empty((longest + 1, M)), np.empty(M), np.empty(M)
    scale = np.empty(longest + 1)
    moves[:], first[:], seen[:] = 0.0, 0.0, 0.0
    for q in range(rows.shape[0]):
        w = count[q]
        if w == 0:
            continue
        L = int(rows[q, 0])
        alpha[0] = start
        value = 0.0
        for t in range(L):
            o = rows[q, 2 + t]
            c = 0.0
            for j in range(M):
                x = 0.0
                for i in range(j + 1):
                    x += alpha[t, i] * A[i, j]
                if o == 1:
                    x *= detect[j]
                elif o == 0:
                    x *= 1.0 - detect[j]
                alpha[t + 1, j] = x
                c += x
            scale[t] = c
            for j in range(M):
                alpha[t + 1, j] /= c
            value += np.log(c)
        if rows[q, 1]:
            c = 0.0
            for i in range(M):
                c += alpha[L, i] * A[i, M]
            value += np.log(c)
            for i in range(M):
                beta[i] = A[i, M] / c
                moves[i, M] += w * alpha[L, i] * beta[i]
        else:
            beta[:] = 1.0
        for t in range(L - 1, -1, -1):
            o = rows[q, 2 + t]
            for j in range(M):
                if o == 1:
                    seen[j, 1] += w * alpha[t + 1, j] * beta[j]
                elif o == 0:
                    seen[j, 0] += w * alpha[t + 1, j] * beta[j]
                e = detect[j] if o == 1 else (1.0 - detect[j] if o == 0 else 1.0)
                weight[j] = e * beta[j] / scale[t]
            for i in range(M):
                x = 0.0
                for j in range(i, M):
                    y = A[i, j] * weight[j]
                    x += y
                    moves[i, j] += w * alpha[t, i] * y
                beta[i] = x
        for i in range(M):
            first[i] += w * alpha[0, i] * beta[i]
        total += w * value
    return total


@dataclass
class Chain:
    """Parameters of one component type: ``M`` live states and failure."""

    A: np.ndarray                                     # (M, M + 1)
    start: np.ndarray                                 # (M,)
    detect: np.ndarray                                # (M + 1,)
    value: float = -np.inf                            # log-likelihood


def _random_chain(M: int, rng: np.random.Generator) -> Chain:
    A = np.zeros((M, M + 1))
    for i in range(M):
        jump = rng.dirichlet(np.exp(-np.arange(M - i) / 1.0)) if i < M - 1 else np.ones(1)
        leave = rng.uniform(0.02, 0.4)
        A[i, i + 1:] = leave * jump
        A[i, i] = 1.0 - leave
    A[:, M] *= 0.2 * (np.arange(M) + 1) / M
    A[:, M] += 1e-3
    A /= A.sum(1, keepdims=True)
    start = rng.dirichlet(3.0 * np.exp(-np.arange(M) / (0.4 * M)) + 0.05)
    detect = np.sort(rng.uniform(0.0, 1.0, M + 1)) * rng.uniform(0.7, 1.0)
    return Chain(A, start, np.clip(detect, 0.01, 0.99))


def _improve(chain: Chain, s: Sequences, steps: int) -> Chain:
    """Steps of expectation maximization with small pseudo-counts; the detection probability stays ordered."""
    M = chain.start.size
    A, start, detect = chain.A.copy(), chain.start.copy(), chain.detect.copy()
    moves, first, seen = np.empty((M, M + 1)), np.empty(M), np.empty((M, 2))
    allowed = np.triu(np.ones((M, M + 1)))
    size, before = s.count.sum(), -np.inf
    for _ in range(steps):
        value = _expect(s.rows, s.count, A, start, detect[:M], moves, first, seen)
        A = moves + PRIOR * allowed
        A /= A.sum(1, keepdims=True)
        start = (first + 1e-3) / (first + 1e-3).sum()
        hits = np.append(seen[:, 1], s.failed[1])
        n = np.append(seen.sum(1), s.failed.sum())
        # one pseudo-inspection of a failed component with a detection, and a trace elsewhere
        prior = np.append(np.full(M, 1e-3), 1.0)
        detect = np.clip(isotonic((hits + prior * np.append(np.full(M, 0.5), 0.95)) / (n + prior), n + prior),
                         MIN_RATE, 1.0 - MIN_RATE)
        if value - before < TOLERANCE * size:
            break
        before = value
    return Chain(A, start, detect, _expect(s.rows, s.count, A, start, detect[:M], moves, first, seen))


def fit_chain(s: Sequences, states: int, seed: int) -> Chain:
    """Best of ten random starts. In large data sets the first round uses a sample of the sequences."""
    rng = np.random.default_rng([seed, 31, states])
    part = s
    if len(s.rows) > FIRST_ROUND:
        draw = rng.multinomial(FIRST_ROUND, s.count / s.count.sum()).astype(float)
        part = Sequences(s.rows[draw > 0], draw[draw > 0], s.failed * FIRST_ROUND / s.count.sum())
    first = sorted((_improve(_random_chain(states - 1, rng), part, SHORT) for _ in range(RESTARTS)),
                   key=lambda c: -c.value)
    return max((_improve(c, s, LONG) for c in first[:KEPT]), key=lambda c: c.value)


def to_model(chains: list[Chain], ages: int, inspected: list[bool]) -> DamageModel:
    """Damage model with ``K`` states for the simulators; the matrices are the same for all ages."""
    K = chains[0].start.size + 1
    P = np.zeros((len(chains), ages, K, K))
    for k, c in enumerate(chains):
        P[k, :, :-1], P[k, :, -1, -1] = c.A, 1.0
    initial = np.array([np.append(c.start, 0.0) for c in chains])
    detection = np.array([c.detect if seen else np.full(K, MIN_RATE) for c, seen in zip(chains, inspected)])
    return DamageModel(initial=initial, repaired=initial.copy(), transition=P, detection=detection)


def choose_states(data: Records, seed: int, candidates=STATES) -> tuple[int, dict]:
    """Number of states with the highest likelihood of the left-out fifth of the histories."""
    out = np.random.default_rng([seed, 37]).permutation(len(data)) < max(1, round(LEFT_OUT * len(data)))
    kept, value = range(int(data.kinds.max()) + 1), {}
    for K in candidates:
        chains = [fit_chain(sequences(data, k, ~out), K, seed) for k in kept]
        model = to_model(chains, data.action.shape[2] + 1, [True] * len(kept))
        value[K] = record_likelihood(model, Records(data.action[out], data.outcome[out], data.failed[out], data.kinds)) \
            / int(out.sum())
    return max(value, key=value.get), value


def learn_outcomes(setting: str, data: Histories, seed: int = 0, states: int | None = None,
                   members: int = MEMBERS) -> Ensemble:
    """Ensemble of variant O. The number of states is chosen once; a member starts at the model of all histories."""
    if get_setting(setting).correlated:
        raise ValueError("variant O is implemented for systems without a common factor")
    logs, scores = records(data), {}
    if states is None:
        states, scores = choose_states(logs, seed)
    kinds = range(int(logs.kinds.max()) + 1)
    inspected = [bool((logs.action[:, logs.kinds == k] == 1).any()) for k in kinds]
    chains = [fit_chain(sequences(logs, k), states, seed) for k in kinds]
    ages = logs.action.shape[2] + 1
    models = [to_model(chains, ages, inspected)]
    for m in range(members):
        w = bootstrap_weights(len(logs), m, seed)
        models.append(to_model([_improve(c, sequences(logs, k, w), MEMBER_STEPS) for k, c in zip(kinds, chains)],
                               ages, inspected))
    return Ensemble(setting, models[0], models[1:], about={"variant": "O", "histories": len(data), "states": states,
                                                           "left_out_likelihood": {str(k): v for k, v in scores.items()}})
