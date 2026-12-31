"""Deterioration models learned from logged histories of the IMP-MARL systems.

One history is one system over its whole horizon: one turbine, or one k-out-of-n system. ``Histories`` holds ``N``
of them. A k-out-of-n history therefore contains ``n`` component histories of the same type, a turbine history one
history of each of its three levels. ``component_histories`` returns the number per type.

Random numbers. The logs use the stream code 0, which the environments never use (search 1, score 2, test 3), and a
tag of their own per setting, logging policy, data seed and part. The first ``N`` histories of a data seed are the
same for every size, so the data sets of one seed are nested.

Logging policies, per controllable component and step: ``random`` repairs with probability 0.05 and inspects with
probability 0.30; ``expert`` follows the expert heuristic of the benchmark, but takes the action of the random
policy with probability 0.10; ``mixture`` takes one of the two for a whole history, with probability 0.5 each. In
the settings of the study the expert heuristic inspects all components, so it needs no beliefs.

Variant S (damage states logged)
    ``fit_states`` counts transitions per type, time since repair and state, with exponential weights for neighboring
    ages, and shrinks every row towards the jumps seen in neighboring states at similar ages. Range of the weights
    and strength of the shrinkage are chosen by the likelihood of left-out histories inside the data set
    (``choose_smoothing``). ``PLAIN`` is a plain estimator: counts per age, shrunk towards the
    matrix pooled over all ages. The pooled matrix mixes the fast growth of cracks that are deep at an early age with
    the slow growth of equally deep old ones and therefore gives too few early failures; its held-out likelihood is
    lower (``scripts/dwm/estimator_study.py``). The weights leave a bias that more histories do not remove while the
    range stays the same: in owf_1 with a range of 4 steps, the range chosen in most data sets of 3,000 and 10,000
    histories, unlimited data still give too little early growth. The detection probability is an isotonic regression over the damage
    state, shrunk towards a logistic curve, and the distribution after a repair is shrunk towards the initial one.

Variant O (actions, inspection outcomes and failures logged) is in ``evoim/dwm/outcomes.py``.

``Ensemble`` holds the model fitted to all histories and five models fitted to bootstrap samples of histories.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numba as nb
import numpy as np

from evoim.envs import owf, struct
from evoim.envs._beliefs import CommonFactorModel, DamageModel
from evoim.envs.base import EPISODE_BITS, tag_key, uniform_at
from evoim.settings import Setting, get_setting

LOG_STREAM = 0                                        # not one of the codes in ``base.STREAMS``
POLICIES = ("random", "expert", "mixture")
P_REPAIR, P_INSPECT, P_RANDOM_ACTION = 0.05, 0.30, 0.10
MEMBERS = 5
FOLDS = 5
UNSEEN = 0.02                                         # weight of jumps that no neighboring state has shown
MIN_RATE = 1e-4                                       # learned detection probabilities stay inside [1e-4, 1 - 1e-4]


# ------------------------------------------------------------------------------------------ true systems
@dataclass(frozen=True)
class Layout:
    """Components of one logged system: type of each one and whether actions are possible on it."""

    kinds: np.ndarray
    control: np.ndarray
    horizon: int
    interval: int                                     # expert heuristic: steps between two inspection campaigns


def layout(setting: Setting | str) -> Layout:
    s = get_setting(setting) if isinstance(setting, str) else setting
    interval, count = s.expert_constants["interval"], s.expert_constants["count"]
    if count != s.n:
        raise ValueError(f"the expert heuristic of {s.name} selects components by their beliefs; "
                         "logs are implemented for settings in which it inspects all components")
    if s.family == "owf":
        return Layout(np.tile([0, 1, 2], s.units), np.tile([True, True, False], s.units), s.horizon, interval)
    return Layout(np.zeros(s.n, np.int64), np.ones(s.n, bool), s.horizon, interval)


def true_model(setting: Setting | str) -> tuple[DamageModel, CommonFactorModel | None]:
    """Model of the benchmark; used to generate logs and to score learned models, never by an estimator."""
    s = get_setting(setting) if isinstance(setting, str) else setting
    return (owf.load_model(), None) if s.family == "owf" else struct.load_model(s.correlated)


# ------------------------------------------------------------------------------------------ logs
@dataclass(frozen=True)
class Histories:
    """``N`` logged histories of systems with ``C`` components over ``T`` steps.

    ``state[h, c, t]`` is the damage state before step ``t`` (``t = T``: at the end). The action of step ``t`` leads
    to ``state[h, c, t + 1]``, and ``outcome[h, c, t]`` is the result of an inspection of that new state: 0 no
    detection, 1 detection, 2 not inspected. State ``S - 1`` is failure.
    """

    state: np.ndarray
    action: np.ndarray
    outcome: np.ndarray
    kinds: np.ndarray
    states: int

    def __len__(self) -> int:
        return self.state.shape[0]

    @property
    def horizon(self) -> int:
        return self.action.shape[2]

    def first(self, count: int) -> "Histories":
        return replace(self, state=self.state[:count], action=self.action[:count], outcome=self.outcome[:count])

    def component_histories(self) -> list[int]:
        """Number of component histories per type."""
        return [len(self) * int((self.kinds == k).sum()) for k in range(int(self.kinds.max()) + 1)]


@nb.njit(cache=True)
def _draw(cumulative, u, first):
    j = first
    last = cumulative.size - 1
    while j < last and cumulative[j] <= u:
        j += 1
    return j


@nb.njit(cache=True)
def _generate(key, first, policy, interval, kinds, control, prior, initial, repaired, P, O1, state, action, outcome):
    """All arguments with probabilities hold cumulative sums, except ``O1``."""
    N, C, T = action.shape
    for h in range(N):
        e = first + h
        free = 4 * (T + 1) * C                        # positions behind those of the components
        by_expert = policy == 1 or (policy == 2 and uniform_at(key, LOG_STREAM, e, free) < 0.5)
        factor = _draw(prior, uniform_at(key, LOG_STREAM, e, free + 1), 0)
        for c in range(C):
            k = kinds[c]
            s = _draw(initial[k, factor], uniform_at(key, LOG_STREAM, e, 4 * (T * C + c)), 0)
            state[h, c, 0] = s
            age, seen = 0, 2
            for t in range(T):
                at = 4 * (t * C + c)
                a = 0
                if control[c]:
                    u = uniform_at(key, LOG_STREAM, e, at + 2)
                    a = 2 if u < P_REPAIR else (1 if u < P_REPAIR + P_INSPECT else 0)
                    if by_expert and uniform_at(key, LOG_STREAM, e, at + 3) >= P_RANDOM_ACTION:
                        a = 2 if seen == 1 else (1 if t > 0 and t % interval == 0 else 0)
                u = uniform_at(key, LOG_STREAM, e, at)
                if a == 2:
                    s, age = _draw(repaired[k], u, 0), 0
                else:
                    s, age = _draw(P[k, age, s], u, s), age + 1
                seen = 2
                if a == 1:
                    seen = 1 if uniform_at(key, LOG_STREAM, e, at + 1) < O1[k, s] else 0
                state[h, c, t + 1], action[h, c, t], outcome[h, c, t] = s, a, seen


def generate(setting: str, policy: str, count: int, seed: int, part: str = "train", first: int = 0) -> Histories:
    """Histories ``first`` to ``first + count - 1`` of one data seed. ``part`` separates training and held-out data."""
    if policy not in POLICIES:
        raise ValueError(f"unknown logging policy {policy!r}; use one of {POLICIES}")
    if count < 1 or first < 0 or first + count > 1 << EPISODE_BITS:
        raise ValueError("the number of histories is outside the stream")
    about, (model, factor) = layout(setting), true_model(setting)
    if factor is None:
        prior, initial = np.ones(1), model.initial[:, None, :]
    else:
        prior, initial = np.cumsum(factor.prior), factor.initial[None]
    C, T = about.kinds.size, about.horizon
    out = Histories(np.empty((count, C, T + 1), np.int8), np.empty((count, C, T), np.int8),
                    np.empty((count, C, T), np.int8), about.kinds, model.initial.shape[1])
    _generate(tag_key(f"logs/{setting}/{policy}/{seed}/{part}"), first, POLICIES.index(policy), about.interval,
              about.kinds, about.control, prior, np.cumsum(initial, -1), np.cumsum(model.repaired, -1),
              np.cumsum(model.transition, -1), np.ascontiguousarray(model.detection), out.state, out.action, out.outcome)
    return out


# ------------------------------------------------------------------------------------------ counts
@dataclass(frozen=True)
class Counts:
    """Sufficient statistics of variant S, per component type."""

    moves: np.ndarray                                 # (kinds, ages, S, S), transitions without repair
    repaired: np.ndarray                              # (kinds, S), state directly after a repair
    initial: np.ndarray                               # (kinds, S)
    outcomes: np.ndarray                              # (kinds, S, 2), no detection and detection by damage state

    def __add__(self, other):
        return Counts(*(getattr(self, f) + getattr(other, f) for f in self.__dataclass_fields__))

    def __sub__(self, other):
        return Counts(*(getattr(self, f) - getattr(other, f) for f in self.__dataclass_fields__))


@nb.njit(cache=True)
def _count(state, action, outcome, kinds, weight, moves, repaired, initial, outcomes):
    N, C, T = action.shape
    for h in range(N):
        w = weight[h]
        if w == 0:
            continue
        for c in range(C):
            k, age = kinds[c], 0
            initial[k, state[h, c, 0]] += w
            for t in range(T):
                a, new = action[h, c, t], state[h, c, t + 1]
                if a == 2:
                    repaired[k, new] += w
                    age = 0
                else:
                    moves[k, age, state[h, c, t], new] += w
                    age += 1
                    if a == 1:
                        outcomes[k, new, outcome[h, c, t]] += w


def count(data: Histories, weight: np.ndarray | None = None) -> Counts:
    """Counts of all histories; ``weight`` is the multiplicity of each history in a bootstrap sample or a fold."""
    kinds, S = int(data.kinds.max()) + 1, data.states
    out = Counts(np.zeros((kinds, data.horizon + 1, S, S)), np.zeros((kinds, S)), np.zeros((kinds, S)),
                 np.zeros((kinds, S, 2)))
    w = np.ones(len(data)) if weight is None else np.asarray(weight, float)
    _count(data.state, data.action, data.outcome, data.kinds, w, out.moves, out.repaired, out.initial, out.outcomes)
    return out


# ------------------------------------------------------------------------------------------ variant S
@dataclass(frozen=True)
class Smoothing:
    """Ranges and strengths of the shrinkage; strengths are numbers of pseudo-observations. ``width = 0`` selects the
    plain estimator, in which a state that was never seen keeps its damage."""

    ages: float = 4.0                                 # steps, range of the exponential weights of neighboring ages
    width: float = 0.7                                # states, range of the exponential weights of neighboring states
    strength: float = 5.0                             # neighboring states in the row of one age
    monotone: bool = False                            # more damage now never means less damage one step later
    start_width: float = 1.0                          # range of the neighbors for the initial distribution
    start: float = 30.0                               # neighbors in the initial distribution
    repair: float = 10.0                              # initial distribution in the one after a repair
    curve: float = 10.0                               # logistic curve in the detection probability of a state


PLAIN = Smoothing(width=0.0, strength=5.0, start_width=0.0, start=0.0, repair=0.0, curve=0.0)
AGES, WIDTHS, ROW_STRENGTHS = (1.0, 2.0, 4.0, 8.0, np.inf), (0.7, 1.5, 3.0), (1.0, 5.0, 25.0)
START_WIDTHS, STRENGTHS = (0.5, 1.0, 2.0), (1.0, 10.0, 100.0, 1000.0)


@nb.njit(cache=True)
def isotonic(y, w):
    """Weighted least squares fit of a non-decreasing sequence (pool adjacent violators)."""
    n = y.size
    value, weight, size = np.empty(n), np.empty(n), np.empty(n, np.int64)
    m = 0
    for i in range(n):
        value[m], weight[m], size[m] = y[i], w[i], 1
        m += 1
        while m > 1 and value[m - 2] > value[m - 1]:
            total = weight[m - 2] + weight[m - 1]
            value[m - 2] = (value[m - 2] * weight[m - 2] + value[m - 1] * weight[m - 1]) / total
            weight[m - 2], size[m - 2] = total, size[m - 2] + size[m - 1]
            m -= 1
    out, at = np.empty(n), 0
    for b in range(m):
        out[at:at + size[b]] = value[b]
        at += size[b]
    return out


@nb.njit(cache=True)
def _ordered_rows(P, weight):
    """Rows whose survival functions do not decrease with the current state, by isotonic regression per column."""
    S = P.shape[0]
    tail = np.zeros((S, S))
    for i in range(S):
        total = 0.0
        for j in range(S - 1, -1, -1):
            total += P[i, j]
            tail[i, j] = total
    for j in range(S):
        tail[:, j] = isotonic(tail[:, j], weight)
    out = np.zeros((S, S))
    for i in range(S):
        for j in range(S):
            out[i, j] = max(0.0, tail[i, j] - (tail[i, j + 1] if j + 1 < S else 0.0))
        for j in range(i):                            # rounding must not create a way back
            out[i, i] += out[i, j]
            out[i, j] = 0.0
        out[i] /= out[i].sum()
    return out


def _plain(c: np.ndarray, strength: float) -> np.ndarray:
    """Counts of one type per age, shrunk towards the matrix pooled over the ages."""
    pooled = c.sum(0)
    n = pooled.sum(1, keepdims=True)
    pooled = np.where(n > 0, pooled / np.maximum(n, 1), np.eye(len(n)))
    return (c + strength * pooled) / (c.sum(-1, keepdims=True) + strength)


@nb.njit(cache=True)
def _smooth(counts, by_age, by_state, strength):
    """Transition matrices ``(ages, S, S)`` of one type and the weight of every row.

    ``by_age`` and ``by_state`` hold the weights of the neighbors. The neighboring states enter by the size of the
    jump. Failure is not a neighbor of the other states, because it only stays. A jump beyond the last state ends
    in the last state.
    """
    A, S = counts.shape[:2]
    P, rows = np.zeros((A, S, S)), np.zeros((A, S))
    c, near, overall = np.empty((S, S)), np.empty(S), np.empty(S)
    for a in range(A):
        c[:] = 0.0
        for a2 in range(A):
            w = by_age[a, a2]
            if w > 1e-12:
                for i in range(S):
                    for j in range(i, S):
                        c[i, j] += w * counts[a2, i, j]
        for d in range(S):
            overall[d] = 1.0 / S
            for i in range(min(S - 1, S - d)):
                overall[d] += c[i, i + d]
        overall /= overall.sum()
        for i in range(S - 1):
            near[:] = 0.0
            total = 0.0
            for i2 in range(S - 1):
                w = by_state[i, i2]
                for d in range(S - i2):
                    near[d] += w * c[i2, i2 + d]
            total = near.sum() + 1e-300 * S
            n = strength
            for j in range(i, S):
                P[a, i, j] = c[i, j]
                n += c[i, j]
            for d in range(S):
                base = (1.0 - UNSEEN) * (near[d] + 1e-300) / total + UNSEEN * (0.9 * overall[d] + 0.1 / S)
                P[a, i, min(i + d, S - 1)] += strength * base
            for j in range(i, S):
                P[a, i, j] /= n
            rows[a, i] = n
        P[a, S - 1, S - 1], rows[a, S - 1] = 1.0, c[S - 1, S - 1] + strength
    return P, rows


def _weights(size: int, width: float) -> np.ndarray:
    gap = np.abs(np.subtract.outer(np.arange(size), np.arange(size)))
    return np.exp(-gap / width)


def transitions(moves: np.ndarray, s: Smoothing) -> np.ndarray:
    """Transition matrices ``(kinds, ages, S, S)`` from counts of the same shape."""
    if s.width == 0:
        return np.stack([_plain(c, s.strength) for c in moves])
    by_age, by_state = _weights(moves.shape[1], s.ages), _weights(moves.shape[2], s.width)
    out = []
    for c in moves:
        P, rows = _smooth(c, by_age, by_state, s.strength)
        out.append(np.stack([_ordered_rows(p, n) for p, n in zip(P, rows)]) if s.monotone else P)
    return np.stack(out)


def logistic_curve(outcomes: np.ndarray) -> np.ndarray:
    """Logistic detection curve over the damage state or over its logarithm, whichever has the higher likelihood.

    Newton steps on two coefficients with a weak normal prior, which keeps the fit finite in small data sets. A
    negative slope is replaced by a constant probability.
    """
    n, hits = outcomes.sum(1), outcomes[:, 1]
    S = n.size
    best = -np.inf, None
    for x in (np.arange(S) / (S - 1.0), np.log1p(np.arange(S)) / np.log(S)):
        for free in (True, False):
            design = np.stack([np.ones(S), x], 1)[:, :1 + free]
            prior = np.diag([1e-2, 4e-3][:1 + free])
            b = np.zeros(1 + free)
            for _ in range(40):
                p = 1.0 / (1.0 + np.exp(-design @ b))
                gradient = design.T @ (hits - n * p) - prior @ b
                step = np.linalg.solve((design * (n * p * (1 - p))[:, None]).T @ design + prior, gradient)
                b = b + step * min(1.0, 4.0 / max(np.abs(step).max(), 1e-12))
                if np.abs(step).max() < 1e-8:
                    break
            if not free or b[1] >= 0:
                break
        eta = design @ b
        value = float((hits * eta - n * np.logaddexp(0.0, eta)).sum())
        if value > best[0]:
            best = value, 1.0 / (1.0 + np.exp(-eta))
    return best[1]


def detection_curve(outcomes: np.ndarray, strength: float = 0.0) -> np.ndarray:
    """Detection probability per damage state: isotonic regression, linear between the inspected states.

    With ``strength > 0`` every state gets this number of pseudo-inspections with the rate of the logistic curve.
    """
    if outcomes.sum() == 0:                           # never inspected: an inspection does not detect anything
        return np.full(len(outcomes), MIN_RATE)
    if strength > 0:
        p = logistic_curve(outcomes)
        outcomes = outcomes + strength * np.stack([1.0 - p, p], -1)
    n = outcomes.sum(1)
    seen = np.flatnonzero(n > 0)
    fit = isotonic(outcomes[seen, 1] / n[seen], n[seen])
    return np.clip(np.interp(np.arange(n.size), seen, fit), MIN_RATE, 1.0 - MIN_RATE)


def initial_distribution(c: np.ndarray, width: float, strength: float) -> np.ndarray:
    """Distribution over the states from counts ``(kinds, S)``, shrunk towards the counts of neighboring states."""
    x = c + 1e-3
    if width > 0:
        distance = np.abs(np.subtract.outer(np.arange(c.shape[1]), np.arange(c.shape[1])))
        near = c @ np.exp(-distance / width) + 1e-3
        x = x + strength * near / near.sum(1, keepdims=True)
    return x / x.sum(1, keepdims=True)


def repaired_distribution(c: np.ndarray, initial: np.ndarray, strength: float) -> np.ndarray:
    """Distribution after a repair, shrunk towards the initial one, which is used when no repair was logged."""
    x = c + strength * initial + 1e-3
    return np.where(c.sum(1, keepdims=True) > 0, x / x.sum(1, keepdims=True), initial)


def fit_states(c: Counts, s: Smoothing) -> DamageModel:
    """Learned model of variant S."""
    initial = initial_distribution(c.initial, s.start_width, s.start)
    return DamageModel(initial=initial, repaired=repaired_distribution(c.repaired, initial, s.repair),
                       transition=transitions(c.moves, s),
                       detection=np.stack([detection_curve(o, s.curve) for o in c.outcomes]))


def log_likelihood(model: DamageModel, c: Counts, floor: float = 1e-6) -> dict:
    """Log-likelihood of counts, by part. ``floor`` is mixed into the transition rows for an estimator that rules
    out jumps it has not seen; it is far below the resolution of the data."""
    S = c.initial.shape[1]
    reach = np.triu(np.ones((S, S)))
    P = (1.0 - floor) * model.transition + floor * reach / reach.sum(1, keepdims=True)
    detect = np.clip(model.detection, 1e-6, 1 - 1e-6)
    used = c.moves > 0
    return {"moves": float((c.moves[used] * np.log(P[used])).sum()),
            "initial": float((c.initial * np.log(np.maximum(model.initial, 1e-9))).sum()),
            "repaired": float((c.repaired * np.log(np.maximum(model.repaired, 1e-9))).sum()),
            "outcomes": float((c.outcomes * np.log(np.stack([1 - detect, detect], -1))).sum())}


def choose_smoothing(data: Histories, seed: int = 0, monotone=(False, True)) -> Smoothing:
    """Strengths with the highest likelihood of left-out histories (five folds inside the data set)."""
    fold = np.random.default_rng([seed, 11]).permutation(len(data)) % FOLDS
    parts = [count(data, fold == f) for f in range(FOLDS)]
    total = parts[0]
    for part in parts[1:]:
        total = total + part
    training = [total - part for part in parts]
    reach = 1e-6 * np.triu(np.ones((data.states,) * 2)) / np.arange(data.states, 0, -1)[:, None]
    cells = [np.nonzero(part.moves) for part in parts]

    def moves(s):
        value = 0.0
        for train, part, used in zip(training, parts, cells):
            P = transitions(train.moves, s)
            value += float((part.moves[used] * np.log((1 - 1e-6) * P[used] + reach[used[2:]])).sum())
        return value

    def start(s):
        return sum(float((part.initial * np.log(initial_distribution(train.initial, s.start_width, s.start))).sum())
                   for train, part in zip(training, parts))

    def repair(s):
        value = 0.0
        for train, part in zip(training, parts):
            first = initial_distribution(train.initial, s.start_width, s.start)
            value += float((part.repaired * np.log(repaired_distribution(train.repaired, first, s.repair))).sum())
        return value

    def curve(s):
        value = 0.0
        for train, part in zip(training, parts):
            for a, b in zip(train.outcomes, part.outcomes):
                p = detection_curve(a, s.curve)
                value += float((b * np.log(np.stack([1.0 - p, p], -1))).sum())
        return value

    # The parts of the likelihood are separate. For the transitions, one coordinate block after the other.
    best = Smoothing(monotone=monotone[-1])
    best = max((replace(best, ages=h, strength=a) for h in AGES for a in ROW_STRENGTHS), key=moves)
    best = max((replace(best, width=w, monotone=m) for w in WIDTHS for m in monotone), key=moves)
    best = max((replace(best, start_width=w, start=a) for w in START_WIDTHS for a in STRENGTHS), key=start)
    best = max((replace(best, repair=a) for a in STRENGTHS), key=repair)
    return max((replace(best, curve=a) for a in STRENGTHS), key=curve)


# ------------------------------------------------------------------------------------------ ensemble
def bootstrap_weights(count_: int, member: int, seed: int) -> np.ndarray:
    """Multiplicity of every history in the bootstrap sample of one member."""
    rng = np.random.default_rng([seed, 23, member])
    return np.bincount(rng.integers(count_, size=count_), minlength=count_).astype(float)


@dataclass
class Ensemble:
    """Learned models of one data set: ``point`` uses all histories, ``members`` use bootstrap samples."""

    setting: str
    point: DamageModel
    members: list
    factors: list | None = None                       # common factor per member, correlated systems
    point_factor: CommonFactorModel | None = None
    about: dict = field(default_factory=dict)         # origin of the data, smoothing, tuned heuristic

    def save(self, path: str | Path) -> None:
        models = [self.point, *self.members]
        arrays = {f"{name}_{j}": getattr(m, name).astype(np.float64) for j, m in enumerate(models)
                  for name in ("initial", "repaired", "transition", "detection")}
        for j, f in enumerate([self.point_factor, *self.factors] if self.factors else []):
            arrays[f"factor_prior_{j}"], arrays[f"factor_initial_{j}"] = f.prior, f.initial
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as handle:
            np.savez_compressed(handle, about=json.dumps({"setting": self.setting, "members": len(self.members),
                                                          **self.about}), **arrays)

    @classmethod
    def load(cls, path: str | Path) -> "Ensemble":
        with np.load(path) as f:
            about = json.loads(str(f["about"]))
            models = [DamageModel(*(f[f"{name}_{j}"] for name in ("initial", "repaired", "transition", "detection")))
                      for j in range(about["members"] + 1)]
            factors = [CommonFactorModel(f[f"factor_prior_{j}"], f[f"factor_initial_{j}"])
                       for j in range(len(models))] if "factor_prior_0" in f.files else None
        setting = about.pop("setting")
        about.pop("members")
        return cls(setting, models[0], models[1:], factors[1:] if factors else None,
                   factors[0] if factors else None, about)


def learn_states(setting: str, data: Histories, seed: int = 0, smoothing: Smoothing | None = None,
                 members: int = MEMBERS) -> Ensemble:
    """Ensemble of variant S. The strengths are chosen once, on all histories, and used by every member."""
    s = smoothing or choose_smoothing(data, seed)
    weights = [None] + [bootstrap_weights(len(data), m, seed) for m in range(members)]
    models = [fit_states(count(data, w), s) for w in weights]
    factors = None
    if get_setting(setting).correlated:
        factors = [common_factor(data.state[:, :, 0], m.initial[0], w) for m, w in zip(models, weights)]
    return Ensemble(setting, models[0], models[1:], factors[1:] if factors else None, factors[0] if factors else None,
                    {"variant": "S", "histories": len(data), "smoothing": asdict(s)})


# ------------------------------------------------------------------------------------------ common factor
FACTOR_BINS = 80


def common_factor(start: np.ndarray, marginal: np.ndarray, weight: np.ndarray | None = None) -> CommonFactorModel:
    """Distribution of the initial damage given one common factor, from the initial states ``(N, C)`` of systems.

    One-factor Gaussian copula: the damage of a component is an increasing function of sqrt(r) z + sqrt(1 - r) e with
    a standard normal factor z of the system and standard normal e. The correlation r is the ratio of the mean
    product of two components of one system to the mean square of their normal scores, with the median position of
    a state inside its probability interval.
    """
    from scipy.special import ndtr, ndtri

    w = np.ones(len(start)) if weight is None else weight
    top = np.cumsum(marginal)
    score = ndtri(np.clip(top - 0.5 * marginal, 1e-9, 1 - 1e-9))[start]
    n = score.shape[1]
    square = (score ** 2).sum(1)
    pairs = (score.sum(1) ** 2 - square) / (n - 1)
    r = float(np.clip((w * pairs).sum() / (w * square).sum(), 0.0, 0.99))
    z = ndtri((np.arange(FACTOR_BINS) + 0.5) / FACTOR_BINS)
    edge = ndtri(np.clip(top, 1e-15, 1 - 1e-15))
    edge[-1] = np.inf
    below = ndtr((edge[None] - np.sqrt(r) * z[:, None]) / np.sqrt(1 - r))
    initial = np.maximum(np.diff(below, axis=1, prepend=0.0), 0.0)
    return CommonFactorModel(np.full(FACTOR_BINS, 1.0 / FACTOR_BINS), initial / initial.sum(1, keepdims=True))
