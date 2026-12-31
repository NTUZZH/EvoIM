"""Common interface of the batched environments and the shared random number streams.

Every environment simulates ``E`` episodes at once. Arrays per component have shape ``(E, n)``, arrays per
episode have shape ``(E,)`` (cost parts) or ``(E, 1)`` (entries of ``system``).

Random numbers
--------------
All environments draw from one counter-based generator. The number that episode ``j`` of a stream receives at
position ``index`` depends only on ``(tag, stream, j, index)``. It does not depend on the number of episodes
simulated together or on the rule. ``tag`` is normally the setting name, and ``index`` is normally
``t * n + i``. Two access paths return identical numbers:

* ``uniforms(tag, stream, first, episodes, shape)`` returns an array ``(episodes, *shape)``;
* ``uniform_at(key, stream_id, episode, index)`` is a compiled scalar function for use inside numba kernels,
  with ``key = tag_key(tag)`` and ``stream_id = STREAMS[stream]``.

Numba does not notice a change of a compiled function that another file imports. After a change of ``uniform_at``
delete the cached files of the kernels that use it.
"""
from __future__ import annotations

import functools
import hashlib
from abc import ABC, abstractmethod

import numba as nb
import numpy as np

NO_ACTION, INSPECT, REPAIR, MAJOR_REPAIR, REPLACE = 0, 1, 2, 3, 4
ACTION_NAMES = ("no action", "inspect", "repair", "major repair", "replace")
COST_PARTS = ("inspection", "repair", "replace", "risk", "campaign", "travel_time", "terminal")

NO_DETECTION, DETECTION, NOT_INSPECTED = 0, 1, 2      # values of the feature ``last_outcome``

STREAMS = {"search": 1, "score": 2, "test": 3}
EPISODE_BITS, INDEX_BITS = 26, 36                     # 67 million episodes, 6.8e10 numbers per episode


# ------------------------------------------------------------------------------------------ random numbers
@nb.njit("uint64(uint64)", inline="always", cache=True)
def _mix64(z):
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


@nb.njit("float64(uint64, int64, int64, int64)", inline="always", cache=True)
def uniform_at(key, stream_id, episode, index):
    """Uniform number in [0, 1) at one position of a stream.

    The position (stream, episode, index) is packed into 64 bits and passed through two bijective mixing
    rounds, so two different positions of one tag never share a 64-bit word.
    """
    x = (np.uint64(stream_id) << np.uint64(62)) | (np.uint64(episode) << np.uint64(36)) | np.uint64(index)
    z = _mix64(_mix64(x + np.uint64(0x9E3779B97F4A7C15)) ^ key)
    return np.float64(z >> np.uint64(11)) * 1.1102230246251565e-16


@nb.njit("void(float64[:, ::1], uint64, int64, int64)", cache=True)
def _fill_uniforms(out, key, stream_id, first):
    for e in range(out.shape[0]):
        for j in range(out.shape[1]):
            out[e, j] = uniform_at(key, stream_id, first + e, j)


def tag_key(tag: str) -> np.uint64:
    """64-bit key of a tag (setting name, or setting name plus the purpose of the numbers)."""
    return np.uint64(int.from_bytes(hashlib.blake2b(tag.encode(), digest_size=8).digest(), "little"))


def check_stream(stream: str, first: int, episodes: int, per_episode: int = 1) -> int:
    """Validate a request for random numbers and return the integer code of the stream."""
    if stream not in STREAMS:
        raise ValueError(f"unknown stream {stream!r}; use one of {sorted(STREAMS)}")
    if episodes < 1 or first < 0 or first + episodes > 1 << EPISODE_BITS:
        raise ValueError(f"episodes {first} to {first + episodes} are outside the stream")
    if per_episode > 1 << INDEX_BITS:
        raise ValueError("too many random numbers per episode")
    return STREAMS[stream]


def uniforms(tag: str, stream: str, first: int, episodes: int, shape) -> np.ndarray:
    """Uniform numbers in [0, 1) of shape ``(episodes, *shape)``; row ``e`` belongs to episode ``first + e``."""
    shape = (shape,) if np.isscalar(shape) else tuple(shape)
    size = int(np.prod(shape))
    code = check_stream(stream, first, episodes, size)
    out = np.empty((episodes, size))
    _fill_uniforms(out, tag_key(tag), code, first)
    return out.reshape((episodes, *shape))


# ------------------------------------------------------------------------------------------ features
class Features(dict):
    """Dictionary whose expensive entries are computed at the first access.

    ``lazy`` maps a name to a function without arguments. The entry counts as present for ``in``, ``keys``,
    ``len`` and iteration. ``close`` is called when the environment moves on: an entry that was not read before
    the step can no longer be computed and raises an error.
    """

    def __init__(self, values: dict, lazy: dict | None = None):
        super().__init__(values)
        self._lazy = dict(lazy or {})
        self._open = True

    def close(self) -> None:
        self._open = False

    def __missing__(self, name):
        if name not in self._lazy:
            raise KeyError(name)
        if not self._open:
            raise RuntimeError(f"feature {name!r} was not read before the environment moved on")
        value = self[name] = self._lazy.pop(name)()
        return value

    def __contains__(self, name):
        return dict.__contains__(self, name) or name in self._lazy

    def get(self, name, default=None):
        return self[name] if name in self else default

    def materialize(self) -> "Features":
        """Compute all entries and return self."""
        for name in list(self._lazy):
            self[name]
        return self

    def __iter__(self):
        yield from list(dict.keys(self)) + list(self._lazy)

    def __len__(self):
        return dict.__len__(self) + len(self._lazy)

    def keys(self):
        return list(self)

    def values(self):
        return [self[name] for name in self]

    def items(self):
        return [(name, self[name]) for name in self]


def constant_field(values, episodes: int, n: int) -> np.ndarray:
    """Read-only array ``(episodes, n)`` for a feature that never changes."""
    out = np.array(np.broadcast_to(np.asarray(values, dtype=float), (episodes, n)))
    out.flags.writeable = False
    return out


# ------------------------------------------------------------------------------------------ environments
class BatchEnv(ABC):
    """Base class of the batched environments.

    A subclass sets ``name``, ``family``, ``n``, ``horizon``, ``discount`` and ``actions`` (the action codes it
    has), and implements ``_reset``, ``features`` and ``_step``. The base class checks the arguments, keeps the
    step counter and passes a clean ``int8`` action array of shape ``(E, n)`` to ``_step``.

    ``classes`` describes component classes with different costs or roles, for the feedback report: a pair of the class
    names and the class index of every component ``(n,)``. It is None where all components are of one kind.

    Conventions for the common features:

    * ``last_outcome``: outcome of the previous step (2 when the component was not inspected in that step and
      at ``t = 0``);
    * ``steps_since_inspection`` and ``steps_since_repair``: 0 at the first decision after the inspection or
      repair, then one more per step; equal to ``t`` when the event has not happened in the episode.
    """

    name: str
    family: str
    n: int
    horizon: int
    discount: float
    actions: tuple = (NO_ACTION, INSPECT, REPAIR)
    classes: tuple | None = None

    episodes: int = 0
    first: int = 0
    stream: str | None = None
    _t: int = 0
    _stream_id: int = 0

    @property
    def tag(self) -> str:
        """Tag of the random numbers; settings with the same tag share their numbers."""
        return self.name

    @property
    def t(self) -> int:
        return self._t

    @property
    def done(self) -> bool:
        return self._t >= self.horizon

    def reset(self, episodes: int, stream: str, first: int = 0) -> None:
        """Start ``episodes`` new episodes: numbers ``first`` to ``first + episodes - 1`` of ``stream``."""
        self._stream_id = check_stream(stream, int(first), int(episodes))
        self.episodes, self.first, self.stream, self._t = int(episodes), int(first), stream, 0
        self._key = tag_key(self.tag)
        self._reset()

    def step(self, action, priority=None, **options) -> dict:
        """Apply one action per component and return the discounted cost parts of the step, each ``(E,)``."""
        if self.episodes == 0:
            raise RuntimeError("call reset before step")
        if self.done:
            raise RuntimeError("the episodes have ended; call reset")
        parts = self._step(self.check_action(action), priority, **options)
        self._t += 1
        return parts

    def check_action(self, action) -> np.ndarray:
        """Return the actions as ``int8`` of shape ``(E, n)`` or raise ValueError."""
        a = np.asarray(action)
        if a.shape != (self.episodes, self.n):
            raise ValueError(f"action has shape {a.shape}, expected {(self.episodes, self.n)}")
        if a.dtype.kind not in "biuf":
            raise ValueError(f"action has type {a.dtype}, expected integers")
        codes = _as_codes(a if a.flags.c_contiguous else np.ascontiguousarray(a))
        bad = _first_unknown(codes, _known_codes(tuple(self.actions)))
        if bad >= 0:
            raise ValueError(f"action {a.reshape(-1)[bad]} is not available in {self.name}; "
                             f"available: {[f'{c} ({ACTION_NAMES[c]})' for c in self.actions]}")
        return codes

    @abstractmethod
    def _reset(self) -> None:
        """Set the state of all episodes at step 0."""

    @abstractmethod
    def features(self) -> tuple[dict, dict]:
        """Return ``(assets, system)`` for the current step."""

    @abstractmethod
    def _step(self, action: np.ndarray, priority) -> dict:
        """Advance all episodes by one step; ``self._t`` still holds the index of the step."""


@functools.lru_cache(maxsize=None)
def _known_codes(actions: tuple) -> np.ndarray:
    known = np.zeros(128, dtype=np.bool_)
    known[list(actions)] = True
    return known


def _as_codes(a: np.ndarray) -> np.ndarray:
    if a.dtype == np.int8:
        return a
    codes = np.full(a.shape, -1, dtype=np.int8)       # -1 marks values that are not a small integer
    return _codes(a.reshape(-1), codes.reshape(-1)).reshape(a.shape)


@nb.njit(cache=True)
def _codes(a, codes):
    for j in range(a.size):
        v = a[j]
        if v >= 0 and v < 127:
            c = np.int8(v)
            if c == v:
                codes[j] = c
    return codes


@nb.njit(cache=True)
def _first_unknown(codes, known):
    flat = codes.reshape(-1)
    for j in range(flat.size):
        if flat[j] < 0 or not known[flat[j]]:
            return j
    return -1
