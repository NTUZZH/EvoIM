"""Released policy networks of IMP-MARL as policies of the batched and of the official environments.

The archive ``best_agent_networks.zip`` of Zenodo record 8032339 holds, per training run, the recurrent network of the
agents at its best checkpoint. All agents of a run share one network: a linear layer with rectified output, a gated
recurrent cell and a linear output layer with one value per action. Input of an agent: its damage belief, the step
divided by the horizon, its last action (one-hot, zeros at the first step) and its number (one-hot). In the published
tests every agent takes the action with the highest value. The weights are read with ``torch.load(weights_only=True)``
and evaluated in numpy with single precision, as in the original code.
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from evoim.envs import owf, struct
from evoim.envs.base import INSPECT, REPAIR, BatchEnv
from evoim.evaluator import BATCH_CELLS
from evoim.official import OfficialEnv
from evoim.settings import REFERENCE

FOLDER = re.compile(r"^(?P<method>[a-z]+)_uc_\d+_(?P<setting>(?:struct_uc|struct_c|owf)_\d+(?:_cc)?)(?:_True)?_"
                    r"(?P<seed>\d+)__(?P<date>.+)$")
RUN = re.compile(r"/test/test_10000_(?P<name>[^/]+?)__\d{4}-\d{2}-\d{2}_[^/_]+/info\.json$")


@dataclass(frozen=True)
class Released:
    """One released network with the published cost of its checkpoint."""

    name: str
    method: str
    setting: str
    seed: int
    path: Path
    published: float | None


def published_costs() -> dict[str, float]:
    """Lowest published test cost per training run, from the tables parsed from the logs of the record."""
    out = {}
    for path in sorted(REFERENCE.glob("impmarl_runs_*.csv")):
        with path.open(newline="") as f:
            for row in csv.DictReader(f):
                match = RUN.search(row["path"])
                if match:
                    out[match["name"]] = float(row["cost_best"])
    return out


def released_networks(folder: Path, setting: str) -> list[Released]:
    """Networks of a setting below ``folder``, best published cost first."""
    costs, found = published_costs(), []
    for path in sorted(Path(folder).rglob("agent.th")):
        name = path.parents[1].name
        match = FOLDER.match(name)
        if match and match["setting"] == setting:
            found.append(Released(name, match["method"], setting, int(match["seed"]), path, costs.get(name)))
    return sorted(found, key=lambda r: (r.published is None, r.published, r.name))


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class AgentNetwork:
    """The shared network of the agents."""

    def __init__(self, path):
        import torch
        state = torch.load(path, map_location="cpu", weights_only=True)
        w = {k: v.numpy().astype(np.float32) for k, v in state.items()}
        self.w1, self.b1, self.w2, self.b2 = w["fc1.weight"], w["fc1.bias"], w["fc2.weight"], w["fc2.bias"]
        self.wi, self.wh, self.bi, self.bh = (w[f"rnn.{k}"] for k in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"))
        self.inputs, self.hidden, self.actions = self.w1.shape[1], self.w1.shape[0], self.w2.shape[0]

    def __call__(self, x, h):
        """Values of the actions and the new hidden state for rows of inputs."""
        z = np.maximum(x @ self.w1.T + self.b1, 0.0)
        ri, zi, ni = np.split(z @ self.wi.T + self.bi, 3, axis=1)
        rh, zh, nh = np.split(h @ self.wh.T + self.bh, 3, axis=1)
        reset, update = _sigmoid(ri + rh), _sigmoid(zi + zh)
        new = np.tanh(ni + reset * nh)
        h = (1.0 - update) * new + update * h
        return h @ self.w2.T + self.b2, h


class Teacher:
    """A released network with the memory of the running episodes."""

    def __init__(self, network: AgentNetwork, n: int, horizon: int):
        self.network, self.n, self.horizon = network, n, horizon

    def start(self, episodes: int) -> None:
        self.h = np.zeros((episodes * self.n, self.network.hidden), dtype=np.float32)
        self.last = np.zeros((episodes, self.n, self.network.actions), dtype=np.float32)
        self.number = np.broadcast_to(np.eye(self.n, dtype=np.float32), (episodes, self.n, self.n))

    def values(self, belief: np.ndarray, t: int) -> np.ndarray:
        """Values of the actions ``(E, n, actions)`` for beliefs ``(E, n, S)``; call once per step."""
        time = np.full((*belief.shape[:2], 1), t / self.horizon, dtype=np.float32)
        x = np.concatenate([belief.astype(np.float32), time, self.last, self.number], axis=2)
        out, self.h = self.network(x.reshape(-1, x.shape[2]), self.h)
        return out.reshape(*belief.shape[:2], -1)

    def acted(self, action: np.ndarray) -> None:
        """Tell the network which actions were carried out; they are part of its next input."""
        self.last = np.eye(self.network.actions, dtype=np.float32)[action]


class FullBeliefs:
    """Damage distributions ``(E, n, S)`` of a batched environment without correlation.

    ``model`` is the deterioration model of the environment if it is not the one of the benchmark.

    The environment stores for every component the distribution after the coming transition; the present one follows
    from the stored one of the step before and the action.
    """

    def __init__(self, env: BatchEnv, model=None):
        if getattr(env, "correlated", False):
            raise ValueError("the beliefs of correlated components depend on each other")
        if model is None:
            model = owf.load_model() if env.family == "owf" else struct.load_model(False)[0]
        if not np.array_equal(model.initial, model.repaired):
            raise ValueError("a repaired component must be like a new one")
        self.env = env
        self.O = env.beliefs.tree.kernel.O[env.beliefs.kinds]             # (n, S, 2)
        self.new = model.initial[env.beliefs.kinds]

    def start(self) -> np.ndarray:
        self.now = np.broadcast_to(self.new, (self.env.episodes, *self.new.shape)).copy()
        return self.now

    def before_step(self) -> None:
        self._next = self.env.beliefs.tree.data.q[self.env.beliefs.node]

    def after_step(self, action: np.ndarray) -> np.ndarray:
        outcome = self.env.beliefs.outcome
        b = self._next
        seen = action == INSPECT
        if seen.any():
            component = np.nonzero(seen)[1]
            x = b[seen] * self.O[component, :, outcome[seen]]
            b[seen] = x / x.sum(axis=1, keepdims=True)
        b[action == REPAIR] = self.new[np.nonzero(action == REPAIR)[1]]
        self.now = b
        return b


def run_teacher(teacher: Teacher, env: BatchEnv, episodes: int, stream: str, first: int = 0):
    """Costs ``(E,)`` and mean numbers of inspections and repairs per episode in the batched environment."""
    costs, counts = [], np.zeros(2)
    block = max(1, BATCH_CELLS // env.n)
    beliefs = FullBeliefs(env)
    for start in range(first, first + episodes, block):
        size = min(block, first + episodes - start)
        env.reset(size, stream, start)
        teacher.start(size)
        b, cost = beliefs.start(), np.zeros(size)
        while not env.done:
            action = teacher.values(b, env.t).argmax(axis=2)
            beliefs.before_step()
            cost += sum(env.step(action).values())
            b = beliefs.after_step(action)
            teacher.acted(action)
            counts += (action == INSPECT).sum(), (action == REPAIR).sum()
        costs.append(cost)
    return np.concatenate(costs), counts / episodes


def run_teacher_official(teacher: Teacher, setting: str, episodes: int, stream: str, first: int = 0):
    """The same with the unmodified environment of the benchmark, one episode at a time."""
    env = OfficialEnv(setting)
    cost, counts = np.zeros(episodes), np.zeros(2)
    for e in range(episodes):
        env.reset(1, stream, first + e)
        teacher.start(1)
        while not env.done:
            seen = env.env.observations
            b = np.stack([seen[name][:-1] for name in env.agents])[None]
            action = teacher.values(b, env.t).argmax(axis=2)
            cost[e] += env.step(action)["total"][0]
            teacher.acted(action)
        counts += env.inspections, env.repairs
    return cost, counts / episodes
