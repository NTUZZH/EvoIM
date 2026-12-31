"""Adapter that runs rules on the official JAX backend of IMP-act, and comparison of single steps with it.

``OfficialRoadEnv`` has the same interface, features and dispatcher as :class:`evoim.envs.road.RoadEnv`; only the
transition of the environment is the official code. Its random numbers come from the generator of JAX, so single
episodes differ from those of ``RoadEnv``. Final numbers can be taken from here with
``evaluate(program, constants, OfficialRoadEnv(name), episodes, stream)``. The packages ``flax``, ``chex``,
``gymnax`` and ``gym`` are needed in addition to JAX.

How the published returns were computed
---------------------------------------
JAXENV is ``imp-act/imp_act/environments/jax_environment.py``, HEUR is
``imp-act-JaxMARL/evaluation/heuristic_evaluation_road_env.py``, MAINT and TRAF are ``maintenance_defaults.yaml``
and ``traffic_defaults.yaml`` in ``imp-act/imp_act/environments/presets/common``; commits a8e891a and 0c715de.

* Backend: JAX, for the heuristics (HEUR 378) and for the learned policies
  (``imp-act-JaxMARL/jaxmarl/environments/roadenv_wrapper.py`` 41), in 32-bit precision
  (``double_precision_mode: False`` in line 7 of all heuristic configuration files, read in HEUR 353).
* Return: sum of the rewards of 50 steps without discounting (HEUR 268 to 297, MAINT 1); 10,000 episodes,
  for CologneBonnDusseldorf-v1 5,000 environments with two episodes each (its configuration file, lines 3 and 4).
* Terminal term: at the last step 0, 2, 2, 7.5 and 42 million per mile weighted with the belief after the step,
  not with the hidden state (JAXENV 397 to 400 and 965 to 971, MAINT 55).
* Forced replacement: when the worst state is observed for the second time in a row (JAXENV 879 to 884 and 782 to
  791, MAINT 60). It costs 42 million per mile in every state (JAXENV 377 to 382) and nothing in the budget
  (JAXENV 804).
* Budget: renewed every 5 steps to the full amount, the rest expires (JAXENV 993 to 999, MAINT 58). The routine
  inspections of all segments to the end of the period are set aside (JAXENV 821 to 839). Requests above the
  budget are admitted in random order until the first one that does not fit (JAXENV 844 to 859). The remaining
  budget is reduced by the true replacement cost, 35 or 42 million per mile (JAXENV 869 to 871, MAINT 51).
* Routine inspection: action 0 costs 3,000 per mile and gives an observation; repairs include one (MAINT 11 to 40
  and 47).
* Initial state: drawn from the distribution in line 2 of the preset; the first observation has the accuracy of a
  routine inspection (JAXENV 1039 to 1051). The initial belief is the distribution itself, the first observation
  does not enter it (JAXENV 1054).
* Deterioration: the age of a segment grows by one per step and returns to 0 only with a replacement (JAXENV 727
  to 734).
* Traffic: at most 5 iterations with weight 0.5 (TRAF 4 to 9), 15 with weight 0.1 in ToyExample-v2 (lines 11 to 14
  of its preset). The start volumes are those of the network without works (JAXENV 693 to 697), the total uses
  the travel times of the last iterate with the updated volumes (JAXENV 654 to 688). The increase is scaled by
  the longest work of the step (JAXENV 707 to 709 and 937); steps without works cost nothing (JAXENV 938 to 946).
  The NumPy backend starts from volumes under the works and recomputes the travel times at the end
  (``numpy_environment.py`` 459 to 471 and 503 to 511), so its travel time cost of a step differs from JAX.
* H_PS (HEUR 73 to 262): requests in order of the priority until the first one that does not fit, with the lower
  replacement rate (HEUR 141 to 143); the restriction to the top k is applied after the budget and not in the last
  step of a period (HEUR 252 to 257). The script reads the counter of worst observations of the previous step
  (HEUR 128 to 130), so it learns of a forced replacement one step late; the budget-aware VDN does the same
  (``vdn_ba_rnn_road_env.py`` 189 to 191).
"""
from __future__ import annotations

import sys

import numpy as np

from .base import INSPECT, MAJOR_REPAIR, NO_ACTION, REPAIR, REPLACE, BatchEnv
from .road import (IMP_ACT, WORST, RoadEnv, _count_steps, _next_worst, dispatch, load_network, road_features,
                   static_features)

STATE_FIELDS = ("damage_state", "observation", "belief", "worst_obs_counter", "deterioration_rate",
                "budget_remaining")
REWARD_ELEMENTS = ("maintenance_reward", "travel_time_reward", "terminal_reward")


def load_official(name: str, double: bool = False):
    """Official JAX environment of a preset. The precision is a global switch of JAX."""
    import jax

    jax.config.update("jax_enable_x64", bool(double))
    if str(IMP_ACT) not in sys.path:
        sys.path.append(str(IMP_ACT))
    from imp_act import make

    return make(f"{name}-jax")


class OfficialRoadEnv(BatchEnv):
    """Official environment behind the common interface.

    ``info`` holds the official event flags of the last step. ``info["dropped_at_random"]`` is true where the
    official code had to drop requests at random; with the dispatcher this never happens.
    """

    family = "road"
    discount = 1.0
    actions = (NO_ACTION, INSPECT, REPAIR, MAJOR_REPAIR, REPLACE)

    def __init__(self, name: str, double: bool = False, skip_unfunded: bool = False):
        import jax

        self.name = name
        self.network = net = load_network(name)
        self.official = load_official(name, double)
        self.n, self.horizon = net.n, net.horizon
        self.skip_unfunded = skip_unfunded
        self._jax = jax
        self._reset_all = jax.jit(jax.vmap(self.official.reset))
        self._step_all = jax.jit(jax.vmap(self.official.step_env))
        self._split = jax.jit(jax.vmap(lambda key: jax.random.split(key)))
        self.info: dict = {}

    @property
    def tag(self) -> str:
        return self.network.map

    def _reset(self) -> None:
        jax = self._jax
        root = jax.random.PRNGKey(int(self._key) & 0x7FFFFFFF)
        root = jax.random.fold_in(root, self._stream_id)
        numbers = np.arange(self.first, self.first + self.episodes, dtype=np.uint32)
        keys = jax.vmap(lambda j: jax.random.fold_in(root, j))(numbers)
        keys = self._split(keys)
        self._keys = keys[:, 0]
        self.state = self._reset_all(keys[:, 1])[1]
        shape = (self.episodes, self.n)
        self._since_inspection = np.zeros(shape, dtype=np.int64)
        self._since_repair = np.zeros(shape, dtype=np.int64)
        self._static = static_features(self.network, self.episodes)
        self._read_state()
        self.info = {}

    def _read_state(self) -> None:
        state = self.state
        self._obs = np.array(state.observation, dtype=np.int64)
        self._belief = np.ascontiguousarray(np.moveaxis(np.asarray(state.belief, dtype=float), -1, 0))
        self._worst_count = np.array(state.worst_obs_counter, dtype=np.int64)
        self._budget = np.array(state.budget_remaining, dtype=float)
        age = np.array(state.deterioration_rate, dtype=np.int64)
        self._pf_next = _next_worst(self.network.deterioration, self._belief,
                                    np.minimum(age, self.network.deterioration.shape[1] - 1))

    def forced_replacements(self) -> np.ndarray:
        return (self._obs == WORST) & (self._worst_count + 1 > self.network.worst_limit)

    def features(self) -> tuple[dict, dict]:
        return road_features(self.network, self._t, self._static, self._obs, self._belief, self._pf_next,
                             self._since_inspection, self._since_repair, self._budget)

    def _step(self, action, priority, dispatcher: bool = True) -> dict:
        net = self.network
        if dispatcher:
            action = dispatch(net, action, priority, self._budget, self._t, self.forced_replacements(),
                              self.skip_unfunded)
        keys = self._split(self._keys)
        self._keys = keys[:, 0]
        _, self.state, reward, _, info = self._step_all(keys[:, 1], self.state, action.astype(np.int32))
        executed = np.array(info["applied_actions"], dtype=np.int8)
        elements = {k: -np.asarray(v, dtype=float) for k, v in info["reward_elements"].items()}
        cost = np.take_along_axis(net.cost[:, 0], executed.astype(np.int64), axis=0)
        inspection = np.where(executed <= INSPECT, cost, 0.0).sum(axis=1)
        repair = np.where((executed == REPAIR) | (executed == MAJOR_REPAIR), cost, 0.0).sum(axis=1)
        replaced = (executed == REPLACE).any(axis=1)
        self._since_inspection, self._since_repair = _count_steps(executed, self._since_inspection,
                                                                  self._since_repair)
        self.info = {"executed": executed, "forced": np.asarray(info["forced_repair_flags"]),
                     "dropped_at_random": np.broadcast_to(np.asarray(info["budget_constraints_applied"]),
                                                          (self.episodes,)),
                     "reward": np.asarray(reward)}
        self._read_state()
        return {"inspection": inspection, "repair": repair,
                "replace": np.where(replaced, elements["maintenance_reward"] - inspection - repair, 0.0),
                "travel_time": elements["travel_time_reward"], "terminal": elements["terminal_reward"]}


def replay(name, data):
    """Costs, beliefs and budgets of ``RoadEnv`` for recorded states, actions and outcomes of the official code.

    ``data`` holds one row per transition: ``t``, the fields ``STATE_FIELDS`` before the step, the executed
    actions, ``next_damage_state`` and ``next_observation``. The result uses the names and signs of the
    official code.
    """
    env = RoadEnv(name)
    out = {k: np.empty(data["t"].size) for k in (*REWARD_ELEMENTS, "reward", "next_budget_remaining")}
    out["next_belief"] = np.empty(data["belief"].shape)
    out["executed"], out["forced"] = np.empty_like(data["executed"]), np.empty_like(data["forced"])
    for t in np.unique(data["t"]):
        j = data["t"] == t
        env.load_state(t, *(data[k][j] for k in STATE_FIELDS))
        parts = env.step(data["executed"][j], dispatcher=False,
                         outcomes=(data["next_damage_state"][j], data["next_observation"][j]))
        out["maintenance_reward"][j] = -(parts["inspection"] + parts["repair"] + parts["replace"])
        out["travel_time_reward"][j], out["terminal_reward"][j] = -parts["travel_time"], -parts["terminal"]
        out["reward"][j] = -sum(parts.values())
        out["next_belief"][j] = np.moveaxis(env._belief, 0, -1)
        out["next_budget_remaining"][j] = env._budget
        out["executed"][j], out["forced"][j] = env.info["executed"], env.info["forced"]
    return out
