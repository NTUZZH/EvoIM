"""Batched simulator of the road network environments of IMP-act, with the budget dispatcher.

The reference is the JAX backend of the benchmark (``imp_act/environments/jax_environment.py``), because the
published returns were computed with it. The simulator reproduces its transition model, belief update, forced
replacement, budget accounting, traffic assignment and terminal term in double precision. The random numbers
come from the shared streams of :mod:`evoim.envs.base`, so single episodes differ from those of the official
code, while their distribution is the same.

One step of the environment
---------------------------
1. A segment whose last two observations were both the worst state is replaced by the environment. This
   replacement is charged at the highest rate and does not use the budget.
2. The dispatcher funds the requests in order of priority from the remaining budget of the period. The routine
   inspections of all segments until the end of the period are reserved first (see ``dispatch``).
3. Damage states and observations are drawn, beliefs are updated, action costs are charged.
4. If there are works, the user equilibrium with reduced capacities is approximated with the method of
   successive averages of the benchmark, and the added travel time is charged.
5. At the last step the expected terminal cost under the belief is charged.

Costs are positive and undiscounted, as in the published evaluation.
"""
from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numba as nb
import numpy as np

from .base import (INSPECT, MAJOR_REPAIR, NO_ACTION, REPAIR, REPLACE, BatchEnv, Features, constant_field,
                   uniform_at)

# the environment variable EVOIM_THIRD_PARTY replaces the folder of the benchmark repositories
IMP_ACT = Path(os.environ.get("EVOIM_THIRD_PARTY") or Path(__file__).resolve().parents[2] / "third_party") / "imp-act"
MILES_PER_KILOMETER = 0.621371
STATES = 5
WORST = STATES - 1
UNREACHED = 1e300
EXACT_NODES = 32            # up to this size the all-pairs recursion of the benchmark is used, with its rounding
BUDGET_MARGIN = 1e-6        # share of the budget kept free, larger than the rounding of the 32-bit backend
CACHE_BITS = 18


# ------------------------------------------------------------------------------------------ network data
class Traffic(NamedTuple):
    """Arrays of the traffic assignment. Links are sorted by tail node, then by head node."""
    nodes: int
    head: np.ndarray            # (links,) head node
    start: np.ndarray           # (nodes + 1,) first link of each tail node
    order: np.ndarray           # (nodes,) order in which label correction visits the nodes
    segment: np.ndarray         # (links,) index of the segment
    destination: np.ndarray     # (destinations,) node
    trip_origin: np.ndarray     # (trips,) node
    trip_target: np.ndarray     # (trips,) index into destination
    trip_volume: np.ndarray
    free_time: np.ndarray       # (actions, links) travel time without traffic under each action
    congestion: np.ndarray      # (actions, links) factor of volume ** beta
    base_volume: np.ndarray     # (links,) traffic that is always present
    start_volume: np.ndarray    # (links,) first iterate of the assignment
    beta: float
    max_iterations: int
    threshold: float
    weight: float


class RoadNetwork:
    """Constant data of one preset of the benchmark, read with the loader of the benchmark."""

    def __init__(self, name: str):
        config = load_config(name)
        self.name = name
        self.map = config_file(name).parent.name
        graph = config["topology"]["graph"]
        self.n = graph.ecount()
        self.nodes = graph.vcount()
        self.edges = np.array(graph.get_edgelist(), dtype=np.int64)
        node = {v["id"]: v.index for v in graph.vs}

        self.length = np.full(self.n, np.nan)          # km
        self.capacity = np.empty(self.n)
        travel_time = np.empty(self.n)
        for (tail, head), segments in config["topology"]["segments"].items():
            if len(segments) != 1:
                raise NotImplementedError("the simulator supports networks with one segment per edge")
            segment, i = segments[0], graph.get_eid(node[tail], node[head])
            length = segment.get("segment_length")         # one segment of the map IE has the length 0
            self.length[i] = 1.0 / MILES_PER_KILOMETER if length is None else length
            self.capacity[i] = segment["capacity"]
            time = segment.get("travel_time")
            travel_time[i] = self.length[i] / segment["travel_speed"] if time is None else time
        if np.isnan(self.length).any():
            raise ValueError(f"{name}: an edge has no segment")
        self.miles = self.length * MILES_PER_KILOMETER

        model = config["maintenance"]
        self.horizon = int(model["max_timesteps"])
        self.initial = np.asarray(model["initial_damage_distribution"], dtype=float)
        self.deterioration = np.ascontiguousarray(model["deterioration"], dtype=float)     # (A, age, S, S)
        self.observation = np.asarray(model["observation"], dtype=float)                   # (A, S, O)
        rate = -np.asarray(model["reward"]["state_action_reward"], dtype=float)            # (A, S) per mile
        self.cost = rate[:, :, None] * self.length * MILES_PER_KILOMETER                   # (A, S, n)
        self.terminal = -np.asarray(model["reward"]["terminal_state_reward"], dtype=float)
        self.duration = np.asarray(model["action_duration_factors"], dtype=float)
        self.constrained = bool(model["enforce_budget_constraint"])
        self.budget = float(model["budget_amount"])
        self.interval = int(model["budget_renewal_interval"])
        self.worst_limit = (int(model["forced_replace_worst_observation_count"])
                            if model["enforce_forced_repair_constraint"] else np.iinfo(np.int32).max)
        if self.deterioration.ndim != 4 or self.deterioration.shape[1] < self.horizon:
            raise NotImplementedError("the simulator expects age-dependent deterioration matrices")
        if model["reward"]["inspection_campaign_reward"] != 0:
            raise NotImplementedError("campaign rewards are not used by the benchmark")

        # highest cost of each action over the damage states, beyond the routine inspection
        self.extra = self.cost.max(axis=1) - self.cost[NO_ACTION, 0]                       # (A, n)
        self.routine = float(self.cost[NO_ACTION, 0].sum())

        traffic = config["traffic"]
        self.simulate_traffic = bool(traffic["simulate_traffic"])
        self.travel_time_factor = -float(traffic.get("travel_time_reward_factor", 0.0))
        self._prepare_traffic(traffic, node, travel_time)

    def _prepare_traffic(self, config, node, travel_time) -> None:
        order = np.lexsort((self.edges[:, 1], self.edges[:, 0]))
        tail, head = self.edges[order, 0], self.edges[order, 1]
        trips = config["trips"]
        origin = np.array([node[v] for v in trips["origin"]], dtype=np.int64)
        target = np.array([node[v] for v in trips["destination"]], dtype=np.int64)
        destination, trip_target = np.unique(target, return_inverse=True)
        assignment = config["traffic_assignment"]
        if assignment["reuse_initial_volumes"]:
            raise NotImplementedError("reuse_initial_volumes is not used by the benchmark")

        free = np.asarray(config["base_travel_time_factors"], dtype=float)[:, None] * travel_time[order]
        capacity = np.asarray(config["capacity_factors"], dtype=float)[:, None] * self.capacity[order]
        beta = float(config["bpr_beta"])
        net = Traffic(
            nodes=self.nodes, head=head, start=np.searchsorted(tail, np.arange(self.nodes + 1)),
            order=np.arange(self.nodes), segment=order.astype(np.int64), destination=destination,
            trip_origin=origin, trip_target=trip_target.astype(np.int64),
            # the benchmark stores the trip volumes in 32-bit precision in both of its precision modes
            trip_volume=np.asarray(trips["volume"], dtype=np.float32).astype(float),
            free_time=free, congestion=free * float(config["bpr_alpha"]) / capacity ** beta,
            base_volume=self.capacity[order] * float(config["base_traffic_factor"]),
            start_volume=np.zeros(self.n), beta=beta,
            max_iterations=int(assignment["initial_max_iterations"]),
            threshold=float(assignment["convergence_threshold"]), weight=float(assignment["update_weight"]))

        # visiting the nodes by distance to a node at the edge of the network saves about 40% of the corrections
        distance = np.empty((self.nodes, self.nodes))
        _all_pairs(net, net.free_time[0], distance)
        if distance[origin, target].max() >= UNREACHED:
            raise ValueError(f"{self.name}: a trip has no path")
        remote = np.unravel_index(distance.argmax(), distance.shape)[0]
        net = net._replace(order=np.argsort(distance[:, remote], kind="stable"))

        no_works = np.zeros(self.n, dtype=np.int8)
        net = net._replace(start_volume=_first_assignment(net))
        self.base_travel_time, volume = _assign(net, no_works)
        self.traffic = net._replace(max_iterations=int(assignment["max_iterations"]))
        self.initial_volume = np.empty(self.n)
        self.initial_volume[order] = volume

    def reserve(self, t: int) -> float:
        """Routine inspections of all segments from step ``t`` to the end of the budget period."""
        return self.routine * self.steps_until_renewal(t)

    def steps_until_renewal(self, t: int) -> int:
        return self.interval - t % self.interval


def config_file(name: str) -> Path:
    files = sorted((IMP_ACT / "imp_act" / "environments" / "presets").glob(f"*/{name}.yaml"))
    if len(files) != 1:
        raise ValueError(f"unknown road network setting {name!r}")
    return files[0]


def load_config(name: str) -> dict:
    """Configuration of a preset, read with the loader of the benchmark."""
    path = str(IMP_ACT)
    if path not in sys.path:
        sys.path.append(path)
    from imp_act.environments.environment_loader import EnvironmentLoader
    return EnvironmentLoader(str(config_file(name))).config


@lru_cache(maxsize=None)
def load_network(name: str) -> RoadNetwork:
    return RoadNetwork(name)


def list_settings() -> list[str]:
    """Names of all presets of the benchmark."""
    root = IMP_ACT / "imp_act" / "environments" / "presets"
    return sorted(p.stem for p in root.glob("*/*.yaml") if p.parent.name != "common")


# ------------------------------------------------------------------------------------------ traffic assignment
@nb.njit(cache=True)
def _all_pairs(net, weight, pairs):
    """Travel times between all pairs of nodes, with the order of operations of the benchmark."""
    n = net.nodes
    for i in range(n):
        for j in range(n):
            pairs[i, j] = UNREACHED
        pairs[i, i] = 0.0
        for a in range(net.start[i], net.start[i + 1]):
            pairs[i, net.head[a]] = weight[a]
    for k in range(n):
        for i in range(n):
            left = pairs[i, k]
            if left < UNREACHED:
                for j in range(n):
                    x, y = left + pairs[k, j], pairs[i, j]
                    pairs[i, j] = x if x < y else y


@nb.njit(cache=True)
def _to_destinations(net, weight, dist, dirty, fresh):
    """Travel times from all nodes to the destinations: label correction for all destinations at once.

    The nodes are visited in alternating direction until no label changes.
    """
    n, targets = net.nodes, net.destination.size
    for i in range(n):
        dirty[i], fresh[i] = True, False
        for d in range(targets):
            dist[i, d] = UNREACHED
    for d in range(targets):
        dist[net.destination[d], d] = 0.0
    changed = forward = True
    while changed:
        changed = False
        for q in range(n):
            u = net.order[q if forward else n - 1 - q]
            improved = 0
            for a in range(net.start[u], net.start[u + 1]):
                v = net.head[a]
                if dirty[v] or fresh[v]:
                    w = weight[a]
                    for d in range(targets):
                        x, y = w + dist[v, d], dist[u, d]
                        improved += x < y
                        dist[u, d] = x if x < y else y
            if improved:
                fresh[u] = changed = True
        for u in range(n):
            dirty[u], fresh[u] = fresh[u], False
        forward = not forward


@nb.njit(cache=True)
def _load_trips(net, weight, dist, best, link, jump, volume):
    """All-or-nothing assignment: every trip follows its fastest path. Ties go to the lower node index.

    ``link`` is the best link from node ``u`` towards destination ``d`` and ``jump`` the flat position of the
    pair (next node, ``d``), so a path is followed with one memory access per link.
    """
    n, targets = net.nodes, net.destination.size
    for u in range(n):
        for d in range(targets):
            best[u, d] = 2 * UNREACHED
            link[u, d] = jump[u, d] = 0
        for a in range(net.start[u], net.start[u + 1]):
            v, w = net.head[a], weight[a]
            if v == u:                             # a loop is never part of a path, even without travel time
                continue
            row = v * targets
            for d in range(targets):
                x, y = w + dist[v, d], best[u, d]
                better = x < y
                link[u, d] = a if better else link[u, d]
                jump[u, d] = row + d if better else jump[u, d]
                best[u, d] = x if better else y
    for a in range(volume.size):
        volume[a] = net.base_volume[a]
    links, jumps = link.reshape(-1), jump.reshape(-1)
    for j in range(net.trip_origin.size):
        d, trip = net.trip_target[j], net.trip_volume[j]
        position, end = net.trip_origin[j] * targets + d, net.destination[d] * targets + d
        while True:
            volume[links[position]] += trip
            position = jumps[position]
            if position == end:
                break


class _Buffers(NamedTuple):
    pairs: np.ndarray
    dist: np.ndarray
    best: np.ndarray
    link: np.ndarray
    jump: np.ndarray
    dirty: np.ndarray
    fresh: np.ndarray
    free: np.ndarray
    congestion: np.ndarray
    weight: np.ndarray
    volume: np.ndarray
    target: np.ndarray


@nb.njit(cache=True)
def _buffers(net):
    n, targets, links = net.nodes, net.destination.size, net.head.size
    return _Buffers(np.empty((n, n)), np.empty((n, targets)), np.empty((n, targets)),
                    np.empty((n, targets), np.int64), np.empty((n, targets), np.int64), np.empty(n, np.bool_),
                    np.empty(n, np.bool_), np.empty(links), np.empty(links), np.empty(links), np.empty(links),
                    np.empty(links))


@nb.njit(cache=True)
def _fastest_paths(net, buf):
    """Assign the trips to the fastest paths under ``buf.weight``; result in ``buf.target``."""
    if net.nodes <= EXACT_NODES:
        _all_pairs(net, buf.weight, buf.pairs)
        for u in range(net.nodes):
            for d in range(net.destination.size):
                buf.dist[u, d] = buf.pairs[u, net.destination[d]]
    else:
        _to_destinations(net, buf.weight, buf.dist, buf.dirty, buf.fresh)
    _load_trips(net, buf.weight, buf.dist, buf.best, buf.link, buf.jump, buf.target)


@nb.njit(cache=True)
def _travel_times(net, buf, volume):
    for a in range(volume.size):
        v = volume[a]
        power = (v * v) * (v * v) if net.beta == 4.0 else v ** net.beta
        buf.weight[a] = buf.free[a] + buf.congestion[a] * power


@nb.njit(cache=True)
def _solve(net, works, buf):
    """Method of successive averages. Returns the total travel time; the volumes are in ``buf.volume``."""
    links = net.head.size
    for a in range(links):
        code = works[net.segment[a]]
        buf.free[a], buf.congestion[a] = net.free_time[code, a], net.congestion[code, a]
        buf.volume[a] = net.start_volume[a]
    change, iteration = np.inf, 0
    while change > net.threshold and iteration < net.max_iterations:
        _travel_times(net, buf, buf.volume)
        _fastest_paths(net, buf)
        change = 0.0
        for a in range(links):
            change = max(change, abs(buf.volume[a] - buf.target[a]))
            buf.volume[a] = net.weight * buf.target[a] + (1 - net.weight) * buf.volume[a]
        iteration += 1
    total = 0.0                                    # travel times of the last iterate times updated volumes
    for a in range(links):
        total += buf.weight[a] * buf.volume[a]
    return total


@nb.njit(cache=True)
def _first_assignment(net):
    """Volumes after one all-or-nothing assignment on the network without works."""
    buf = _buffers(net)
    buf.free[:], buf.congestion[:] = net.free_time[0], net.congestion[0]
    _travel_times(net, buf, net.base_volume)
    _fastest_paths(net, buf)
    return buf.target.copy()


@nb.njit(cache=True)
def _assign(net, works):
    buf = _buffers(net)
    total = _solve(net, works, buf)
    return total, buf.volume.copy()


@nb.njit(cache=True)
def _worst_case_times(net, works, codes, keys, values, out):
    """Total travel time under the works of each episode; NaN where there are no works.

    The result depends only on the vector of works, so it is kept in a table with two 64-bit hashes as key.
    Returns the number of assignments that were solved and the number that were found in the table.
    """
    episodes, n = works.shape
    mask = np.uint64(keys.shape[0] - 1)
    buf = _buffers(net)
    solved = found = 0
    for e in range(episodes):
        h0, h1 = np.uint64(0), np.uint64(0)
        any_work = False
        for i in range(n):
            a = works[e, i]
            if a >= REPAIR:
                any_work = True
                h0 ^= codes[a, i, 0]
                h1 ^= codes[a, i, 1]
        if not any_work:
            out[e] = np.nan
            continue
        slot = np.int64(h0 & mask)
        if keys[slot, 0] == h0 and keys[slot, 1] == h1:
            out[e] = values[slot]
            found += 1
            continue
        out[e] = _solve(net, works[e], buf)
        keys[slot, 0], keys[slot, 1], values[slot] = h0, h1, out[e]
        solved += 1
    return solved, found


# ------------------------------------------------------------------------------------------ dispatcher
@nb.njit(cache=True)
def _dispatch(action, priority, forced, extra, free_budget, skip):
    episodes, n = action.shape
    funded = np.empty((episodes, n), np.int8)
    rank, index = np.empty(n), np.empty(n, np.int64)
    for e in range(episodes):
        total, m = 0.0, 0
        for i in range(n):
            a = action[e, i]
            funded[e, i] = NO_ACTION if forced[e, i] else a
            if a == NO_ACTION or forced[e, i]:
                continue
            total += extra[a, i]
            p = priority[e, i]
            rank[m] = np.inf if np.isnan(p) else -p
            index[m] = i
            m += 1
        if total <= free_budget[e]:
            continue
        spent, open_ = 0.0, True
        for j in np.argsort(rank[:m], kind="mergesort"):
            i = index[j]
            cost = extra[action[e, i], i]
            if open_ and spent + cost <= free_budget[e]:
                spent += cost
            else:
                funded[e, i] = NO_ACTION
                open_ = skip
    return funded


def dispatch(network: RoadNetwork, action, priority, budget_remaining, t: int, forced,
             skip: bool = False, margin: float = BUDGET_MARGIN) -> np.ndarray:
    """Fund the requests of each episode in order of priority and return the actions to execute.

    The amount available at step ``t`` is ``budget_remaining`` minus the routine inspections of all segments
    from this step to the end of the budget period. Requests are funded from the highest priority downwards
    until the first one that does not fit; it and all later ones become "no action". This is the budget-aware
    action selection of the benchmark. With ``skip=True`` the dispatcher passes over a request that does not
    fit and continues with the next one. Equal priorities are served in the order of the segment index, NaN
    comes last.

    Only observable quantities enter: the remaining budget and the replacements that the environment forces
    after two consecutive observations of the worst state (their requests are cleared and cost nothing). The
    cost of a requested replacement depends on the hidden damage state (35 or 42 million per mile). The
    selection of the benchmark assumes the lower rate, so it can exceed the budget, and the environment then
    drops actions at random. Here the higher rate is reserved, so a funded set is always feasible; the
    environment charges the true cost and the difference stays in the budget. ``margin`` is a share of the
    budget kept free against rounding in the 32-bit official code.
    """
    if not network.constrained:
        return np.where(forced, np.int8(NO_ACTION), action).astype(np.int8)
    if priority is None:
        priority = np.zeros(action.shape)
    priority = np.ascontiguousarray(np.broadcast_to(np.asarray(priority, dtype=float), action.shape))
    free = np.asarray(budget_remaining, dtype=float).reshape(-1) - network.reserve(t) - margin * network.budget
    return _dispatch(np.ascontiguousarray(action), priority, forced, network.extra, free, skip)


@nb.njit(cache=True)
def _drop_at_random(action, forced, state, cost, free_budget, key, stream, first, offset):
    """Selection of the official environment when the requested actions exceed the budget.

    ``action`` is changed in place. The true cost of each action counts, forced replacements are free and
    release their routine inspection. Returns a flag per episode.
    """
    episodes, n = action.shape
    dropped = np.zeros(episodes, np.bool_)
    extra, rank = np.empty(n), np.empty(n)
    for e in range(episodes):
        total = 0.0
        for i in range(n):
            routine = cost[NO_ACTION, state[e, i], i]
            extra[i] = -routine if forced[e, i] else cost[action[e, i], state[e, i], i] - routine
            total += extra[i]
        if total <= free_budget[e]:
            continue
        dropped[e] = True
        for i in range(n):
            rank[i] = -np.inf if forced[e, i] else uniform_at(key, stream, first + e, offset + i)
        spent = 0.0
        for i in np.argsort(rank, kind="mergesort"):
            spent += extra[i]
            if spent > free_budget[e]:
                action[e, i] = NO_ACTION
    return dropped


# ------------------------------------------------------------------------------------------ deterioration
@nb.njit(cache=True)
def _pick(p, u):
    """Index of the category that contains ``u``."""
    total = 0.0
    for s in range(p.size - 1):
        total += p[s]
        if u < total:
            return s
    last = p.size - 1
    while last > 0 and p[last] == 0.0:             # rounding of the cumulative sum
        last -= 1
    return last


@nb.njit(cache=True)
def _draw_initial(initial, observation, state, obs, key, stream, first):
    episodes, n = state.shape
    for e in range(episodes):
        for i in range(n):
            state[e, i] = _pick(initial, uniform_at(key, stream, first + e, i))
            obs[e, i] = _pick(observation[NO_ACTION, state[e, i]], uniform_at(key, stream, first + e, n + i))


@nb.njit(cache=True)
def _draw_step(deterioration, observation, action, state, age, new_state, new_obs, key, stream, first, offset):
    episodes, n = state.shape
    for e in range(episodes):
        for i in range(n):
            a = action[e, i]
            s = _pick(deterioration[a, age[e, i], state[e, i]], uniform_at(key, stream, first + e, offset + i))
            new_state[e, i] = s
            new_obs[e, i] = _pick(observation[a, s], uniform_at(key, stream, first + e, offset + n + i))


@nb.njit(cache=True)
def _update_belief(deterioration, observation, action, age, obs, old, new, pf_next, max_age):
    """Bayes update for the executed actions and the new observations; ``age`` is advanced in place."""
    _, episodes, n = old.shape
    prior = np.empty(STATES)
    for e in range(episodes):
        for i in range(n):
            a, o, r = action[e, i], obs[e, i], age[e, i]
            total = 0.0
            for s in range(STATES):
                x = 0.0
                for q in range(STATES):
                    x += deterioration[a, r, q, s] * old[q, e, i]
                prior[s] = x * observation[a, s, o]
                total += prior[s]
            r = 0 if a == REPLACE else min(r + 1, max_age)
            age[e, i] = r
            worst = 0.0
            for s in range(STATES):
                p = prior[s] / total
                new[s, e, i] = p
                worst += p * deterioration[NO_ACTION, r, s, WORST]
            pf_next[e, i] = worst


@nb.njit(cache=True)
def _next_worst(deterioration, belief, age):
    """Probability of the worst state after one more step without action."""
    _, episodes, n = belief.shape
    out = np.zeros((episodes, n))
    for s in range(STATES):
        for e in range(episodes):
            for i in range(n):
                out[e, i] += belief[s, e, i] * deterioration[NO_ACTION, age[e, i], s, WORST]
    return out


@nb.njit(cache=True)
def _charge(cost, action, forced, state, inspection, repair, replace, spending, longest, duration):
    """Action costs per episode, spending that counts against the budget, longest work."""
    episodes, n = action.shape
    for e in range(episodes):
        c = np.zeros(3)
        free_of_charge = 0.0
        d = 0.0
        for i in range(n):
            a = action[e, i]
            if forced[e, i]:
                x = cost[REPLACE, WORST, i]
                free_of_charge += x
            else:
                x = cost[a, state[e, i], i]
            c[0 if a <= INSPECT else (1 if a <= MAJOR_REPAIR else 2)] += x
            d = max(d, duration[a])
        inspection[e], repair[e], replace[e] = c
        spending[e] = c.sum() - free_of_charge
        longest[e] = d


@nb.njit(cache=True)
def _count_steps(action, since_inspection, since_repair):
    inspected, repaired = np.empty_like(since_inspection), np.empty_like(since_repair)
    for e in range(action.shape[0]):
        for i in range(action.shape[1]):
            a = action[e, i]
            inspected[e, i] = 0 if a == INSPECT else since_inspection[e, i] + 1
            repaired[e, i] = 0 if a >= REPAIR else since_repair[e, i] + 1
    return inspected, repaired


# ------------------------------------------------------------------------------------------ environment
class RoadEnv(BatchEnv):
    """Road network of IMP-act with the interface of :class:`evoim.envs.base.BatchEnv`.

    Actions: 0 routine inspection (always carried out), 1 high-fidelity inspection, 2 minor repair, 3 major
    repair, 4 replacement. All budget levels of one map share their random numbers.

    ``info`` describes the last step: ``executed`` actions, ``forced`` replacements, ``dropped_at_random`` (the
    environment had to select among the requests; None without a budget) and ``spending``, the amount charged to
    the budget. ``assignments_solved`` and ``assignments_found`` count the traffic assignments that were computed
    or read from the table of earlier results.
    """

    family = "road"
    discount = 1.0
    actions = (NO_ACTION, INSPECT, REPAIR, MAJOR_REPAIR, REPLACE)

    def __init__(self, name: str, skip_unfunded: bool = False):
        self.name = name
        self.network = net = load_network(name)
        self.n, self.horizon = net.n, net.horizon
        self.skip_unfunded = skip_unfunded
        words = np.random.default_rng(20261224).integers(0, 1 << 63, size=(REPLACE + 1, self.n, 2), dtype=np.int64)
        self._codes = words.astype(np.uint64)
        self._table_keys = np.zeros((1 << CACHE_BITS, 2), dtype=np.uint64)
        self._table_values = np.zeros(1 << CACHE_BITS)
        self.assignments_solved = self.assignments_found = 0
        self.info: dict = {}

    @property
    def tag(self) -> str:
        return self.network.map

    # ---------------------------------------------------------------- state
    def _reset(self) -> None:
        net, shape = self.network, (self.episodes, self.n)
        self._state, self._obs = np.empty(shape, dtype=np.int64), np.empty(shape, dtype=np.int64)
        _draw_initial(net.initial, net.observation, self._state, self._obs, self._key, self._stream_id, self.first)
        self._belief = np.empty((STATES, *shape))
        self._belief[:] = net.initial[:, None, None]        # the first observation does not enter the belief
        self._age = np.zeros(shape, dtype=np.int64)
        self._worst_count = np.zeros(shape, dtype=np.int64)
        self._since_inspection = np.zeros(shape, dtype=np.int64)
        self._since_repair = np.zeros(shape, dtype=np.int64)
        self._budget = np.full(self.episodes, net.budget)
        self._pf_next = _next_worst(net.deterioration, self._belief, self._age)
        self._static = static_features(net, self.episodes)
        self.info = {}

    def load_state(self, t: int, damage_state, observation, belief, worst_count, age, budget) -> None:
        """Continue from given states, one per episode (used to compare single steps with the official code).

        ``belief`` has shape ``(E, n, 5)``. ``worst_count`` is the counter stored by the official code after
        the previous step. The step counters of the features restart at 0.
        """
        net = self.network
        damage_state = np.array(damage_state, dtype=np.int64)
        self.reset(damage_state.shape[0], "search")
        self._t = int(t)
        self._state, self._obs = damage_state, np.array(observation, dtype=np.int64)
        self._belief = np.ascontiguousarray(np.moveaxis(np.asarray(belief, dtype=float), -1, 0))
        self._worst_count, self._age = np.array(worst_count, dtype=np.int64), np.array(age, dtype=np.int64)
        self._budget = np.array(budget, dtype=float)
        self._pf_next = _next_worst(net.deterioration, self._belief, self._age)

    def forced_replacements(self) -> np.ndarray:
        """Segments that the environment replaces in this step, whatever is requested. Observable."""
        return (self._obs == WORST) & (self._worst_count + 1 > self.network.worst_limit)

    # ---------------------------------------------------------------- features
    def features(self) -> tuple[dict, dict]:
        return road_features(self.network, self._t, self._static, self._obs, self._belief, self._pf_next,
                             self._since_inspection, self._since_repair, self._budget)

    # ---------------------------------------------------------------- step
    def _step(self, action, priority, dispatcher: bool = True, outcomes=None) -> dict:
        """Advance one step.

        ``dispatcher=False`` passes the requests to the budget rule of the official environment, which drops
        actions at random when they exceed the budget. ``outcomes`` fixes the new damage states and
        observations instead of drawing them.
        """
        net, t = self.network, self._t
        forced = self.forced_replacements()
        if dispatcher:
            action = dispatch(net, action, priority, self._budget, t, forced, self.skip_unfunded)
        else:
            action = action.copy()
        action[forced] = REPLACE
        block = 2 * self.n
        dropped = None
        if net.constrained:
            dropped = _drop_at_random(action, forced, self._state, net.cost, self._budget - net.reserve(t),
                                      self._key, self._stream_id, self.first,
                                      (self.horizon + 1) * block + t * self.n)
        if outcomes is None:
            new_state, new_obs = np.empty_like(self._state), np.empty_like(self._obs)
            _draw_step(net.deterioration, net.observation, action, self._state, self._age, new_state, new_obs,
                       self._key, self._stream_id, self.first, (t + 1) * block)
        else:
            new_state, new_obs = (np.array(x, dtype=np.int64) for x in outcomes)

        parts = {k: np.empty(self.episodes) for k in ("inspection", "repair", "replace")}
        spending, longest = np.empty(self.episodes), np.empty(self.episodes)
        _charge(net.cost, action, forced, self._state, *parts.values(), spending, longest, net.duration)
        parts["travel_time"] = self._delay_cost(action, longest)

        self._worst_count = np.where(self._obs == WORST, self._worst_count + 1, 0)
        belief, pf_next = np.empty_like(self._belief), np.empty_like(self._pf_next)
        _update_belief(net.deterioration, net.observation, action, self._age, new_obs, self._belief, belief,
                       pf_next, net.deterioration.shape[1] - 1)
        self._since_inspection, self._since_repair = _count_steps(action, self._since_inspection,
                                                                  self._since_repair)
        self._state, self._obs, self._belief, self._pf_next = new_state, new_obs, belief, pf_next
        self._budget = self._budget - spending
        if (t + 1) % net.interval == 0:
            self._budget = np.full(self.episodes, net.budget)
        parts["terminal"] = (np.einsum("s,sei,i->e", net.terminal, belief, net.miles)
                             if t + 1 >= self.horizon else np.zeros(self.episodes))
        self.info.update(executed=action, forced=forced, dropped_at_random=dropped, spending=spending)
        return parts

    def _delay_cost(self, action, longest) -> np.ndarray:
        """Cost of the added travel time. The delay of the worst case is scaled by the longest work."""
        net = self.network
        if not net.simulate_traffic:
            return np.zeros(self.episodes)
        worst = np.empty(action.shape[0])
        solved, found = _worst_case_times(net.traffic, action, self._codes, self._table_keys,
                                          self._table_values, worst)
        self.assignments_solved += solved
        self.assignments_found += found
        total = (1 - longest) * net.base_travel_time + longest * worst
        return np.where(longest > 0, net.travel_time_factor * (total - net.base_travel_time), 0.0)

    def works_delay_cost(self, action) -> np.ndarray:
        """Travel time cost of given sets of works, shape ``(sets, n)`` to ``(sets,)``."""
        action = np.ascontiguousarray(np.atleast_2d(action), dtype=np.int8)
        return self._delay_cost(action, self.network.duration[action].max(axis=1))


# ------------------------------------------------------------------------------------------ features
def static_features(network: RoadNetwork, episodes: int) -> dict:
    """Fields of ``assets`` that do not change during an episode."""
    fields = {"length": network.length, "traffic": network.initial_volume, "capacity": network.capacity,
              "cost_inspect": network.cost[INSPECT, 0], "cost_repair": network.cost[REPAIR, 0],
              "cost_major_repair": network.cost[MAJOR_REPAIR, 0], "cost_replace": network.cost[REPLACE, WORST]}
    return {name: constant_field(values, episodes, network.n) for name, values in fields.items()}


def road_features(network: RoadNetwork, t: int, static: dict, obs, belief, pf_next, since_inspection,
                  since_repair, budget) -> tuple[dict, dict]:
    """Observable quantities of the road networks.

    ``obs`` is the last observation (0 very good to 4 poor), ``p_state0`` to ``p_state4`` the belief, ``pf``
    the belief of the worst state, ``length`` is in km. ``cost_*`` are the full costs of an action on a
    segment, for a replacement the highest possible one. ``budget_remaining`` is the amount that the official
    environment reports; it still contains the routine inspections of the rest of the period. It is absent,
    like ``steps_until_renewal``, in settings without a budget.
    """
    for x in (obs, belief, pf_next, since_inspection, since_repair):
        x.flags.writeable = False
    assets = Features(
        {"obs": obs, **{f"p_state{s}": belief[s] for s in range(STATES)}, "pf": belief[WORST],
         "pf_next": pf_next, "steps_since_inspection": since_inspection, "steps_since_repair": since_repair,
         **static},
        {"cond_mean": lambda: np.tensordot(np.arange(STATES) / WORST, belief, axes=1)})
    system = {"n": network.n, "horizon": network.horizon, "steps_left": network.horizon - t, "discount": 1.0,
              "campaign_cost": False}
    if network.constrained:
        system["budget_remaining"] = np.array(budget, dtype=float).reshape(-1, 1)
        system["steps_until_renewal"] = network.steps_until_renewal(t)
    return assets, system
