"""Behavior statistics of a rule and the plain-text report for the author of the next rule.

``Recorder`` observes a simulation and keeps every statistic per episode, so batches can be joined.
``build_report`` writes the text of the report. Each group of lines has a switch in
``FeedbackGroups`` for the ablation study.

Tail procedure
--------------
1. The tail set holds the ``ceil(0.05 E)`` episodes with the highest cost (ties: lower episode number).
2. Every situation of ``SITUATIONS`` is a yes/no indicator per episode.
3. For each situation the frequency in the tail set, ``p_tail``, is compared with the frequency in all
   episodes, ``p_all``. A situation qualifies when ``p_tail - p_all >= 0.10`` and the difference is at
   least two standard errors, ``sqrt(p_all (1 - p_all) / tail size)``.
4. The qualifying situation with the largest difference is reported first. The second one is the next
   qualifying situation that does not describe nearly the same episodes (Jaccard overlap with the first
   below 0.8 over all episodes).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

import numpy as np

from evoim.envs.base import DETECTION, INSPECT, MAJOR_REPAIR, REPAIR, REPLACE

TAIL_SHARE = 0.05
TAIL_MIN_EXCESS = 0.10
TAIL_MIN_Z = 2.0
TAIL_MAX_OVERLAP = 0.8
LATE_DETECTION, LATE_REPAIR = 5, 4           # steps before the end of the horizon
HIGH_SHARE = 0.10                            # "high" counts: reached by at most this share of the episodes

ACTION_LABELS = {INSPECT: "inspections", REPAIR: "repairs", MAJOR_REPAIR: "major repairs",
                 REPLACE: "replacements"}
SHORT_LABELS = {INSPECT: "inspect", REPAIR: "repair", MAJOR_REPAIR: "major repair", REPLACE: "replace"}
ACTION_PARTS = {INSPECT: "inspection", REPAIR: "repair", MAJOR_REPAIR: "repair", REPLACE: "replace"}     # cost part
PRICE_FIELDS = {INSPECT: "cost_inspect", REPAIR: "cost_repair", MAJOR_REPAIR: "cost_major_repair",
                REPLACE: "cost_replace"}

SITUATIONS = {
    "detection_ignored": "a detection that is not followed by a repair in the next step",
    "late_detection_open": f"a detection in the last {LATE_DETECTION} steps without a later repair",
    "late_repair": f"a repair in the last {LATE_REPAIR} steps",
    "repair_without_detection": "a repair of a component without a detection since its last repair",
    "component_repaired_twice": "the same component repaired twice or more",
    "several_repairs_in_step": "two or more components repaired in the same step",
    "several_detections_in_step": "detections on two or more components in the same step",
    "consecutive_detections": "detections on one component in two consecutive steps",
    "no_early_inspection": "no inspection in the first third of the horizon",
    "no_repair": "no repair in the whole episode",
    "requests_not_funded": "requests that the budget did not cover",
    "forced_action": "an action set by the environment, because a component stayed in the worst class too long",
    "worst_class_no_action": "a component in the worst recorded class that receives no action",
}
WORST_OBSERVATION, POOR_RATING = 4, 4        # road segments: last class; bridges: ratings 0 to 4 are "poor"


# ------------------------------------------------------------------------------------------ statistics
@dataclass
class Behavior:
    """Statistics of one simulation, one row per episode."""

    n: int
    horizon: int
    codes: tuple                             # action codes of the environment, without "no action"
    cost: np.ndarray                         # (E,)
    parts: dict                              # name -> (E,)
    counts: np.ndarray                       # (E, 3, len(codes)): actions per third of the horizon
    active_steps: np.ndarray                 # (E,)
    repairs_after_detection: np.ndarray      # (E,)
    detections: np.ndarray | None            # (E,)
    peak_pf_sys: np.ndarray | None           # (E,)
    unfunded: np.ndarray | None              # (E,): requests without funds; None without a budget
    forced: np.ndarray | None                # (E,): actions set by the environment; None without a budget
    budget_use: np.ndarray | None            # (E, periods): spent share of the budget of each period
    situations: dict                         # key -> (E,) boolean
    classes: tuple = ()                      # names of the component classes; empty without classes
    class_sizes: tuple = ()                  # components per class
    class_counts: np.ndarray | None = None   # (E, classes, len(codes)): actions per class
    class_parts: dict | None = None          # name -> (E, classes): costs of the actions per class

    @property
    def episodes(self) -> int:
        return self.cost.size

    def per_component(self, code) -> float:
        """Mean number of actions of one kind per component and episode."""
        return float(self.counts[:, :, self.codes.index(code)].sum(axis=1).mean()) / self.n

    @staticmethod
    def join(items: list["Behavior"]) -> "Behavior":
        """Join the statistics of batches of episodes."""
        first = items[0]
        if len(items) == 1:
            return first
        values = {}
        for f in fields(Behavior):
            value = getattr(first, f.name)
            if f.name in ("n", "horizon", "codes", "classes", "class_sizes") or value is None:
                values[f.name] = value
            elif isinstance(value, dict):
                values[f.name] = {k: np.concatenate([getattr(b, f.name)[k] for b in items]) for k in value}
            else:
                values[f.name] = np.concatenate([getattr(b, f.name) for b in items])
        return Behavior(**values)


class Recorder:
    """Collects ``Behavior`` during a simulation of ``E`` episodes.

    An environment with a dispatcher that can change the requests describes the last step in the dictionary
    ``env.info``: ``executed`` (E, n), the actions that were carried out, and ``spending`` (E,), the amount
    charged to the budget. Without this dictionary the requests count as carried out.

    Where the environment has component classes (``BatchEnv.classes``), actions and their costs are also counted per
    class. The cost of an action is the feature ``cost_*`` of the component times the discount factor of the step. Costs
    that belong to the whole system (risk, campaign) have no class.
    """

    def __init__(self, env):
        e, n = env.episodes, env.n
        self.env = env
        self.codes = tuple(code for code in env.actions if code != 0)
        self.repair_codes = tuple(code for code in self.codes if code != INSPECT)
        self.counts = np.zeros((e, 3, len(self.codes)), dtype=np.int64)
        self.active = np.zeros(e, dtype=np.int64)
        self.after_detection = np.zeros(e, dtype=np.int64)
        self.detections = np.zeros(e, dtype=np.int64)
        self.peak = np.zeros(e)
        self.unfunded = np.zeros(e, dtype=np.int64)
        self.forced = np.zeros(e, dtype=np.int64)
        self.periods: list = []
        self.period_start = self.spent = None
        self.seen = {key: np.zeros(e, dtype=bool) for key in SITUATIONS}
        self.open_detection = np.zeros((e, n), dtype=bool)      # detection since the last repair
        self.open_late = np.zeros((e, n), dtype=bool)
        self.repaired = np.zeros((e, n), dtype=np.int64)
        self.previous = np.zeros((e, n), dtype=bool)
        self.has_outcome = self.has_pf_sys = self.has_budget = False
        self.names, self.class_counts, self.class_parts = (), None, None
        if getattr(env, "classes", None) is not None:
            self.names, index = env.classes
            self.members = [np.asarray(index) == j for j in range(len(self.names))]
            self.class_counts = np.zeros((e, len(self.names), len(self.codes)), dtype=np.int64)
            self.class_parts = {ACTION_PARTS[code]: np.zeros((e, len(self.names))) for code in self.codes}

    def before(self, assets, system):
        """Read the features that the statistics need, before the environment moves on."""
        self.steps_left = int(self.env.horizon - self.env.t)
        self.detected = None
        if "last_outcome" in assets:
            self.has_outcome = True
            self.detected = np.asarray(assets["last_outcome"]) == DETECTION
        if "pf_sys" in system:
            self.has_pf_sys = True
            self.peak = np.maximum(self.peak, np.asarray(system["pf_sys"], dtype=float).reshape(-1))
        self.left = None
        if "budget_remaining" in system:
            self.has_budget = True
            self.left = np.array(np.broadcast_to(system["budget_remaining"], (self.env.episodes, 1)))[:, 0]
            self.renewal = int(np.max(system["steps_until_renewal"])) if "steps_until_renewal" in system else 0
            if self.period_start is None:
                self.period_start, self.spent = self.left, np.zeros(self.env.episodes)
        if self.class_parts is not None:
            self.prices = [np.asarray(assets[PRICE_FIELDS[code]]) for code in self.codes]
        self.worst = None
        if "obs" in assets:
            self.worst = np.asarray(assets["obs"]) >= WORST_OBSERVATION
        elif "rating" in assets:
            self.worst = np.asarray(assets["rating"]) <= POOR_RATING

    def after(self, requested, t):
        """Update the statistics with the actions that were carried out in step ``t``."""
        env, seen = self.env, self.seen
        info = getattr(env, "info", None) or {}
        executed = np.asarray(info.get("executed", requested))
        third = min(2, 3 * t // env.horizon)
        for j, code in enumerate(self.codes):
            self.counts[:, third, j] += (executed == code).sum(axis=1)
            for m, inside in enumerate(self.members if self.names else ()):
                done = executed[:, inside] == code
                self.class_counts[:, m, j] += done.sum(axis=1)
                self.class_parts[ACTION_PARTS[code]][:, m] += \
                    env.discount ** t * (done * self.prices[j][:, inside]).sum(axis=1)
        self.active += (executed != 0).any(axis=1)
        repair = np.isin(executed, self.repair_codes)
        number = repair.sum(axis=1)
        if self.detected is not None:
            hit = self.detected
            self.detections += hit.sum(axis=1)
            self.open_detection |= hit
            if self.steps_left <= LATE_DETECTION:
                self.open_late |= hit
            self.after_detection += (repair & self.open_detection).sum(axis=1)
            seen["detection_ignored"] |= (hit & ~repair).any(axis=1)
            seen["repair_without_detection"] |= (repair & ~self.open_detection).any(axis=1)
            seen["several_detections_in_step"] |= hit.sum(axis=1) >= 2
            seen["consecutive_detections"] |= (hit & self.previous).any(axis=1)
            self.previous = hit
            self.open_detection &= ~repair
            self.open_late &= ~repair
        if self.steps_left <= LATE_REPAIR:
            seen["late_repair"] |= number > 0
        self.repaired += repair
        seen["several_repairs_in_step"] |= number >= 2
        if self.worst is not None:
            seen["worst_class_no_action"] |= (self.worst & (executed == 0)).any(axis=1)
        if self.left is not None:
            refused = ((requested != 0) & (executed == 0)).sum(axis=1)
            forced = ((executed != 0) & (executed != requested)).sum(axis=1)
            self.unfunded += refused
            self.forced += forced
            seen["requests_not_funded"] |= refused > 0
            seen["forced_action"] |= forced > 0
            if "spending" in info:
                self.spent += info["spending"]
                if self.renewal == 1 or self.steps_left == 1:
                    self.periods.append(self.spent / np.maximum(self.period_start, 1e-12))
                    self.period_start = None

    def result(self, cost, parts) -> Behavior:
        seen = self.seen
        seen["late_detection_open"] = self.open_late.any(axis=1)
        seen["component_repaired_twice"] = (self.repaired >= 2).any(axis=1)
        seen["no_repair"] = self.repaired.sum(axis=1) == 0
        if INSPECT in self.codes:
            seen["no_early_inspection"] = self.counts[:, 0, self.codes.index(INSPECT)] == 0
        return Behavior(
            n=self.env.n, horizon=self.env.horizon, codes=self.codes, cost=cost, parts=parts,
            counts=self.counts, active_steps=self.active, repairs_after_detection=self.after_detection,
            detections=self.detections if self.has_outcome else None,
            peak_pf_sys=self.peak if self.has_pf_sys else None,
            unfunded=self.unfunded if self.has_budget else None,
            forced=self.forced if self.has_budget else None,
            budget_use=np.stack(self.periods, axis=1) if self.periods else None,
            situations=seen, classes=tuple(self.names),
            class_sizes=tuple(int(inside.sum()) for inside in self.members) if self.names else (),
            class_counts=self.class_counts, class_parts=self.class_parts)


# ------------------------------------------------------------------------------------------ tail
def _at_least(values, label):
    """Indicator "at least q", with the smallest q that at most ``HIGH_SHARE`` of the episodes reach."""
    q = int(np.quantile(values, 1.0 - HIGH_SHARE, method="higher")) + 1
    return f"{q} or more {label}", values >= q


def tail_situations(b: Behavior) -> tuple[np.ndarray, list]:
    """Tail set (episode numbers) and the qualifying situations as ``(text, p_tail, p_all)``, best first."""
    size = math.ceil(TAIL_SHARE * b.episodes)
    tail = np.argsort(-b.cost, kind="stable")[:size]
    indicators = [(SITUATIONS[key], flag) for key, flag in b.situations.items()]
    repairs = b.counts[:, :, [j for j, c in enumerate(b.codes) if c != INSPECT]].sum(axis=(1, 2))
    indicators.append(_at_least(repairs, "repairs in the episode"))
    if INSPECT in b.codes:
        indicators.append(_at_least(b.counts[:, :, b.codes.index(INSPECT)].sum(axis=1),
                                    "inspections in the episode"))
    if b.detections is not None:
        indicators.append(_at_least(b.detections, "detections in the episode"))
    if b.peak_pf_sys is not None:
        level = float(np.quantile(b.peak_pf_sys, 1.0 - HIGH_SHARE))
        indicators.append((f"a system failure probability above {level:.2g} in some step", b.peak_pf_sys > level))

    found = []
    for text, flag in indicators:
        p_all, p_tail = float(flag.mean()), float(flag[tail].mean())
        error = math.sqrt(p_all * (1.0 - p_all) / size)
        if p_tail - p_all >= TAIL_MIN_EXCESS and p_tail - p_all >= TAIL_MIN_Z * error:
            found.append((p_tail - p_all, text, p_tail, p_all, flag))
    found.sort(key=lambda item: (-item[0], item[1]))
    kept = []
    for item in found:
        if all((item[4] & k[4]).sum() < TAIL_MAX_OVERLAP * (item[4] | k[4]).sum() for k in kept):
            kept.append(item)
    return tail, [(text, p_tail, p_all) for _, text, p_tail, p_all, _ in kept]


# ------------------------------------------------------------------------------------------ report
@dataclass(frozen=True)
class FeedbackGroups:
    """Switches of the report. The setting line and the cost of the rule are always written.

    A switch removes its kind of statistics from every line, also from the lines on the reference policies and on
    the tail. Without ``breakdown`` no cost part appears, without ``actions`` no number of actions, and without
    ``heuristic`` or ``learned`` no value of this policy. Otherwise an ablated statistic could be computed from
    the reference values and the gaps. The situations of the tail belong to ``tail``. Values per component class belong
    to the group of the same values without classes: costs to ``breakdown``, numbers of actions to ``actions``, and
    those of the expert heuristic also to ``heuristic``.
    """

    breakdown: bool = True
    actions: bool = True
    constraints: bool = True
    heuristic: bool = True
    learned: bool = True
    tail: bool = True


@dataclass(frozen=True)
class LearnedReference:
    """Published action statistics of learned policies: shares of all agent-steps."""

    cost: float
    inspection_share: float | None = None
    repair_share: float | None = None
    source: str = ""


def _num(x) -> str:
    x = float(x)
    if x == 0:
        return "0"
    if abs(x) >= 1e6:
        return f"{x / 1e6:.4g} million"
    return f"{x:.0f}" if abs(x) >= 1000 else f"{x:.1f}" if abs(x) >= 10 else f"{x:.2f}"


def _signed(x) -> str:
    return ("+" if x >= 0 else "-") + _num(abs(x))


def _parts(values: dict) -> str:
    return " | ".join(f"{name.replace('_', ' ')} {_num(v)}" for name, v in values.items())


def _actions(b: Behavior) -> str:
    return " | ".join(f"{ACTION_LABELS[c]} {_num(b.per_component(c))}" for c in b.codes)


def _by_class(b: Behavior, counts: bool, costs: bool) -> str:
    """Actions per component of a class, and the costs of the actions of a class, for every class."""
    out = []
    for m, name in enumerate(b.classes):
        shown = [f"{ACTION_LABELS[c]} {_num(b.class_counts[:, m, j].mean() / b.class_sizes[m])}"
                 for j, c in enumerate(b.codes)] if counts else []
        shown += [f"{part} cost {_num(v[:, m].mean())}" for part, v in b.class_parts.items()] if costs else []
        out.append(f"{name}: " + " | ".join(shown))
    return "; ".join(out)


def _error(x) -> float:
    return float(np.std(x, ddof=1) / math.sqrt(len(x))) if len(x) > 1 else float("nan")


def build_report(label: str, rule: Behavior, heuristic: Behavior | None = None,
                 learned: LearnedReference | None = None, groups: FeedbackGroups = FeedbackGroups(),
                 note: str = "") -> str:
    """Report on one rule. ``heuristic`` must hold the same episodes as ``rule``."""
    mean = float(rule.cost.mean())
    parts = {k: float(v.mean()) for k, v in rule.parts.items()}
    lines = [f"SETTING: {label}"]
    if note:
        lines.append(f"NOTE: {note}")
    line = f"COST per episode (lower is better): {_num(mean)} (standard error {_num(_error(rule.cost))})"
    if heuristic is not None and groups.heuristic:
        line += f"; expert heuristic {_num(heuristic.cost.mean())}"
    if learned is not None and groups.learned:
        line += f"; best published learned policy {_num(learned.cost)}"
    lines.append(line)

    if groups.breakdown:
        lines.append(f"BREAKDOWN: {_parts(parts)}")
        if rule.classes:
            lines.append(f"BREAKDOWN of the action costs by component class: {_by_class(rule, False, True)}")
    if groups.actions:
        lines.append(f"ACTIONS per component and episode: {_actions(rule)}")
        if rule.classes:
            lines.append(f"ACTIONS per component and episode by component class: {_by_class(rule, True, False)}")
        thirds = rule.counts.mean(axis=0) / rule.n
        names = "/".join(SHORT_LABELS[c] for c in rule.codes)
        lines.append(f"ACTIONS by third of the horizon ({names}): "
                     + " | ".join("/".join(f"{x:.2f}" for x in row) for row in thirds))
        line = f"STEPS with at least one action: {rule.active_steps.mean():.1f} of {rule.horizon}"
        repairs = sum(rule.counts[:, :, j].sum() for j, c in enumerate(rule.codes) if c != INSPECT)
        if rule.detections is not None and repairs > 0:
            line += f"; repairs that follow a detection: {100 * rule.repairs_after_detection.sum() / repairs:.0f}%"
        lines.append(line)
    if groups.constraints:
        if rule.unfunded is None:
            lines.append("BUDGET: not applicable")
        else:
            line = f"BUDGET: requests without funds {_num(rule.unfunded.mean())} per episode"
            if rule.forced.any():
                line += f"; actions set by the environment {_num(rule.forced.mean())} per episode"
            if rule.budget_use is not None:
                line += "; budget use per period " + " | ".join(
                    f"{100 * x:.0f}%" for x in rule.budget_use.mean(axis=0))
            lines.append(line)
    if groups.heuristic and heuristic is not None:
        ref = {k: float(v.mean()) for k, v in heuristic.parts.items()}
        shown = [f"{_actions(heuristic)} per component and episode"] * groups.actions + [_parts(ref)] * groups.breakdown
        if shown:
            lines.append("REFERENCE (expert heuristic): " + "; ".join(shown))
            if heuristic.classes:
                lines.append("REFERENCE (expert heuristic) by component class: "
                             + _by_class(heuristic, groups.actions, groups.breakdown))
        gaps = {k: parts.get(k, 0.0) - ref.get(k, 0.0) for k in {**parts, **ref}}
        difference = rule.cost - heuristic.cost
        line = (f"GAPS to the expert heuristic: total cost {_signed(difference.mean())} "
                f"(standard error {_num(_error(difference))})")
        if groups.breakdown:
            line += "; " + " | ".join(f"{k.replace('_', ' ')} {_signed(v)}" for k, v in gaps.items())
        lines.append(line)
    if groups.learned and groups.actions and learned is not None and learned.inspection_share is not None:
        lines.append(f"REFERENCE (best published learned policy): inspection share {learned.inspection_share:.3f} | "
                     f"repair share {learned.repair_share:.3f} of component-steps")
        own = {c: rule.per_component(c) / rule.horizon for c in rule.codes}
        own_repair = sum(v for c, v in own.items() if c != INSPECT)
        gap_i = (own.get(INSPECT, 0.0) - learned.inspection_share) * rule.horizon
        gap_r = (own_repair - learned.repair_share) * rule.horizon
        lines.append(f"GAPS to the learned policy: inspections per component {_signed(gap_i)} | "
                     f"repairs per component {_signed(gap_r)}")
    if groups.tail:
        tail, situations = tail_situations(rule)
        line = f"TAIL: 95th percentile cost {_num(np.quantile(rule.cost, 0.95))}"
        if groups.breakdown:
            line += "; the most expensive 5% of the episodes differ from the average by " + " | ".join(
                f"{k.replace('_', ' ')} {_signed(float(v[tail].mean()) - parts[k])}" for k, v in rule.parts.items())
        lines.append(line)
        if situations:
            lines.append("  over-represented situations in the most expensive 5% of the episodes: " + "; ".join(
                f"({i}) {text} ({100 * p_tail:.0f}% of them, {100 * p_all:.0f}% of all episodes)"
                for i, (text, p_tail, p_all) in enumerate(situations[:2], 1)))
        else:
            lines.append("  no listed situation is over-represented in the most expensive 5% of the episodes")
    return "\n".join(lines)
