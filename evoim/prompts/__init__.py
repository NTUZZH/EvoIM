"""Messages for the language model engine.

A request has two messages. The system message states the role of the rule and the limits. The user message
holds the problem card of the setting, the interface with the features that the setting provides, one or two
parent rules with their tuned constants, the feedback report of each parent, and the task. Three tasks exist:
``new`` asks for a different structure, ``edit`` for a change of at most ten lines that lowers the largest
cost part, and ``simplify`` for a simpler rule within 1% of the cost of the parent.

Every task asks for the complete program. A rule has at most 40 lines, so a full answer costs a few hundred
tokens, about as much as a difference format with its context lines, and it cannot fail to apply. The limit
of the ``edit`` task is part of the instruction, and the number of changed lines is recorded for every call.
"""
from __future__ import annotations

import hashlib
import textwrap
from pathlib import Path

from evoim.prompts.cards import problem_card
from evoim.prompts.initial import heuristic_program, initial_programs

__all__ = ["TASKS", "build_messages", "heuristic_program", "initial_programs", "interface_text",
           "problem_card", "prompt_version", "repair_messages"]

SYSTEM = """You write short decision rules for the inspection and maintenance of infrastructure systems.
A rule is a Python function policy(assets, system, t, memory, c) that returns a requested action and a priority
for every component. A fixed dispatcher executes the requests in the order of priority under the constraints of
the system.
Requirements:
- Use only the inputs of the function, np and the helper functions. No import.
- Declare every numerical constant in PARAMS with a value, bounds and a scale. At most 12 constants.
- At most 40 lines of logic. No loops and no comprehensions. The rule must be deterministic.
{tuner}
- {reason}
- Answer with one Python code block that holds PARAMS and the function policy. No text outside the block."""

_TUNER = "- A numerical optimizer will tune the constants. Your task is the structure of the rule."
_NO_TUNER = "- The constants are used exactly as you write them. Your task is the structure and the constants."
_REASON_REPORT = ("Read the feedback report of the parent rule. State in the first line of the block, as a comment that\n"
                  "  starts with # REASON:, which cost part or which behavior your change addresses.")
_REASON_SCORE = "State the reason for your change in the first line of the block, as a comment that starts with # REASON:."
_REASON_NEW = "State the idea of the rule in the first line of the block, as a comment that starts with # REASON:."

ASSET_FIELDS = {
    "pf": "probability that the component has failed, given all actions and inspection outcomes so far",
    "pf_next": "the same probability after one more step without any action",
    "p_detect": "probability that an inspection in this step returns a detection",
    "cond_mean": "expected damage state, scaled to [0, 1]",
    "last_outcome": "outcome of the previous step: 0 no detection, 1 detection, 2 not inspected",
    "steps_since_inspection": "steps since the last inspection, equal to t when never inspected",
    "steps_since_repair": "steps since the last repair, equal to t when never repaired",
    "importance": "derivative of the system failure probability with respect to pf of the component",
    "level": "structural level of the component",
    "cost_inspect": "cost of an inspection of the component",
    "cost_repair": "cost of a repair of the component",
    "cost_major_repair": "cost of a major repair of the component",
    "cost_replace": "cost of a replacement of the component",
    "obs": "condition class observed in the previous step, 0 (best) to 4 (worst)",
    "p_state0": "probability of condition class 0", "p_state1": "probability of condition class 1",
    "p_state2": "probability of condition class 2", "p_state3": "probability of condition class 3",
    "p_state4": "probability of condition class 4",
    "length": "length of the segment",
    "traffic": "traffic volume on the segment",
    "capacity": "traffic capacity of the segment",
    "rating": "condition rating of the bridge",
    "age": "age of the component",
}
SYSTEM_FIELDS = {
    "n": "number of components",
    "k": "number of components that must work",
    "pf_sys": "probability that the system has failed",
    "horizon": "number of steps",
    "steps_left": "horizon minus t",
    "discount": "discount factor per step",
    "campaign_cost": "True when a campaign cost exists",
    "budget_remaining": "budget left in the current period",
    "steps_until_renewal": "steps until the budget is renewed",
    "common_factor": "expected value of the common factor given all outcomes so far, scaled to [0, 1]",
}
# Descriptions that differ from the general ones in one family.
FAMILY_FIELDS = {
    "owf": {
        "pf": "probability that the level has failed, given all actions and inspection outcomes so far",
        "importance": "derivative of the failure probability of the turbine with respect to pf of the level",
        "level": "structural level, 0 or 1",
        "pf_sys": "mean failure probability of the turbines",
        "n": "number of components (two per turbine)",
    },
    "road": {
        "pf": "probability of condition class 4",
        "pf_next": "probability of condition class 4 after one more step without any action",
        "cond_mean": "expected condition class divided by 4",
        "cost_inspect": "cost of an inspection of the segment",
        "cost_repair": "cost of a minor repair of the segment",
        "cost_major_repair": "cost of a major repair of the segment",
        "cost_replace": "cost of a replacement of the segment (the highest possible value)",
        "steps_since_repair": "steps since the last repair or replacement, equal to t when there was none",
        "traffic": "traffic volume on the segment without any works",
        "length": "length of the segment in km",
        "budget_remaining": "budget left in the current period, including the amount set aside for no action",
    },
    "sewer": {
        "pf": "1 when the pipe has a failed segment, else 0",
        "pf_next": "probability that the pipe has a failed segment after one more step without any action",
        "cond_mean": "mean severity level of the segments, scaled to [0, 1]: 0 for level 1, 1 for level F",
        "steps_since_repair": "steps since the last repair or replacement, equal to t when there was none",
        "cost_repair": "expected cost of a repair of the pipe in this step",
        "cost_replace": "cost of a replacement of the pipe",
        **{f"p_state{s}": f"share of the segments of the pipe in severity level {s + 1}" for s in range(5)},
        "age": "age of the pipe in years",
        "n": "number of pipes",
    },
    "infralib": {
        "pf": "1 when the component has failed, else 0",
        "pf_next": "probability that the component has failed after one more step without any action",
        "cond_mean": "(100 - expected CI) / 100, 1 for a failed component",
        "steps_since_repair": "steps since the last replacement, equal to t when there was none",
        "budget_remaining": "budget left for the rest of the episode",
    },
}
_DEFAULT_ASSETS = ("pf", "pf_next", "p_detect", "cond_mean", "last_outcome", "steps_since_inspection",
                   "steps_since_repair", "importance", "cost_inspect", "cost_repair")
_DEFAULT_SYSTEM = {"n": "scalar", "pf_sys": "array", "horizon": "scalar", "steps_left": "scalar",
                   "discount": "scalar", "campaign_cost": "scalar"}
ACTIONS = {0: "NO_ACTION", 1: "INSPECT", 2: "REPAIR", 3: "MAJOR_REPAIR", 4: "REPLACE"}

INTERFACE = """The rule is evaluated for E independent simulated systems at once. All component arrays have the shape (E, n)
with E systems in the rows and the n = {n} components of a system in the columns. Write array operations. The
rule returns (action, priority), two arrays of the shape (E, n).
{priority}

PARAMS maps a name to (value, lower bound, upper bound, scale) with the scale "log", "linear" or "int". Inside
the function a constant is read as c["name"].

Fields of assets, each an array of the shape (E, n):
{assets}

Fields of system:
{system}
A field marked (E, 1) is an array of this shape. All other fields are single numbers.

t is the current step. memory is a dictionary that is empty at t = 0 and is kept between steps; read it with
memory.get("name", default).

Action codes: {actions}.
Helper functions:
  top(score, m, mask=None)  boolean array (E, n), True for the m highest scores of each system inside mask
  system_sum(x), system_max(x), system_mean(x)  over the components of each system, shape (E, 1)
Available numpy functions:
{numpy}.
Nothing else of np is available. np.zeros, np.ones and np.full need no dtype.
np.sum, np.mean, np.max, np.min, np.any and np.all run over the components of a system: write axis=1, keepdims=True.

if is allowed for conditions on single numbers such as t; conditions on arrays use np.where or boolean arrays
with &, | and ~. Numbers other than 0, 1, 2, -1 and 0.5 must be declared in PARAMS.

Format:
```python
# REASON: one line
PARAMS = {{
    "name": (value, lower bound, upper bound, "log"),
}}

def policy(assets, system, t, memory, c):
    ...
    return action, priority
```"""

_PRIORITY_BUDGET = ("The dispatcher funds the requests of a system in the order of priority, highest first. The problem card states what\n"
                    "happens to a request that the remaining budget cannot pay.")
_PRIORITY_NONE = ("This setting has no budget: every request is executed and the priority has no effect. Return pf as the priority.")

_NUMPY = ("where", "minimum", "maximum", "clip", "abs", "sqrt", "exp", "log", "log10", "full", "zeros", "ones",
          "sum", "mean", "max", "min", "any", "all", "argsort", "sort", "cumsum")

TASKS = {
    "new": "Write a rule with a different structure that lowers the cost.",
    "edit": "Change the parent rule in at most 10 lines to lower {target}. Keep the rest of the rule.",
    "simplify": "Write a simpler rule, with a lower complexity, whose cost is within 1% of the cost of the parent.",
    "independent": "Write a rule with a low cost.",
}
_SECOND = " You may use ideas of the second rule."
_COMPLEXITY = ("The complexity of a rule is the number of its constants, conditional branches and top or sort "
               "operations.")
_ENDING = (" Return the complete program, PARAMS and policy. Inside policy use no number except 0, 1, 2, -1 and 0.5; "
           "every other number is a constant of PARAMS.")
_PART_NAMES = {"inspection": "inspection cost", "repair": "repair cost", "replace": "replacement cost",
               "risk": "risk cost", "campaign": "campaign cost", "travel_time": "travel time cost",
               "terminal": "terminal cost"}


def interface_text(n: int, asset_fields=None, system_fields=None, actions=(0, 1, 2), numpy_functions=None,
                   family: str = "", has_budget: bool = False) -> str:
    """Interface description for the features that the environment provides.

    ``system_fields`` maps a name to "scalar" or "array". A field without a description is an error, so a new
    feature cannot reach the engine unexplained.
    """
    asset_fields = list(asset_fields or _DEFAULT_ASSETS)
    system_fields = dict(system_fields or _DEFAULT_SYSTEM)
    special = FAMILY_FIELDS.get(family, {})
    asset_text, system_text = {**ASSET_FIELDS, **special}, {**SYSTEM_FIELDS, **special}
    unknown = [f for f in asset_fields if f not in asset_text] + [f for f in system_fields if f not in system_text]
    if unknown:
        raise KeyError(f"features without a description: {unknown}")
    asset_fields.sort(key=list(asset_text).index)
    system_fields = {f: system_fields[f] for f in sorted(system_fields, key=list(system_text).index)}
    width = max(len(f) for f in asset_fields + list(system_fields)) + 2
    offered = [f for f in _NUMPY if numpy_functions is None or f in numpy_functions]
    return INTERFACE.format(
        n=n, priority=_PRIORITY_BUDGET if has_budget else _PRIORITY_NONE,
        assets="\n".join(f"  {f:<{width}}{asset_text[f]}" for f in asset_fields),
        system="\n".join(f"  {f:<{width}}{system_text[f]}{', (E, 1)' if kind == 'array' else ''}"
                         for f, kind in system_fields.items()),
        actions=", ".join(f"{ACTIONS[a]} = {a}" for a in actions),
        numpy=textwrap.fill(", ".join(f"np.{f}" for f in offered), 110, initial_indent="  ", subsequent_indent="  "))


def _rule_section(title: str, rule, with_report: bool) -> str:
    error = f", standard error {rule.cost_se:.2g}" if rule.cost_se else ""
    out = (f"{title} (cost {rule.cost:.4g}{error}, complexity {rule.complexity})\n"
           f"```python\n{rule.text.strip()}\n```")
    if with_report and rule.feedback:
        out += f"\n\nFEEDBACK REPORT OF THIS RULE\n{rule.feedback.strip()}"
    return out


def build_messages(card: str, interface: str, task: str, parents: list, tuner: bool = True,
                   feedback: bool = True, breakdown: bool = True, max_chars: int = 0) -> tuple[list[dict], int]:
    """Messages of a request and the number of parents shown.

    ``parents`` holds zero, one or two programs with ``text`` (tuned constants inserted), ``cost``, ``cost_se``,
    ``complexity``, ``feedback`` and ``cost_parts``. When the messages exceed ``max_chars``, the second rule is
    left out.
    """
    if (task == "independent") != (not parents):
        raise ValueError("the independent task has no parent, every other task needs one")
    has_report = feedback and bool(parents) and bool(parents[0].feedback)
    reason = _REASON_NEW if not parents else _REASON_REPORT if has_report else _REASON_SCORE
    system = SYSTEM.format(tuner=_TUNER if tuner else _NO_TUNER, reason=reason)
    for shown in range(len(parents), -1, -1):
        sections = [f"PROBLEM CARD\n{card}", f"INTERFACE\n{interface}"]
        if shown:
            sections.append(_rule_section("PARENT RULE", parents[0], feedback))
        if shown > 1:
            sections.append(_rule_section("SECOND RULE", parents[1], feedback))
        text = TASKS[task]
        if task == "edit":
            parts = {k: v for k, v in parents[0].cost_parts.items() if v > 0} if has_report and breakdown else {}
            largest = max(parts, key=parts.get) if parts else ""
            text = text.format(target=f"its largest cost part, the {_PART_NAMES.get(largest, largest)}"
                               if largest else "the cost")
        if shown > 1 and task != "simplify":
            text += _SECOND
        if parents:
            text += " " + _COMPLEXITY
        sections.append("TASK\n" + text + _ENDING)
        messages = [{"role": "system", "content": system}, {"role": "user", "content": "\n\n".join(sections)}]
        size = sum(len(m["content"]) for m in messages)
        if not max_chars or size <= max_chars or shown <= 1:
            return messages, shown
    raise AssertionError("unreachable")


REPAIR = """The program is not valid and was not evaluated.
Error: {error}
Correct the program and keep its idea. Return the complete program, PARAMS and policy, in one Python code block."""


def repair_messages(messages: list[dict], answer: str, error: str, max_chars: int = 0) -> list[dict]:
    """The request that led to an invalid program, the answer, and the error message.

    When the messages exceed ``max_chars``, the second rule is removed from the request first, then the end of the
    answer.
    """
    system, user = messages[0]["content"], messages[1]["content"]
    final = REPAIR.format(error=error.strip()[:1500])
    room = max_chars - len(system) - len(final) if max_chars else 10 ** 9
    if len(user) + len(answer) > room and "\n\nSECOND RULE (" in user:
        start, end = user.index("\n\nSECOND RULE ("), user.rindex("\n\nTASK\n")
        user = user[:start] + user[end:].replace(_SECOND, "")
    answer = answer[:max(500, room - len(user))]
    return [{"role": "system", "content": system}, {"role": "user", "content": user},
            {"role": "assistant", "content": answer or "(empty answer)"}, {"role": "user", "content": final}]


def prompt_version() -> str:
    """Hash of the files of this package, for the run header."""
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode() + path.read_bytes())
    return digest.hexdigest()[:16]
