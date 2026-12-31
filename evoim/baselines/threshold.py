"""Tuning of a fixed threshold rule with the episodes of a complete search run.

The rule is a generic threshold rule, written as a policy program. It repairs a component
after a detection above a belief threshold, and without a detection above a higher threshold, but not in the last
steps; it inspects at most ``m`` components with the highest belief above a third threshold in every ``period``-th
step. The bounds of the constants are fixed ranges. ``m`` may take every value from 1 to n, and
``period`` runs from 1 to 5 in all settings, also in those without campaign cost.

Families without the outcome "detection" (roads) need another form. ``CONDITION`` carries the same
form over to the expected condition: one threshold for every action, a period, a number of components per step and
two limits for the last steps.

Budget
    A search run evaluates ``calls`` structures. ``full_run_episodes`` counts the episodes of a run in which every call
    gives a new valid structure, which is the largest number that the search can use; ``--like`` in the script takes the
    number of a finished run instead. The tuner of the main search is started again with new seeds until the episodes
    are spent. The evaluations of the tuner use the number of episodes of the main search. With the budget of the
    ablation and three seeds, 2,000 episodes per evaluation instead of 200 gave a higher cost in struct_uc_10 and the
    same cost in owf_1_cc. The result of every start is scored on the score
    stream, and the best start is the result of the run, as in the main search.
"""
from __future__ import annotations

import zlib
from dataclasses import asdict, dataclass, field

import numpy as np

from evoim.baselines.runs import BaselineRun, fill, simulated_episodes
from evoim.program import load_program

DETECTION = '''PARAMS = {
    "tau_ins": (1e-3, 1e-6, 0.0316, "log"),
    "tau_rep": (0.1,  1e-3, 2.0,    "log"),
    "tau_det": (1e-3, 1e-6, 0.316,  "log"),
    "e_rep":   (3, 0, 15, "int"),
    "e_ins":   (2, 0, 7,  "int"),
    "m":       (MIDDLE, 1, ALL, "int"),
    "period":  (1, 1, 5,  "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    left = system["steps_left"]
    detected = assets["last_outcome"] == 1
    repair = (detected & (pf > c["tau_det"]) & (left > c["e_rep"])) | (pf > c["tau_rep"])
    due = (left > c["e_ins"]) & (t % c["period"] == 0)
    inspect = top(pf, c["m"], (pf > c["tau_ins"]) & ~repair) & due
    action = np.where(repair, REPAIR, np.where(inspect, INSPECT, NO_ACTION))
    return action, pf
'''

CONDITION = '''PARAMS = {
    "tau_ins": (0.1, 0.0, 1.0, "linear"),
    "tau_rep": (0.4, 0.0, 1.0, "linear"),
    "tau_maj": (0.7, 0.0, 1.0, "linear"),
    "tau_new": (0.95, 0.0, 1.0, "linear"),
    "e_rep":   (0, 0, 15, "int"),
    "e_ins":   (0, 0, 7,  "int"),
    "m":       (MIDDLE, 1, ALL, "int"),
    "period":  (1, 1, 5,  "int"),
}

def policy(assets, system, t, memory, c):
    condition = assets["cond_mean"]
    left = system["steps_left"]
    due = (left > c["e_ins"]) & (t % c["period"] == 0)
    inspect = top(condition, c["m"], condition > c["tau_ins"]) & due
    action = np.where(inspect, INSPECT, NO_ACTION)
    early = left > c["e_rep"]
    action = np.where((condition > c["tau_rep"]) & early, REPAIR, action)
    action = np.where((condition > c["tau_maj"]) & early, MAJOR_REPAIR, action)
    action = np.where((condition > c["tau_new"]) & early, REPLACE, action)
    return action, condition
'''


def threshold_rule(n: int, asset_fields) -> str:
    """The rule for a system with ``n`` components and the given features."""
    text = DETECTION if "last_outcome" in asset_fields else CONDITION
    return text.replace("MIDDLE", str(max(1, n // 2))).replace("ALL", str(max(n, 2)))


def full_run_episodes(setting: str, calls: int, evaluation: dict) -> int:
    """Episodes of a search run in which each of the ``calls`` answers is a new, valid and tuned structure.

    Per structure: two screenings before the tuning (own and inherited constants) and one after it, the evaluations of
    the tuner, its final comparison of ``FINALISTS`` candidates, the centers of the starts and the two given points,
    and the score. Racing and enumeration can only lower the number.
    """
    from evoim.backend import budget
    from evoim.tuner import FINALISTS
    b = budget({"setting": setting, "tuner": True, "options": evaluation})
    finalists = FINALISTS + b.starts + 2
    return calls * (3 * b.stage1_episodes + b.starts * b.evaluations * b.tune_episodes
                    + (finalists + 1) * b.score_episodes)


@dataclass
class ThresholdConfig:
    setting: str
    seed: int = 1
    episodes: int = 0                                    # budget in simulated episodes
    evaluation: dict = field(default_factory=dict)       # evaluation budget of the main search
    profile: str = "small"
    tune_episodes: int | None = None                     # per evaluation of the tuner; None: as in the main search
    workers: int = 3
    evaluation_timeout_s: float = 3600.0

    def __post_init__(self):
        from evoim.backend import budget
        if self.tune_episodes is None:
            spec = {"setting": self.setting, "tuner": True, "options": self.evaluation}
            self.tune_episodes = budget(spec).tune_episodes


class ThresholdSearch:
    """One run: starts of the tuner until the episodes are spent. The result does not depend on the workers."""

    def __init__(self, config: ThresholdConfig, folder, backend: str = "evoim.backend"):
        from evoim.loop import EvaluationPool
        self.config = config
        self.spec = {"setting": config.setting, "seed": config.seed, "tuner": True, "feedback_groups": [],
                     "options": {**config.evaluation, "tune_episodes": config.tune_episodes}}
        recorded = {k: v for k, v in asdict(config).items() if k not in ("workers", "evaluation_timeout_s")}
        self.files = BaselineRun(folder, config.setting, config.seed, "threshold", config.profile, config.episodes,
                                 recorded, resume=True)
        self.pool = EvaluationPool(backend, self.spec, config.workers, config.evaluation_timeout_s)
        about = self.pool.describe()
        self.text = load_program(threshold_rule(about["n"], about["asset_fields"])).render()

    def task(self, number: int) -> dict:
        seed = np.random.SeedSequence([self.config.seed, zlib.crc32(self.config.setting.encode()), number, 11])
        return {"program": self.text, "parent_constants": None, "seed": int(seed.generate_state(1)[0] >> 1),
                "initial": True}

    def run(self) -> dict:
        """Starts are launched ahead on all workers; those after the start that spends the budget are discarded."""
        done = {r["iteration"]: r for r in self.files.earlier}
        spent, number, waiting = 0, 0, {}
        try:
            while spent < self.config.episodes:
                number += 1
                mean = spent / (number - 1) if number > 1 else 0         # starts have nearly equal sizes
                for later in range(number, number + self.config.workers):
                    needed = spent + (later - number) * mean < self.config.episodes
                    if needed and later not in done and later not in waiting:
                        waiting[later] = self.pool.submit(self.task(later))
                record = done.get(number)
                if record is None:
                    result = waiting.pop(number).result()
                    result["simulated_episodes"] = simulated_episodes(self.spec, self.task(number), result)
                    program = load_program(self.text)
                    record = self.files.record(iteration=number, program_id=f"start{number:04d}", task="tune",
                                               program_text=self.text, constants_before=program.constants)
                    fill(record, result)
                    record["feedback_text"] = ""
                    self.files.add(record)
                else:
                    self.files.add(record, write=False)
                spent += record["evaluation"]["simulated_episodes"]
        except BaseException:
            self.files.close("stopped", spent)
            raise
        finally:
            self.pool.close()
        return self.files.close("finished", spent, starts=number)
