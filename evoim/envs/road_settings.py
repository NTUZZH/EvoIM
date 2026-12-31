"""Registry entries of the road network settings with published learned-policy results.

The constants of the expert heuristic H_PS are those of Table 23 of the benchmark paper and of the files
``evaluation/config/heuristics/*_heuristic.yaml`` of the official evaluation. The paper counts the condition
classes from 5 (very good) to 1 (poor); its threshold 3 is the observation 2 here.
"""
from evoim.settings import Episodes, Setting, register

# name: (segments, inspection interval, observation threshold, top k, priority field)
EXPERT = {
    "ToyExample-v2": (12, 5, 2, 7, "traffic"),
    "ToyExample-v2-unconstrained": (12, 1, 2, None, None),
    "Cologne-v1-critical-budget": (60, 46, 2, 50, "-length"),
    "Cologne-v1": (60, 36, 2, 54, "-length"),
    "Cologne-v1-moderate-budget": (60, 41, 2, 60, "-length"),
    "Cologne-v1-unconstrained": (60, 1, 2, None, None),
    "CologneBonnDusseldorf-v1": (178, 31, 2, 172, "-length"),
    "CologneBonnDusseldorf-v1-unconstrained": (178, 1, 2, None, None),
}


def _register() -> None:
    for name, (n, interval, threshold, top_k, priority) in EXPERT.items():
        constants = {"interval": interval, "threshold": threshold}
        if top_k is not None:
            constants.update(top_k=top_k, priority=priority)
        small = n <= 12
        register(Setting(
            name=name, family="road", n=n, horizon=50, discount=1.0, factory="evoim.envs.road:RoadEnv",
            options={"name": name}, size_class="small" if small else "large",
            episodes=Episodes() if small else Episodes(score=1_000), expert_constants=constants))


_register()
IMP_ACT = tuple(EXPERT)
