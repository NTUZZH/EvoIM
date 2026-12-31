"""Configuration of the population searches: systems, norms, references and initial rules, problem cards."""
import json
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
ROOT = CODE if (CODE / "results").exists() else CODE.parents[2]       # a copy of the code may lie in runs/population/code
sys.path.insert(0, str(CODE))
PILOT, OUT, RUNS = ROOT / "results/pilot", ROOT / "results/population", ROOT / "runs/population"

from evoim.population.envs import read_systems                          # noqa: E402
from evoim.population.rules import EXPLORATORY, RULES                   # noqa: E402
from evoim.program import load_program                                  # noqa: E402
from evoim.prompts.initial import NO_ACTION                             # noqa: E402


def records(path):
    return [json.loads(line) for line in open(path)] if Path(path).exists() else []


def systems(group=None):
    return [s for s in read_systems(PILOT / "systems.csv") if group is None or s.group == group]


def population_constants():
    """Tuned constants of the hand-written rules, per rule: the tuning seed with the lowest objective."""
    best = {}
    for r in records(PILOT / "population.jsonl"):
        if r["rule"] not in best or r["objective"] < best[r["rule"]]["objective"]:
            best[r["rule"]] = r
    return best


def options(fields: str, **budget) -> dict:
    best = population_constants()
    train = systems("train")
    norms = dict(zip([s.name for s in train], best["R-raw"]["norms"]))
    tuned = [r for r in records(PILOT / "per_system.jsonl") if r["seed"] == 0]
    references = {}
    for name, norm in norms.items():
        r = min((r for r in tuned if r["system"] == name), key=lambda r: r["search_cost"])
        assert r["search_cost"] == norm
        references[name] = [RULES[r["rule"]], r["constants"]]
    initial = [(f"{n.replace('-', '_')}", load_program(RULES[n]).render(best[n]["constants"]))
               for n in (("R-money", "R-cb") if fields == "cost" else ("R-raw",))] + [("no_action", NO_ACTION)]
    return {"systems": str(PILOT / "systems.csv"), "norms": norms, "references": references, "fields": fields,
            "initial": initial, "time_reference": RULES["R-raw"], **budget}


def card(fields: str) -> str:
    here = Path(__file__).parent
    quantities = (here / "quantities.txt").read_text().rstrip("\n") if fields == "cost" else ""
    text = (here / "card.txt").read_text()
    if fields == "belief":
        for old, new in (("reads the size and the prices from its inputs", "reads the size from its inputs"),
                         ("constant over time and given as inputs", "constant over time and not given as inputs"),
                         ("Inspection, cost_inspect:", "Inspection:"), ("Repair, cost_repair:", "Repair:"),
                         ("Campaign, campaign_price:", "Campaign:"), ("Failure, cost_failure = F:", "Failure, F:")):
            assert old in text
            text = text.replace(old, new)
    return text.replace("\n{quantities}\n", quantities and "\n" + quantities + "\n" or "\n").strip() + "\n"
