"""Tables of the reference costs from the records of ``references.py``.

``references.csv``: one row per setting and reference. For a reference with several tuner or search seeds, ``cost`` is
the seed with the lowest ``select_cost`` (first episodes of the score stream; for networks, episodes of the search
stream), so the choice does not use the fresh episodes; median, lowest and highest are over all seeds.
``references_runs.csv``: one row per record. ``accounting.csv``: the same policies under both cost accountings of the
wind farm. ``reference_rules``: program texts of the best and the reported rule of every run of genetic programming and of the threshold rule. The tables in
``references.md`` stand between the marks ``<!-- table NAME -->`` and ``<!-- end -->`` and are replaced; its text is
written by hand.

    python scripts/study/references_table.py --folder runs/study_refs --out results/study
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evoim.evaluator import standard_error  # noqa: E402
from evoim.settings import get_setting  # noqa: E402

SETTINGS = ("owf_1", "owf_1_per_level", "struct_uc_10", "struct_uc_50", "owf_5_cc", "struct_c_10")
FARMS = ("owf_1", "owf_5")
RULES = ("initial_tuned", "literature_form", "level0", "gp", "threshold", "pilot_rule")
COLUMNS = ("setting", "reference", "kind", "cost", "se", "to_expert", "to_expert_se", "median", "lowest", "highest",
           "seeds", "chosen", "select_cost", "complexity", "inspections", "repairs", "budget_episodes", "note")
RUN_COLUMNS = ("setting", "group", "policy", "seed", "cost", "se", "select_cost", "complexity", "constants", "inspections",
               "repairs", "published", "simulated_episodes", "tuner_episodes", "used", "starts", "evaluation_cpu_seconds",
               "source", "episodes", "first", "key")


def cell(v):
    if isinstance(v, (float, np.floating)):
        return f"{v:.6g}"
    return json.dumps(v) if isinstance(v, dict) else v


def write(path: Path, columns, rows) -> None:
    with path.open("w", newline="") as f:
        table = csv.DictWriter(f, columns)
        table.writeheader()
        for r in rows:
            table.writerow({k: cell(r.get(k, "")) if r.get(k) is not None else "" for k in columns})


def exact_values() -> dict:
    with (ROOT / "results/baselines/b9.csv").open(newline="") as f:
        return {r["setting"] + ("_per_level" if r["accounting"] == "per_level" else ""): r for r in csv.DictReader(f)
                if r["upper_kind"] == "exact"}


class Table:
    def __init__(self, folder: Path):
        self.folder = folder
        self.rows = [json.loads(x) for x in (folder / "records.jsonl").read_text().splitlines()]

    def of(self, setting, **match):
        return [r for r in self.rows if r["setting"] == setting and all(r.get(k) == v for k, v in match.items())]

    def costs(self, r) -> np.ndarray:
        return np.load(self.folder / "costs" / f"{r['setting']}__{r['key']}.npy")

    def paired(self, a, b) -> tuple[float, float]:
        gap = self.costs(a) - self.costs(b)
        return float(gap.mean()), standard_error(gap)

    def row(self, setting, name, kind, records, note="", budget=None):
        if not records:
            return None
        chosen = min(records, key=lambda r: r["select_cost"])
        costs = [r["cost"] for r in records]
        gap, gap_se = self.paired(chosen, self.of(setting, key="expert_published")[0])
        return {"setting": setting, "reference": name, "kind": kind, "cost": chosen["cost"], "se": chosen["se"],
                "to_expert": gap, "to_expert_se": gap_se, "median": float(np.median(costs)), "lowest": min(costs),
                "highest": max(costs), "seeds": len(records), "chosen": chosen["key"], "select_cost": chosen["select_cost"],
                "complexity": chosen.get("complexity"), "inspections": chosen.get("inspections"),
                "repairs": chosen.get("repairs"), "budget_episodes": budget, "note": note}

    def per_seed(self, records):
        """The record with the lowest select cost of every seed."""
        seeds = sorted({r["seed"] for r in records})
        return [min((r for r in records if r["seed"] == s), key=lambda r: r["select_cost"]) for s in seeds]

    def setting(self, s) -> list[dict]:
        out = [self.row(s, "expert heuristic, published constants", "measured", self.of(s, key="expert_published")),
               self.row(s, "no action", "measured", self.of(s, key="no_action"))]
        start = self.of(s, group="initial_tuned")
        for rule, label in (("expert_heuristic", "initial rule: expert heuristic, tuned"),
                            ("threshold", "initial rule: threshold, tuned")):
            out.append(self.row(s, label, "measured", [r for r in start if r["policy"] == rule]))
        out.append(self.row(s, "value at call 0", "measured", self.per_seed(start), "lowest select cost of the initial rules per seed"))
        for variant, label in (("threshold", "B4 constant search"), ("gp", "B3 genetic programming")):
            for kind in ("best", "reported"):
                found = self.of(s, group=variant, policy=kind)
                budget = float(np.median([r["simulated_episodes"] for r in found])) if found else None
                out.append(self.row(s, f"{label}, {kind} rule", "measured", found, budget=budget))
            done = {r["seed"] for r in self.of(s, group=variant)}
            running = [r for r in self.of(s, group=f"{variant}_partial") if r["seed"] not in done]
            for seed in sorted({r["seed"] for r in running}):
                last = max((r for r in running if r["seed"] == seed), key=lambda r: r["used"])
                unit = "structures" if variant == "gp" else "starts"
                out.append(self.row(s, f"{label}, seed {seed} unfinished, best after {last['used']} {unit}", "measured", [last],
                                    "run not finished", last["simulated_episodes"]))
        literature = self.of(s, group="literature_form")
        for form in dict.fromkeys(r["policy"] for r in literature):
            out.append(self.row(s, f"B10 {form}", "measured", [r for r in literature if r["policy"] == form]))
        out.append(self.row(s, "B10, chosen form per seed", "measured", self.per_seed(literature)))
        out.append(self.row(s, "level-0 rule, given constants", "measured", self.of(s, policy="level0_published")))
        out.append(self.row(s, "level-0 rule, tuned", "measured", self.of(s, policy="level0_tuned")))
        out.append(self.row(s, "B9 dynamic program on a belief grid", "measured", self.of(s, group="dynamic"),
                            "simulated cost of a policy, upper bound of the optimum up to the sampling error"))
        exact = exact_values().get(s)
        if exact:
            out.append({"setting": s, "reference": "B9 exact optimum", "kind": "exact", "cost": float(exact["upper"]), "se": 0.0,
                        "note": "expected cost, exact up to rounding"})
        path = self.folder / f"b9_turbine_cc_{get_setting(s).units}.json"
        if s.endswith("_cc") and path.exists():
            bounds = json.loads(path.read_text())
            if "0" in bounds["steps"]:
                out.append({"setting": s, "reference": "B9 lower bound of the optimum", "kind": "bound", "se": 0.0,
                            "cost": bounds["turbines"] * bounds["steps"]["0"]["lower"],
                            "note": "every turbine pays its share of the campaign cost only"})
        setting = get_setting(s)
        if setting.reference:
            ref = setting.reference
            for key, label in (("marl_best_seed", "learned, best seed"), ("marl_median", f"learned, median seed of {ref['best_method']}")):
                out.append({"setting": s, "reference": f"published {label}", "kind": "published", "cost": ref[key],
                            "note": "lowest value over the checkpoints of a run, other episodes"})
        nets = self.of(s, group="network")
        if nets:
            note = "trained under the official accounting" if s.endswith("_per_level") else ""
            out.append(self.row(s, "released networks, chosen on the search stream", "measured", nets, note))
            if not note:
                top = min(nets, key=lambda r: r["published"])
                line = self.row(s, "released network with the best published cost", "measured", [top],
                                f"published {top['published']:.4g}")
                out.append(line)
                method = [r for r in nets if r["policy"] == setting.reference["best_method"]]
                out.append(self.row(s, f"released networks, {setting.reference['best_method']}", "measured", method))
        return [r for r in out if r]

    def accounting(self) -> list[dict]:
        """Policies of a farm under both accountings: expert, networks and the rules tuned under either one."""
        out = []
        for farm in FARMS:
            other = farm + "_per_level"
            expert = [self.of(x, key="expert_published")[0] for x in (farm, other)]
            nets = self.of(farm, group="network")
            pairs = {"expert heuristic, published constants": ("expert_published", "expert_published")}
            if nets and len(self.of(other, group="network")) == len(nets):
                chosen = min(nets, key=lambda r: r["select_cost"])["key"]
                pairs["released network, chosen under the official accounting"] = (chosen, chosen)
                published = min(nets, key=lambda r: r["published"])["key"]
                pairs["released network, best published cost"] = (published, published)
                best = min(self.of(other, group="network"), key=lambda r: r["select_cost"])["key"]
                pairs["released network, chosen under the accounting per level"] = (best, best)
            pairs["level-0 rule, given constants"] = ("level0_published", "level0_published")
            rules = [min((r for r in self.of(x) if r["group"] in RULES), key=lambda r: r["select_cost"])["key"]
                     for x in (farm, other)]
            pairs["rule with the lowest select cost under each accounting"] = tuple(rules)
            pairs["dynamic program for each accounting"] = ("dynamic", "dynamic")
            for label, (a, b) in pairs.items():
                out.append(self._pair(farm, label, a, b, expert))
        return out

    def _pair(self, farm, label, a, b, expert):
        row = {"farm": farm, "policy": label, "key_official": a, "key_per_level": b}
        for name, key, ref in ((farm, a, expert[0]), (farm + "_per_level", b, expert[1])):
            r = self.of(name, key=key)[0]
            gap, se = self.paired(r, ref)
            tag = "per_level" if name.endswith("_per_level") else "official"
            row.update({tag: r["cost"], f"{tag}_se": r["se"], f"{tag}_to_expert": gap, f"{tag}_to_expert_se": se,
                        f"{tag}_inspections": r.get("inspections"), f"{tag}_repairs": r.get("repairs")})
        return row


def markdown(rows, columns, heads) -> str:
    def text(r, c):
        v = r.get(c)
        if v is None or v == "":
            return ""
        return f"{v:.2f}" if isinstance(v, (float, np.floating)) else str(v)
    lines = ["| " + " | ".join(heads) + " |", "|" + "---|" * len(heads)]
    return "\n".join(lines + ["| " + " | ".join(text(r, c) for c in columns) + " |" for r in rows])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    table = Table(args.folder)
    args.out.mkdir(parents=True, exist_ok=True)
    done = [s for s in (*SETTINGS, "owf_5", "owf_5_per_level") if table.of(s, key="expert_published")]
    rows = [r for s in done for r in table.setting(s)]
    write(args.out / "references.csv", COLUMNS, rows)
    write(args.out / "references_runs.csv", RUN_COLUMNS, table.rows)
    texts = {s: markdown([r for r in rows if r["setting"] == s],
                         ("reference", "cost", "se", "median", "lowest", "highest", "seeds", "complexity"),
                         ("Reference", "Cost", "SE", "Median", "Lowest", "Highest", "Seeds", "K")) for s in done}
    if table.of("owf_5_per_level", key="expert_published"):
        rows = table.accounting()
        write(args.out / "accounting.csv", list(rows[0]), rows)
        texts["accounting"] = markdown(
            rows, ("farm", "policy", "official", "official_se", "per_level", "per_level_se", "official_to_expert",
                   "official_to_expert_se", "per_level_to_expert", "per_level_to_expert_se"),
            ("Farm", "Policy", "Official", "SE", "Per level", "SE", "To expert, official", "SE", "To expert, per level", "SE"))
    folder = args.out / "reference_rules"
    folder.mkdir(exist_ok=True)
    for r in table.rows:
        if r.get("program"):
            (folder / f"{r['setting']}__{r['key']}.py").write_text(
                f"# setting {r['setting']}, cost {r['cost']:.6g} (standard error {r['se']:.2g}) on the fresh episodes\n{r['program']}")
    report = args.out / "references.md"
    if report.exists():
        text = report.read_text()
        for name, new in texts.items():
            text = re.sub(rf"(<!-- table {name} -->\n).*?(<!-- end -->)", lambda m: m[1] + new + "\n" + m[2], text, flags=re.S)
        report.write_text(text)
    else:
        print("\n\n".join(f"### {k}\n\n{v}" for k, v in texts.items()))


if __name__ == "__main__":
    main()
