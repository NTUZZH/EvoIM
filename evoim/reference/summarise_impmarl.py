"""Reference table for the 30 IMP-MARL settings: expert heuristic and published learned policies."""
import pickle, re, sys
import pandas as pd
R = "results/reference/"; H = "data/raw/zenodo_8032339/heur/heur_logs/heur_tests/"
d = pd.concat([pd.read_csv(f"{R}impmarl_runs_{k}.csv", usecols=lambda c: c in {"path","n_ckpt","cost_best","cost_last","test_action_0_mean","test_action_1_mean","test_action_2_mean"}) for k in ["owf","struct_c","struct_uc"]])
d = d[d.path.str.contains("/test/")].copy()
m = d.path.str.extract(r"/test/test_10000_(?P<method>[a-z]+)_.*?_(?P<fam>owf_sarl|owf|structsarl_uc|structsarl_c|struct_uc|struct_c)_(?P<n>\d+)(?P<cc>_cc_True)?_(?P<seed>\d+)__")
assert m[["method","fam","n","seed"]].notna().all().all()
d["method"], d["seed"] = m.method, m.seed.astype(int)
m["fam"] = m.fam.str.replace("sarl", "").str.rstrip("_")  # DQN runs use other folder names
d["setting"] = m.fam + "_" + m.n + m.cc.notna().map({True: "_cc", False: ""})
h = {}
for f in ["results_heurowf.pkl", "results_heurstruct.pkl"]:
    for k, v in pickle.load(open(H + f, "rb")).items():
        a = re.match(r"heuristics_owf_(\d+)_3(camp|ref)", k); b = re.match(r"heuristics_(\d+)_\d+(uc|c)(camp|ref)_", k)
        s = f"owf_{a[1]}" if a else f"struct_{b[2]}_{b[1]}"
        h[s + ("_cc" if (a or b)[2 if a else 3] == "camp" else "")] = -float(v)
q = d.groupby(["setting", "method"]).cost_best.agg(["count", "median", "min"]).reset_index()
q.to_csv(R + "impmarl_methods.csv", index=False)
b = q.loc[q.groupby("setting")["median"].idxmin()].set_index("setting")
t = pd.DataFrame({"heuristic": pd.Series(h), "best_method": b.method, "marl_median": b["median"], "marl_best_seed": q.groupby("setting")["min"].min(), "n_methods": q.groupby("setting").method.nunique(), "n_runs": q.groupby("setting")["count"].sum()})
t["marl_vs_heur_%"] = 100 * (t.marl_median / t.heuristic - 1)
t["n"] = t.index.str.extract(r"_(\d+)", expand=False).astype(int).values
t = t.sort_index(key=lambda s: s.str.replace(r"\d+", lambda x: x[0].zfill(4), regex=True)); t.to_csv(R + "impmarl_reference.csv")
print(len(d), "test runs", len(t), "settings"); print(t.round(2).to_string())
