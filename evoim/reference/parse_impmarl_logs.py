"""Read the published IMP-MARL logs (Zenodo 8032339) and write one row per training run."""
import io, json, re, sys, zipfile
import numpy as np, pandas as pd

def series(d, key):
    return np.array([x["value"] if isinstance(x, dict) else x for x in d[key]], float)

def main(raw, inner, out):
    z = zipfile.ZipFile(io.BytesIO(zipfile.ZipFile(raw).read(f"MARL_logs/{inner}.zip")))
    rows, bad = [], []
    for n in z.namelist():
        if not n.endswith("info.json"): continue
        try:
            d = json.loads(z.read(n)); r = series(d, "test_return_mean"); i = int(r.argmax())
            row = dict(path=n, n_ckpt=len(r), best_ckpt=i, cost_best=-r[i], cost_last=-r[-1])
            row.update({k: float(series(d, k)[i]) for k in d if k.startswith("test_action") and not k.endswith("_T")})
            rows.append(row)
        except Exception as e: bad.append((n, repr(e)[:80]))
    pd.DataFrame(rows).to_csv(out, index=False)
    print(inner, "runs", len(rows), "unreadable", len(bad), bad[:3]); print(rows[0]["path"], list(rows[0]))

main(*sys.argv[1:])
