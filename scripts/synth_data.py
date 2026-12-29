"""SYNTHETIC stand-in with the analytic schema, for CPU smoke tests only (never reported)."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from sleepinfert.features import COV_NUM, COV_CAT, SLEEP_EXT as SLEEP

def make(n, cycles, seed=0):
    r = np.random.default_rng(seed)
    d = pd.DataFrame({"SEQN": np.arange(n) + 1, "cycle": r.choice(cycles, n)})
    for c in COV_NUM + SLEEP:
        d[c] = r.normal(5, 2, n)
        d.loc[r.random(n) < 0.1, c] = np.nan
    for c in ["regular_periods", "ever_pregnant", "diabetes", "trouble_sleep_dr"]:
        d[c] = r.integers(0, 2, n).astype(float)
    for c in COV_CAT:
        d[c] = r.choice(["a", "b", "c", None], n)
    d["age"] = r.uniform(20, 44, n)
    d["pregnant_now"] = r.integers(0, 2, n)
    lp = -2 + 0.3 * np.nan_to_num(d["sleep_dur_wd"] - 5) + 0.05 * (d["age"] - 30)
    d["y"] = (r.random(n) < 1 / (1 + np.exp(-lp))).astype(int)
    d["y_rhq076"] = np.where(r.random(n) < 0.9, d["y"] * (r.random(n) < 0.6), np.nan)
    d["w_comb"] = r.uniform(1000, 50000, n)
    d["strata_u"] = d["cycle"] + "_" + r.integers(1, 15, n).astype(str)
    d["cluster_u"] = d["strata_u"] + "_" + r.integers(1, 3, n).astype(str)
    return d

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
make(600, ["I", "P"]).to_csv(os.path.join(out, "analytic.csv"), index=False)
h = make(800, ["H", "I", "P"], 1)
h.loc[h["cycle"] == "H", [c for c in SLEEP if c not in ("sleep_dur_wd", "trouble_sleep_dr")]] = np.nan
h.to_csv(os.path.join(out, "analytic_HIP.csv"), index=False)
