"""SYNTHETIC stand-ins for round-2 smoke tests only (never reported): hourly PAX-like frame and analytic_r2.csv."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from sleepinfert import actigraphy as A
from sleepinfert.features import COV_NUM, COV_CAT

def hourly(n=60, seed=0):
    r = np.random.default_rng(seed); rows = []; hd = []
    for s in range(1, n + 1):
        start = r.integers(8, 18); hd.append({"SEQN": s, "PAXFTIME": f"{start}:30:00"})
        bed = r.normal(23, 1)
        for k in range(8 * 24):
            clock = (start + k + 1) % 24
            asleep = ((clock - bed) % 24) < r.normal(7.5, 1)
            sw = 60 * asleep * (r.random() > 0.1); ww = 60 - sw; nw = 0
            if r.random() < 0.03: sw, ww, nw = 0, 0, 60
            rows.append({"SEQN": s, "PAXSSNHP": (1800 + 3600 * k) * 80.0, "PAXTMH": 60.0, "PAXWWMH": ww,
                         "PAXSWMH": sw, "PAXNWMH": nw, "PAXMTSH": (5 if asleep else 600) * r.uniform(.5, 1.5) * 60})
    return pd.DataFrame(rows), pd.DataFrame(hd)

if __name__ == "__main__":
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    hr, hd = hourly()
    H = A.hourly_frame(hr, hd); f = A.person_features(H); print(f.describe().T[["mean", "std"]])
    r = np.random.default_rng(1); n = 700
    d = pd.DataFrame({"SEQN": np.arange(n) + 1})
    for c in COV_NUM: d[c] = r.normal(5, 2, n)
    for c in COV_CAT: d[c] = r.choice(["a", "b", "c"], n)
    for c in A.FEATURES + A.ADJUST: d[c] = r.normal(5, 1, n)
    d.loc[r.random(n) < .05, "act_sri"] = np.nan
    d["sleep_dur_wd"] = r.normal(7, 1, n); d["trouble_sleep_dr"] = r.integers(0, 2, n)
    d["act_valid_days"] = r.integers(3, 8, n); d["pregnant_now"] = (r.random(n) < .05).astype(int)
    d["w_comb"] = r.uniform(1e3, 5e4, n); d["strata_u"] = "H_" + r.integers(1, 15, n).astype(str)
    d["cluster_u"] = d["strata_u"] + "_" + r.integers(1, 3, n).astype(str)
    d["y"] = (r.random(n) < .13).astype(int)
    A.add_cdi(d).to_csv(os.path.join(out, "r2", "analytic_r2.csv") if os.path.isdir(os.path.join(out, "r2")) else os.path.join(out, "analytic_r2.csv"), index=False)
