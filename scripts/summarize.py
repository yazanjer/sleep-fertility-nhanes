"""Summarise collected run outputs (results/) into tables and statistical tests (results/summary/).

No model is trained here: this script only aggregates the JSON/CSV files written by the runs.
  python scripts/summarize.py
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from sleepinfert.survey import corrected_ttest, holm  # noqa: E402

R = os.path.join(os.path.dirname(__file__), "..", "results")
OUT = os.path.join(R, "summary")
os.makedirs(OUT, exist_ok=True)
MODELS = ["LR", "RF", "XGB", "LGBM", "CAT", "TABPFN"]


def load_runs(d):
    runs = {}
    for f in glob.glob(os.path.join(d, "*.json")):
        b = os.path.basename(f)[:-5]
        if b.startswith("_"):
            continue
        j = json.load(open(f))
        if "folds" in j:
            runs[b] = j
    return runs


def fold_auc(run, key="auc_w", which="metrics_cal"):
    return {(f["rep"], f["fold"]): f[which][key] for f in run["folds"]}


def perf_table(runs, label):
    rows = []
    for tag, r in sorted(runs.items()):
        fs, m = tag.rsplit("_", 1)
        row = {"analysis": label, "feature_set": fs, "model": m, "n_features": r["n_features"],
               "repeats": len(r["pooled"]), "outer_folds": len(r["folds"]), "commit": r.get("commit")}
        for k in ["auc_w", "auc", "ap_w", "brier_w", "cal_int_w", "cal_slope_w", "ece_w"]:
            v = [p["cal"][k] for p in r["pooled"]]
            row[k + "_mean"], row[k + "_sd"] = float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
        for k in ["auc_w", "cal_slope_w", "cal_int_w", "brier_w"]:
            v = [p["raw"][k] for p in r["pooled"]]
            row["raw_" + k + "_mean"] = float(np.mean(v))
        fa = list(fold_auc(r).values())
        row["fold_auc_w_mean"], row["fold_auc_w_sd"] = float(np.mean(fa)), float(np.std(fa, ddof=1))
        row["prev_w"] = r["pooled"][0]["cal"]["prev_w"]
        row["n"] = r["pooled"][0]["cal"]["n"]
        row["cases"] = r["pooled"][0]["cal"]["cases"]
        row["wall_s"] = r.get("wall_seconds")
        rows.append(row)
    return pd.DataFrame(rows)


def compare(runs, a, b, models, n_train_frac=0.8, label=""):
    rows = []
    for m in models:
        ta, tb = f"{a}_{m}", f"{b}_{m}"
        if ta not in runs or tb not in runs:
            continue
        fa, fb = fold_auc(runs[ta]), fold_auc(runs[tb])
        keys = sorted(set(fa) & set(fb))
        xa, xb = [fa[k] for k in keys], [fb[k] for k in keys]
        d, t, p = corrected_ttest(xa, xb, n_train_frac, 1 - n_train_frac)
        rows.append({"analysis": label, "comparison": f"{a} vs {b}", "model": m, "n_folds": len(keys),
                     "delta_auc_w": d, "delta_sd": float(np.std(np.array(xa) - np.array(xb), ddof=1)),
                     "t": t, "p": p})
    if rows:
        adj = holm([r["p"] for r in rows])
        for r, q in zip(rows, adj):
            r["p_holm"] = q
    return rows


def compare_models(runs, fs, ref="LR", label=""):
    rows = []
    for m in MODELS:
        if m == ref or f"{fs}_{m}" not in runs or f"{fs}_{ref}" not in runs:
            continue
        fa, fb = fold_auc(runs[f"{fs}_{m}"]), fold_auc(runs[f"{fs}_{ref}"])
        keys = sorted(set(fa) & set(fb))
        d, t, p = corrected_ttest([fa[k] for k in keys], [fb[k] for k in keys], 0.8, 0.2)
        rows.append({"analysis": label, "comparison": f"{m} vs {ref} ({fs})", "model": m, "n_folds": len(keys),
                     "delta_auc_w": d, "t": t, "p": p})
    if rows:
        for r, q in zip(rows, holm([r["p"] for r in rows])):
            r["p_holm"] = q
    return rows


def main():
    perf, tests = [], []
    main_runs = load_runs(os.path.join(R, "main"))
    tab_runs = load_runs(os.path.join(R, "tabpfn"))
    allmain = {**main_runs, **tab_runs}
    perf.append(perf_table(allmain, "main_IP"))
    tests += compare(allmain, "CS", "C", MODELS, label="main_IP")
    tests += compare(allmain, "CS", "S", MODELS, label="main_IP")
    tests += compare_models(allmain, "CS", label="main_IP")
    tests += compare_models(allmain, "C", label="main_IP")
    ext = load_runs(os.path.join(R, "extended"))
    if ext:
        perf.append(perf_table(ext, "extended_P"))
        tests += compare(ext, "CS", "C", MODELS, label="extended_P")
        tests += compare(ext, "CSX", "C", MODELS, label="extended_P")
        tests += compare(ext, "CSX", "CS", MODELS, label="extended_P")
    for d in sorted(glob.glob(os.path.join(R, "sensitivity", "*"))):
        if not os.path.isdir(d):
            continue
        sr = load_runs(d)
        name = os.path.basename(d)
        if not sr:
            continue
        perf.append(perf_table(sr, f"sens_{name}"))
        if name.startswith("cycles_HIP"):
            tests += compare(sr, "CS_h", "C_h", MODELS, label=f"sens_{name}")
        else:
            tests += compare(sr, "CS", "C", MODELS, label=f"sens_{name}")
    P = pd.concat(perf, ignore_index=True)
    P.to_csv(os.path.join(OUT, "performance.csv"), index=False)
    T = pd.DataFrame(tests)
    T.to_csv(os.path.join(OUT, "tests.csv"), index=False)
    # permutation importance (repeat 0 test folds) for CS models
    pim = []
    for src, runs in [("main_IP", allmain), ("extended_P", ext)]:
        for tag, r in runs.items():
            for g, v in r.get("perm", {}).items():
                pim.append({"analysis": src, "run": tag, "group": g, "mean_drop": float(np.mean(v)),
                            "sd_drop": float(np.std(v, ddof=1)), "n": len(v)})
    pd.DataFrame(pim).to_csv(os.path.join(OUT, "perm_importance.csv"), index=False)
    print(P[["analysis", "feature_set", "model", "auc_w_mean", "auc_w_sd", "ap_w_mean", "brier_w_mean",
             "cal_slope_w_mean", "ece_w_mean"]].round(4).to_string())
    if len(T):
        print(T.round(4).to_string())


if __name__ == "__main__":
    main()
