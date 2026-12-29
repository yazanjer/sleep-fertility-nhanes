"""Experiment driver.

  python -m sleepinfert.run --stage describe|main|tabpfn|sensitivity|temporal|final --data data --out out
Each stage writes JSON/CSV files under <out>/<stage>/.
"""
from __future__ import annotations

import argparse
import copy
import os
import pickle
import time

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedKFold

from .features import COV_CAT, COV_NUM, FEATURE_SETS, SLEEP_EXT, to_frame
from .models import Platt, all_metrics, fit_pipeline, make_pipeline, sample_space, w_auc
from .nested_cv import pdp_grids, run_nested
from .survey import design_logit, table1, w_mean_se
from .utils import git_commit, log, push_dir, save_json


def load(data_dir, which="IP"):
    f = "analytic.csv" if which == "IP" else "analytic_HIP.csv"
    return pd.read_csv(os.path.join(data_dir, f))


def stage_describe(df, dfh, out, cfg):
    t1 = table1(df, COV_NUM + SLEEP_EXT, COV_CAT, "y")
    t1.to_csv(os.path.join(out, "table1_weighted.csv"), index=False)
    # survey-weighted logistic regression: sleep exposures adjusted for core covariates
    d = df.copy()
    d["short_sleep"] = (d["sleep_dur_avg"] < 7).astype(float).where(d["sleep_dur_avg"].notna())
    d["long_sleep"] = (d["sleep_dur_avg"] > 9).astype(float).where(d["sleep_dur_avg"].notna())
    d["sj_ge2"] = (d["abs_social_jetlag"] >= 2).astype(float).where(d["abs_social_jetlag"].notna())
    d["late_mid"] = (d["mid_wd"] >= 9).astype(float).where(d["mid_wd"].notna())  # weekday midpoint at/after 03:00
    d["snore_freq3"] = (d["snore_freq"] >= 2).astype(float).where(d["snore_freq"].notna())
    d["sleepy_often"] = (d["daytime_sleepy"] >= 3).astype(float).where(d["daytime_sleepy"].notna())
    core = ["age", "race_eth", "education", "marital", "pir", "bmi", "smoking", "phq7_nosleep"]
    exposures = ["short_sleep", "long_sleep", "sj_ge2", "late_mid", "trouble_sleep_dr", "snore_freq3",
                 "sleepy_often", "sleep_dur_avg", "abs_social_jetlag"]
    rows = []
    for e in exposures:
        for adj, terms in [("crude", [e]), ("adjusted", [e] + core)]:
            terms_e = [e, "long_sleep"] + terms[1:] if e == "short_sleep" else (
                [e, "short_sleep"] + terms[1:] if e == "long_sleep" else terms)
            res, n = design_logit(d, "y", terms_e)
            r = res.loc[e]
            rows.append({"exposure": e, "model": adj, "OR": r["OR"], "lo": r["lo"], "hi": r["hi"], "p": r["p"],
                         "n": n, "exposed_n": int((d[e] == 1).sum()) if d[e].nunique() <= 2 else None})
    pd.DataFrame(rows).to_csv(os.path.join(out, "design_logit_sleep.csv"), index=False)
    # weighted prevalence of the outcomes with design-based SE
    prev = {}
    for lab, dd in [("IP", df), ("HIP", dfh)]:
        mu, se, n = w_mean_se(dd["y"], dd["w_comb"], dd["strata_u"], dd["cluster_u"])
        prev[f"rhq074_{lab}"] = {"prev": mu, "se": se, "n": n}
    mu, se, n = w_mean_se(df["y_rhq076"], df["w_comb"], df["strata_u"], df["cluster_u"])
    prev["rhq076_IP"] = {"prev": mu, "se": se, "n": n}
    for c in ["I", "P"]:
        s = df[df["cycle"] == c]
        mu, se, n = w_mean_se(s["y"], s["w_comb"], s["strata_u"], s["cluster_u"])
        prev[f"rhq074_{c}"] = {"prev": mu, "se": se, "n": n}
    miss = {c: float(df[c].isna().mean()) for c in FEATURE_SETS["CS"]}
    cc = int(df[FEATURE_SETS["CS"]].notna().all(axis=1).sum())
    save_json(os.path.join(out, "describe.json"), {"prevalence": prev, "missing_frac": miss, "complete_cases": cc,
                                                   "n": int(len(df)), "cases": int(df["y"].sum()),
                                                   "commit": git_commit()})


def _save_run(out, tag, summary, preds, shap):
    save_json(os.path.join(out, f"{tag}.json"), summary)
    preds.to_csv(os.path.join(out, f"{tag}_oof.csv.gz"), index=False, float_format="%.6g")
    if shap is not None:
        shap.to_csv(os.path.join(out, f"{tag}_shap.csv.gz"), index=False, float_format="%.6g")


def stage_cv(df, out, cfg, fsets, models, repeats, n_jobs, extras=True, prefix="", push_every=False):
    c = dict(cfg)
    c["repeats"] = repeats
    c["pdp_grid"] = pdp_grids(df)
    for fs in fsets:
        for m in models:
            tag = f"{prefix}{fs}_{m}"
            if os.path.exists(os.path.join(out, f"{tag}.json")):
                continue
            t0 = time.time()
            summary, preds, shap = run_nested(df, fs, m, c, n_jobs=n_jobs, extras=extras)
            summary.update({"commit": git_commit(), "wall_seconds": time.time() - t0, "cfg": {
                k: v for k, v in c.items() if k in ("outcome", "outer_k", "inner_k", "n_iter", "repeats", "imputer",
                                                    "weight_train")}})
            _save_run(out, tag, summary, preds, shap)
            if push_every:
                push_dir(f"r/{os.path.basename(out.rstrip('/'))}", out)
            aucs = [p["cal"]["auc_w"] for p in summary["pooled"]]
            log(f"{tag}: pooled weighted AUROC {np.mean(aucs):.4f} +/- {np.std(aucs, ddof=1) if len(aucs) > 1 else 0:.4f}"
                f" ({time.time() - t0:.0f}s)")


def apply_filter(df, flt):
    if flt == "complete_case":
        return df[df[FEATURE_SETS["CS"]].notna().all(axis=1)].reset_index(drop=True)
    return df.query(flt).reset_index(drop=True)


def stage_sensitivity(df, dfh, out, cfg, n_jobs):
    sc = cfg["sensitivity"]
    for name, ov in sc["variants"].items():
        c = copy.deepcopy(cfg)
        d = dfh if ov.get("data") == "HIP" else df
        if "filter" in ov:
            d = apply_filter(d, ov["filter"])
        for k in ("outcome", "imputer", "weight_train"):
            if k in ov:
                c[k] = ov[k]
        if c["outcome"] != "y":
            d = d[d[c["outcome"]].notna()].reset_index(drop=True)
        fsets = ov.get("feature_sets", ["C", "CS"])
        sub = os.path.join(out, name)
        os.makedirs(sub, exist_ok=True)
        save_json(os.path.join(sub, "_variant.json"), {"variant": ov, "n": int(len(d)),
                                                       "cases": int(d[c["outcome"]].sum())})
        log(f"sensitivity {name}: n={len(d)} cases={int(d[c['outcome']].sum())}")
        if len(d) < 300 or d[c["outcome"]].sum() < 40:
            log(f"sensitivity {name}: skipped (too few rows/cases)")
            continue
        try:
            stage_cv(d, sub, c, fsets, sc["models"], sc["repeats"], n_jobs, extras=False)
        except Exception as e:  # one failing variant must not stop the others
            log(f"sensitivity {name} FAILED: {type(e).__name__}: {e}")
        push_dir("r/sensitivity", out)


def _select(df_tr, cols, model, cfg, seed):
    """Inner random-search CV on a training set (Algorithm 2) -> best params, Platt calibrator."""
    X, y, w = to_frame(df_tr, cols), df_tr["y"].values.astype(int), df_tr["w_comb"].values
    rng = np.random.default_rng(seed)
    pr = float((y == 0).sum() / max(1, y.sum()))
    cands = [sample_space(model, rng, pr) for _ in range(1 if model == "TABPFN" else cfg["n_iter"])]
    splits = list(StratifiedKFold(cfg["inner_k"], shuffle=True, random_state=seed).split(X, y))
    best, bs, boof = None, -1, None
    for p in cands:
        oof = np.zeros(len(y))
        for a, b in splits:
            pipe = make_pipeline(model, p, cols, seed)
            fit_pipeline(pipe, X.iloc[a], y[a])
            oof[b] = pipe.predict_proba(X.iloc[b])[:, 1]
        s = w_auc(y, oof, w)
        if s > bs:
            best, bs, boof = p, s, oof
    cal = Platt().fit(boof, y, w / w.mean())
    pipe = make_pipeline(model, best, cols, seed)
    fit_pipeline(pipe, X, y)
    return pipe, cal, best, bs


def _temporal_one(df, fs, m, cfg, seed):
    cols = FEATURE_SETS[fs]
    tr, te = df[df["cycle"] == "I"].reset_index(drop=True), df[df["cycle"] == "P"].reset_index(drop=True)
    pipe, cal, best, bs = _select(tr, cols, m, cfg, seed)
    p = cal.transform(pipe.predict_proba(to_frame(te, cols))[:, 1])
    return fs, m, seed, p, {k: (v.item() if hasattr(v, "item") else v) for k, v in best.items()}, bs


def stage_temporal(df, out, cfg, n_jobs):
    from joblib import Parallel, delayed
    tc = cfg["temporal"]
    te = df[df["cycle"] == "P"].reset_index(drop=True)
    y, w = te["y"].values.astype(int), te["w_comb"].values
    jobs = [(fs, m, s) for fs in tc["feature_sets"] for m in tc["models"] for s in range(5)]
    res = Parallel(n_jobs=n_jobs)(delayed(_temporal_one)(df, fs, m, cfg, s) for fs, m, s in jobs)
    preds = {}
    rows = []
    for fs, m, s, p, best, bs in res:
        preds[(fs, m, s)] = p
        rows.append({"feature_set": fs, "model": m, "seed": s, "inner_auc_w": bs, "params": best,
                     **all_metrics(y, p, w)})
    # bootstrap of the test cycle (resampling PSUs within strata) for seed-averaged predictions, CS - C
    rng = np.random.default_rng(0)
    clusters = te["cluster_u"].values
    strata = te.groupby("cluster_u")["strata_u"].first()
    by_h = {h: list(g.index) for h, g in strata.groupby(strata)}
    idx_of = {c: np.where(clusters == c)[0] for c in np.unique(clusters)}
    boots = []
    for _ in range(tc["boot"]):
        sel = []
        for h, cl in by_h.items():
            sel.extend(rng.choice(cl, size=len(cl), replace=True))
        boots.append(np.concatenate([idx_of[c] for c in sel]))
    boot_rows = []
    for m in tc["models"]:
        pa = {fs: np.mean([preds[(fs, m, s)] for s in range(5)], axis=0) for fs in tc["feature_sets"]}
        point = {fs: w_auc(y, pa[fs], w) for fs in pa}
        ds, aucs = [], {fs: [] for fs in pa}
        for b in boots:
            if y[b].min() == y[b].max():
                continue
            for fs in pa:
                aucs[fs].append(w_auc(y[b], pa[fs][b], w[b]))
            ds.append(aucs["CS"][-1] - aucs["C"][-1])
        ds = np.array(ds)
        boot_rows.append({"model": m, **{f"auc_{fs}": point[fs] for fs in pa},
                          **{f"auc_{fs}_lo": float(np.percentile(aucs[fs], 2.5)) for fs in pa},
                          **{f"auc_{fs}_hi": float(np.percentile(aucs[fs], 97.5)) for fs in pa},
                          "delta": point["CS"] - point["C"], "delta_lo": float(np.percentile(ds, 2.5)),
                          "delta_hi": float(np.percentile(ds, 97.5)),
                          "p_boot_two_sided": float(min(1.0, 2 * min((ds <= 0).mean(), (ds >= 0).mean())))})
        for fs in pa:
            pd.DataFrame({"SEQN": te["SEQN"], "y": y, "w": w, "p": pa[fs]}).to_csv(
                os.path.join(out, f"temporal_{fs}_{m}_pred.csv.gz"), index=False, float_format="%.6g")
    pd.DataFrame(rows).to_csv(os.path.join(out, "temporal_seeds.csv"), index=False)
    pd.DataFrame(boot_rows).to_csv(os.path.join(out, "temporal_boot.csv"), index=False)
    save_json(os.path.join(out, "temporal_meta.json"), {"n_train": int((df["cycle"] == "I").sum()),
                                                        "cases_train": int(df.loc[df["cycle"] == "I", "y"].sum()),
                                                        "n_test": int(len(te)), "cases_test": int(y.sum()),
                                                        "boot": tc["boot"], "commit": git_commit()})


def stage_final(df, out, cfg, models):
    """Refit each model on the full cohort (CS features) with inner-CV selection; pickles are saved locally."""
    man = {}
    for m in models:
        pipe, cal, best, bs = _select(df, FEATURE_SETS["CS"], m, cfg, seed=2024)
        with open(os.path.join(out, f"final_CS_{m}.pkl"), "wb") as fh:
            pickle.dump({"pipeline": pipe, "platt": (cal.a, cal.b), "params": best, "features": FEATURE_SETS["CS"],
                         "commit": git_commit()}, fh)
        man[m] = {"params": {k: (v.item() if hasattr(v, "item") else v) for k, v in best.items()}, "inner_auc_w": bs}
        log(f"final {m}: inner AUROC {bs:.4f}")
    save_json(os.path.join(out, "final_models.json"), man)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="out")
    ap.add_argument("--config", default="configs/main.yaml")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--quick", action="store_true", help="smoke test: 1 repeat, 3 configs")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    if a.quick:
        cfg.update({"n_iter": 2, "repeats": 1})
        cfg["sensitivity"]["repeats"] = 1
        cfg["temporal"]["boot"] = 50
        cfg["tabpfn"]["repeats"] = 1
    df = load(a.data, "IP")
    dfh = load(a.data, "HIP")
    out = os.path.join(a.out, a.stage)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    if a.stage == "describe":
        stage_describe(df, dfh, out, cfg)
    elif a.stage == "main":
        stage_cv(df, out, cfg, cfg["main"]["feature_sets"], cfg["main"]["models"], cfg["repeats"], a.jobs,
                 push_every=True)
    elif a.stage == "extended":  # 2017-March 2020 only: weekend timing, social jetlag, chronotype
        dp = df[df["cycle"] == "P"].reset_index(drop=True)
        stage_cv(dp, out, cfg, cfg["extended"]["feature_sets"], cfg["extended"]["models"], cfg["repeats"], a.jobs,
                 push_every=True)
    elif a.stage == "tabpfn":
        stage_cv(df, out, cfg, cfg["tabpfn"]["feature_sets"], ["TABPFN"], cfg["tabpfn"]["repeats"],
                 max(1, a.jobs // 4), push_every=True)
    elif a.stage == "sensitivity":
        stage_sensitivity(df, dfh, out, cfg, a.jobs)
    elif a.stage == "temporal":
        stage_temporal(df, out, cfg, a.jobs)
    elif a.stage == "final":
        stage_final(df, out, cfg, cfg["main"]["models"])
    save_json(os.path.join(out, f"_stage_{a.stage}.json"), {"stage": a.stage, "seconds": time.time() - t0,
                                                            "commit": git_commit(), "quick": a.quick,
                })
    push_dir(f"r/{a.stage}", out)


if __name__ == "__main__":
    main()
