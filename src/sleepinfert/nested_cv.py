"""Repeated nested cross-validation (Algorithms 1-3 of the paper).

Outer loop: R repeats x K-fold stratified CV (performance estimation).
Inner loop: k-fold stratified CV on the outer-training part only: random search over the model's space,
selection by survey-weighted AUROC of pooled inner out-of-fold predictions, Platt recalibration fitted on the
same inner out-of-fold predictions. Imputation, scaling and encoding are refitted inside every fit.
"""
from __future__ import annotations

import os
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold

from .features import COV_CAT, SLEEP_GROUPS, FEATURE_SETS, SLEEP_EXT as SLEEP, to_frame
from .models import Platt, all_metrics, fit_pipeline, make_pipeline, sample_space, w_auc

warnings.filterwarnings("ignore")


def _source_of(names, cols):
    """Map transformed column names back to source columns (one-hot levels and missing indicators summed)."""
    out = []
    for n in names:
        src = None
        if n.startswith("missingindicator_"):
            src = n[len("missingindicator_"):]
        elif n in cols:
            src = n
        else:
            for c in COV_CAT:
                if n.startswith(c + "_"):
                    src = c
                    break
        out.append(src if src in cols else None)
    return out


def tree_shap(pipe, X, model):
    prep, clf = pipe.named_steps["prep"], pipe.named_steps["clf"]
    Xt = prep.transform(X)
    if model == "LGBM":
        contrib = clf.predict(Xt, pred_contrib=True)
    elif model == "XGB":
        import xgboost as xgb
        contrib = clf.get_booster().predict(xgb.DMatrix(Xt), pred_contribs=True)
    elif model == "CAT":
        from catboost import Pool
        contrib = clf.get_feature_importance(Pool(Xt), type="ShapValues")
    else:
        return None
    contrib = np.asarray(contrib)[:, :-1]  # drop bias column
    names = list(prep.get_feature_names_out())
    src = _source_of(names, list(X.columns))
    agg = pd.DataFrame(0.0, index=X.index, columns=list(X.columns))
    for j, s in enumerate(src):
        if s is not None:
            agg[s] += contrib[:, j]
    return agg


def _predict(pipe, X):
    return pipe.predict_proba(X)[:, 1]


def outer_task(df, cols, model, rep, fold, tr, te, cfg, extras):
    t0 = time.time()
    seed = 1000 * rep + fold
    rng = np.random.default_rng(seed)
    X, y = to_frame(df, cols), df[cfg["outcome"]].values.astype(int)
    w = df["w_comb"].values.astype(float)
    Xtr, ytr, wtr = X.iloc[tr], y[tr], w[tr]
    wfit = wtr / wtr.mean() if cfg.get("weight_train") else None
    pos_ratio = float((ytr == 0).sum() / max(1, (ytr == 1).sum()))
    n_iter = 1 if model == "TABPFN" else cfg["n_iter"]
    cands = [sample_space(model, rng, pos_ratio) for _ in range(n_iter)]
    inner = StratifiedKFold(cfg["inner_k"], shuffle=True, random_state=seed)
    isplits = list(inner.split(Xtr, ytr))
    best, best_score, best_oof, scores = None, -np.inf, None, []
    for ci, params in enumerate(cands):
        oof = np.zeros(len(tr))
        for itr, iva in isplits:
            p = make_pipeline(model, params, cols, seed, cfg.get("imputer", "median"))
            fit_pipeline(p, Xtr.iloc[itr], ytr[itr], None if wfit is None else wfit[itr])
            oof[iva] = _predict(p, Xtr.iloc[iva])
        sc = w_auc(ytr, oof, wtr)
        scores.append(sc)
        if sc > best_score:
            best, best_score, best_oof = params, sc, oof
    cal = Platt().fit(best_oof, ytr, wtr / wtr.mean())
    pipe = make_pipeline(model, best, cols, seed, cfg.get("imputer", "median"))
    fit_pipeline(pipe, Xtr, ytr, wfit)
    Xte = X.iloc[te]
    p_raw = _predict(pipe, Xte)
    p_cal = cal.transform(p_raw)
    res = {"rep": rep, "fold": fold, "seed": seed, "params": {k: (v.item() if hasattr(v, "item") else v)
                                                              for k, v in best.items()},
           "inner_auc_w": best_score, "inner_scores": scores,
           "metrics_raw": all_metrics(y[te], p_raw, w[te]), "metrics_cal": all_metrics(y[te], p_cal, w[te]),
           "platt": [cal.a, cal.b]}
    pred = pd.DataFrame({"SEQN": df["SEQN"].values[te], "rep": rep, "fold": fold, "y": y[te], "w": w[te],
                         "p_raw": p_raw, "p_cal": p_cal})
    extra = {}
    if extras and rep == 0:
        # grouped permutation importance (weighted AUROC drop, 5 permutations)
        groups = {g: [c for c in v if c in cols] for g, v in SLEEP_GROUPS.items()}
        groups["all_sleep"] = [c for c in SLEEP if c in cols]
        groups["covariates"] = [c for c in cols if c not in SLEEP]
        base = w_auc(y[te], p_raw, w[te])
        pi = {}
        prng = np.random.default_rng(seed + 7)
        for g, gc in groups.items():
            if not gc:
                continue
            drops = []
            for _ in range(5):
                Xp = Xte.copy()
                perm = prng.permutation(len(Xp))
                Xp[gc] = Xp[gc].values[perm]
                drops.append(base - w_auc(y[te], _predict(pipe, Xp), w[te]))
            pi[g] = drops
        extra["perm"] = pi
        # partial dependence of the recalibrated probability on each sleep feature (survey-weighted average)
        pdp = {}
        for c in [c for c in SLEEP if c in cols]:
            grid = cfg["pdp_grid"].get(c)
            if grid is None:
                continue
            vals = []
            for gv in grid:
                Xg = Xte.copy()
                Xg[c] = gv
                vals.append(float(np.average(cal.transform(_predict(pipe, Xg)), weights=w[te])))
            pdp[c] = vals
        extra["pdp"] = pdp
        sh = tree_shap(pipe, Xte, model)
        if sh is not None:
            sh.insert(0, "SEQN", df["SEQN"].values[te])
            extra["shap"] = sh
    res["seconds"] = time.time() - t0
    return res, pred, extra


def run_nested(df, fs, model, cfg, n_jobs, extras=False):
    cols = FEATURE_SETS[fs] if isinstance(fs, str) else list(fs)
    y = df[cfg["outcome"]].values.astype(int)
    tasks = []
    for rep in range(cfg["repeats"]):
        skf = StratifiedKFold(cfg["outer_k"], shuffle=True, random_state=rep)
        for fold, (tr, te) in enumerate(skf.split(np.zeros(len(y)), y)):
            tasks.append((rep, fold, tr, te))
    out = Parallel(n_jobs=n_jobs, verbose=0)(
        delayed(outer_task)(df, cols, model, r, f, tr, te, cfg, extras) for r, f, tr, te in tasks)
    folds = [o[0] for o in out]
    preds = pd.concat([o[1] for o in out], ignore_index=True)
    perm, pdp, shap = {}, {}, []
    for o in out:
        e = o[2]
        if not e:
            continue
        for g, v in e.get("perm", {}).items():
            perm.setdefault(g, []).extend(v)
        for c, v in e.get("pdp", {}).items():
            pdp.setdefault(c, []).append(v)
        if "shap" in e:
            shap.append(e["shap"])
    # pooled out-of-fold metrics per repeat
    pooled = []
    for rep, g in preds.groupby("rep"):
        pooled.append({"rep": int(rep), "raw": all_metrics(g["y"].values, g["p_raw"].values, g["w"].values),
                       "cal": all_metrics(g["y"].values, g["p_cal"].values, g["w"].values)})
    summary = {"feature_set": fs if isinstance(fs, str) else "custom", "model": model, "n_features": len(cols),
               "folds": folds, "pooled": pooled,
               "perm": perm, "pdp": {c: np.mean(v, axis=0).tolist() for c, v in pdp.items()},
               "pdp_grid": {c: cfg["pdp_grid"][c] for c in pdp}}
    return summary, preds, (pd.concat(shap) if shap else None)


def pdp_grids(df):
    g = {}
    for c in SLEEP:
        if c in df and df[c].notna().sum() > 50 and df[c].nunique() > 2:
            lo, hi = np.nanpercentile(df[c], [2, 98])
            if df[c].nunique() <= 6:
                g[c] = sorted(float(v) for v in df[c].dropna().unique())
            else:
                g[c] = np.round(np.linspace(lo, hi, 15), 3).tolist()
    return g
