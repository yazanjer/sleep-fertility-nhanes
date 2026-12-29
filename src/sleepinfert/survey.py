"""Design-based descriptive statistics and survey-weighted logistic regression.

Variance of weighted means/proportions by Taylor linearisation with strata and PSUs (with-replacement
first-stage approximation, as in NCHS guidance); logistic regression with survey weights and
cluster-robust (PSU-within-stratum) sandwich standard errors.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats


def w_mean_se(x, w, strata, cluster):
    x, w = np.asarray(x, float), np.asarray(w, float)
    m = ~np.isnan(x)
    x, w, strata, cluster = x[m], w[m], np.asarray(strata)[m], np.asarray(cluster)[m]
    W = w.sum()
    mu = np.sum(w * x) / W
    z = w * (x - mu) / W
    d = pd.DataFrame({"z": z, "h": strata, "c": cluster}).groupby(["h", "c"])["z"].sum().reset_index()
    var = 0.0
    for _, g in d.groupby("h"):
        nh = len(g)
        if nh > 1:
            var += nh / (nh - 1) * np.sum((g["z"] - g["z"].mean()) ** 2)
    return float(mu), float(np.sqrt(var)), int(m.sum())


def _svy_logit(y, X, w, strata, cluster):
    """Weighted logistic pseudo-ML; Taylor-linearised (stratified, PSU-clustered) sandwich covariance,
    equivalent to svyglm(family=quasibinomial) under the with-replacement design approximation."""
    y, X, w = np.asarray(y, float), np.asarray(X, float), np.asarray(w, float)
    fit = sm.GLM(y, X, family=sm.families.Binomial(), var_weights=w / w.mean()).fit()
    b = np.asarray(fit.params)
    p = 1 / (1 + np.exp(-X @ b))
    bread = np.linalg.pinv((X * (w * p * (1 - p))[:, None]).T @ X)
    u = X * (w * (y - p))[:, None]
    U = pd.DataFrame(u).groupby([np.asarray(strata), np.asarray(cluster)]).sum()
    meat = np.zeros((X.shape[1], X.shape[1]))
    for h, g in U.groupby(level=0):
        nh = len(g)
        if nh > 1:
            dev = g.values - g.values.mean(axis=0)
            meat += nh / (nh - 1) * dev.T @ dev
    V = bread @ meat @ bread
    se = np.sqrt(np.diag(V))
    # design degrees of freedom = #PSUs - #strata
    ddf = U.shape[0] - len(set(np.asarray(strata)))
    return b, se, V, ddf


def design_logit(df, outcome, terms, weight="w_comb", strata="strata_u", cluster="cluster_u"):
    """Survey-weighted logistic regression with design-based SEs (complete cases). Returns OR table and n."""
    d = df[[outcome, weight, strata, cluster] + list(terms)].dropna()
    X = sm.add_constant(pd.get_dummies(d[list(terms)], drop_first=True, dtype=float))
    b, se, V, ddf = _svy_logit(d[outcome], X.values, d[weight].values, d[strata].values, d[cluster].values)
    tcrit = stats.t.ppf(0.975, ddf)
    pv = 2 * stats.t.sf(np.abs(b / se), ddf)
    res = pd.DataFrame({"OR": np.exp(b), "lo": np.exp(b - tcrit * se), "hi": np.exp(b + tcrit * se), "p": pv},
                       index=X.columns)
    return res, int(len(d))


def table1(df, num_vars, cat_vars, group="y"):
    rows = []
    for v in num_vars:
        r = {"variable": v, "level": ""}
        for gv, lab in [(None, "all"), (0, "no"), (1, "yes")]:
            sub = df if gv is None else df[df[group] == gv]
            mu, se, n = w_mean_se(sub[v], sub["w_comb"], sub["strata_u"], sub["cluster_u"])
            r[f"{lab}_mean"], r[f"{lab}_se"], r[f"{lab}_n"] = mu, se, n
        r["p"] = _p_assoc(df, v, group, categorical=False)
        r["missing_pct"] = float(df[v].isna().mean() * 100)
        rows.append(r)
    for v in cat_vars:
        levels = [lv for lv in df[v].dropna().unique()]
        pv = _p_assoc(df, v, group, categorical=True)
        for lv in sorted(levels, key=str):
            r = {"variable": v, "level": str(lv)}
            for gv, lab in [(None, "all"), (0, "no"), (1, "yes")]:
                sub = df if gv is None else df[df[group] == gv]
                ind = (sub[v] == lv).astype(float).where(sub[v].notna())
                mu, se, n = w_mean_se(ind, sub["w_comb"], sub["strata_u"], sub["cluster_u"])
                r[f"{lab}_mean"], r[f"{lab}_se"], r[f"{lab}_n"] = 100 * mu, 100 * se, int((sub[v] == lv).sum())
            r["p"] = pv
            r["missing_pct"] = float(df[v].isna().mean() * 100)
            rows.append(r)
    return pd.DataFrame(rows)


def _p_assoc(df, v, group, categorical):
    """Design-adjusted Wald F test of association (survey-weighted logistic regression of the outcome on v)."""
    d = df[[group, v, "w_comb", "strata_u", "cluster_u"]].dropna()
    try:
        X = pd.get_dummies(d[[v]], drop_first=True, dtype=float) if categorical else d[[v]].astype(float)
        X = sm.add_constant(X)
        b, se, V, ddf = _svy_logit(d[group], X.values, d["w_comb"].values, d["strata_u"].values,
                                   d["cluster_u"].values)
        k = X.shape[1] - 1
        bb, VV = b[1:], V[1:, 1:]
        W = float(bb @ np.linalg.pinv(VV) @ bb)
        F = W / k * (ddf - k + 1) / ddf
        return float(stats.f.sf(F, k, ddf - k + 1))
    except Exception:
        return float("nan")


def corrected_ttest(a, b, n_train, n_test):
    """Nadeau-Bengio corrected resampled t-test for paired fold-level scores (two-sided)."""
    d = np.asarray(a) - np.asarray(b)
    J = len(d)
    var = np.var(d, ddof=1)
    if var == 0:
        return float(np.mean(d)), float("nan"), 1.0
    t = np.mean(d) / np.sqrt((1 / J + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), df=J - 1)
    return float(np.mean(d)), float(t), float(p)


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * p[i]))
        adj[i] = run
    return adj.tolist()
