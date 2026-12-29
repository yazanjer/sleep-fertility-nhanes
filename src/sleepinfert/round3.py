"""Round 3 (docs/ROUND3_PREREG.md): graded fertility-difficulty outcome G (0/1/2) and sleep exposures.

Survey-weighted proportional-odds (cumulative logit) regression with Taylor-linearised (PSU-within-stratum)
sandwich covariance, plus the separate binary contrasts G=1 vs 0 and G=2 vs 0 (round-1 survey logit).
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy import optimize, stats

from .survey import design_logit, holm, w_mean_se
from .utils import git_commit

CORE = ["age", "race_eth", "education", "marital", "pir", "bmi", "smoking", "phq7_nosleep"]
EXPOSURES = ["short_sleep", "long_sleep", "sj_ge2", "late_mid", "trouble_sleep_dr", "snore_freq3",
             "sleepy_often", "sleep_dur_avg", "abs_social_jetlag"]
FOCUSED = ["short_sleep", "snore_freq3", "late_mid"]


def _sig(z):
    return 1.0 / (1.0 + np.exp(-z))


def _cum(theta, eta, y, K):
    """Upper/lower cumulative probabilities for each observation."""
    th = np.concatenate([[-np.inf], theta, [np.inf]])
    a, b = th[y + 1] - eta, th[y] - eta
    Fa = np.where(np.isinf(a), (a > 0).astype(float), _sig(np.where(np.isinf(a), 0, a)))
    Fb = np.where(np.isinf(b), (b > 0).astype(float), _sig(np.where(np.isinf(b), 0, b)))
    fa = np.where(np.isinf(a), 0.0, Fa * (1 - Fa))
    fb = np.where(np.isinf(b), 0.0, Fb * (1 - Fb))
    return Fa, Fb, fa, fb


def _scores(par, y, X, K):
    """Per-observation score vectors (unweighted) of the cumulative-logit log-likelihood."""
    nt = K - 1
    theta, beta = par[:nt], par[nt:]
    eta = X @ beta
    Fa, Fb, fa, fb = _cum(theta, eta, y, K)
    P = np.clip(Fa - Fb, 1e-300, None)
    S = np.zeros((len(y), len(par)))
    for k in range(nt):
        S[:, k] += np.where(y == k, fa / P, 0.0)       # theta_k is the upper cut for y == k
        S[:, k] -= np.where(y == k + 1, fb / P, 0.0)   # and the lower cut for y == k + 1
    S[:, nt:] = -X * ((fa - fb) / P)[:, None]
    return S, P


def svy_ologit(y, X, w, strata, cluster):
    """Weighted cumulative-logit pseudo-ML; returns beta (no intercept in X), cut-points, design covariance, ddf."""
    y = np.asarray(y, int)
    X = np.asarray(X, float)
    w = np.asarray(w, float)
    wn = w / w.mean()
    K = int(y.max()) + 1
    nt = K - 1
    cum = np.array([np.average(y <= k, weights=wn) for k in range(nt)])
    start = np.concatenate([np.log(cum / (1 - cum)), np.zeros(X.shape[1])])

    def nll(par):
        if np.any(np.diff(par[:nt]) <= 0):
            return 1e12
        _, P = _scores(par, y, X, K)
        return -np.sum(wn * np.log(P))

    def grad(par):
        S, _ = _scores(par, y, X, K)
        return -(S * wn[:, None]).sum(0)

    res = optimize.minimize(nll, start, jac=grad, method="BFGS", options={"gtol": 1e-8, "maxiter": 5000})
    par = res.x
    # bread: numerical Jacobian of the weighted score (raw weights)
    def tot(p):
        S, _ = _scores(p, y, X, K)
        return (S * w[:, None]).sum(0)
    h = 1e-5
    H = np.zeros((len(par), len(par)))
    for j in range(len(par)):
        e = np.zeros(len(par)); e[j] = h
        H[:, j] = (tot(par + e) - tot(par - e)) / (2 * h)
    bread = np.linalg.pinv(-H)
    S, _ = _scores(par, y, X, K)
    U = pd.DataFrame(S * w[:, None]).groupby([np.asarray(strata), np.asarray(cluster)]).sum()
    meat = np.zeros((len(par), len(par)))
    for _, g in U.groupby(level=0):
        nh = len(g)
        if nh > 1:
            dev = g.values - g.values.mean(axis=0)
            meat += nh / (nh - 1) * dev.T @ dev
    V = bread @ meat @ bread
    ddf = U.shape[0] - len(set(np.asarray(strata)))
    return par[nt:], par[:nt], V[nt:, nt:], ddf, bool(res.success)


def design_ologit(df, outcome, terms, weight="w_comb", strata="strata_u", cluster="cluster_u"):
    d = df[[outcome, weight, strata, cluster] + list(terms)].dropna()
    X = pd.get_dummies(d[list(terms)], drop_first=True, dtype=float)
    b, cuts, V, ddf, ok = svy_ologit(d[outcome].values, X.values, d[weight].values, d[strata].values,
                                     d[cluster].values)
    se = np.sqrt(np.diag(V))
    tcrit = stats.t.ppf(0.975, ddf)
    p = 2 * stats.t.sf(np.abs(b / se), ddf)
    res = pd.DataFrame({"OR": np.exp(b), "lo": np.exp(b - tcrit * se), "hi": np.exp(b + tcrit * se), "p": p,
                        "b": b, "se": se}, index=X.columns)
    return res, int(len(d)), ok


def prepare(df):
    d = df.copy()
    d["short_sleep"] = (d["sleep_dur_avg"] < 7).astype(float).where(d["sleep_dur_avg"].notna())
    d["long_sleep"] = (d["sleep_dur_avg"] > 9).astype(float).where(d["sleep_dur_avg"].notna())
    d["sj_ge2"] = (d["abs_social_jetlag"] >= 2).astype(float).where(d["abs_social_jetlag"].notna())
    d["late_mid"] = (d["mid_wd"] >= 9).astype(float).where(d["mid_wd"].notna())
    d["snore_freq3"] = (d["snore_freq"] >= 2).astype(float).where(d["snore_freq"].notna())
    d["sleepy_often"] = (d["daytime_sleepy"] >= 3).astype(float).where(d["daytime_sleepy"].notna())
    g = pd.Series(np.nan, index=d.index)
    g[(d["rhq074"] == 2) & (d["rhq076"] == 2)] = 0
    g[(d["rhq074"] == 1) & (d["rhq076"] == 2)] = 1
    g[d["rhq076"] == 1] = 2
    d["G"] = g
    d["G1v0"] = np.where(d["G"] == 1, 1.0, np.where(d["G"] == 0, 0.0, np.nan))
    d["G2v0"] = np.where(d["G"] == 2, 1.0, np.where(d["G"] == 0, 0.0, np.nan))
    c = pd.Series(np.nan, index=d.index)
    s = d["sleep_dur_avg"]
    c[s < 6] = 0; c[(s >= 6) & (s < 7)] = 1; c[(s >= 7) & (s <= 9)] = 2; c[s > 9] = 3
    d["dur_cat"] = c.map({0: "a_<6", 1: "b_6-7", 2: "0_7-9", 3: "c_>9"})
    return d


def _terms(e, extra=()):
    if e == "short_sleep":
        return [e, "long_sleep"] + CORE + list(extra)
    if e == "long_sleep":
        return [e, "short_sleep"] + CORE + list(extra)
    return [e] + CORE + list(extra)


def _ord_table(d, extra=(), weight="w_comb"):
    rows = []
    for e in EXPOSURES:
        res, n, ok = design_ologit(d, "G", _terms(e, extra), weight=weight)
        r = res.loc[e]
        rows.append({"exposure": e, "OR": r["OR"], "lo": r["lo"], "hi": r["hi"], "p": r["p"], "n": n,
                     "converged": ok})
    t = pd.DataFrame(rows)
    t["p_holm9"] = holm(t["p"].values)
    return t


def run(data_dir, out):
    os.makedirs(out, exist_ok=True)
    df = prepare(pd.read_csv(os.path.join(data_dir, "analytic.csv")))
    info = {"commit": git_commit(), "n": int(df["G"].notna().sum()),
            "counts": {str(int(k)): int(v) for k, v in df["G"].value_counts().sort_index().items()}}
    for k in [0, 1, 2]:
        mu, se, n = w_mean_se((df["G"] == k).astype(float).where(df["G"].notna()), df["w_comb"], df["strata_u"],
                              df["cluster_u"])
        info[f"wprev_G{k}"] = {"prev": mu, "se": se}
    # validation: K = 2 ordinal fit must reproduce the binary survey logit
    rb, _ = design_logit(df, "y", _terms("snore_freq3"))
    ro, _, _ = design_ologit(df.assign(yy=df["y"]), "yy", _terms("snore_freq3"))
    info["validation_binary_vs_ordinal"] = {"OR_logit": float(rb.loc["snore_freq3", "OR"]),
                                            "OR_ologit": float(ro.loc["snore_freq3", "OR"]),
                                            "p_logit": float(rb.loc["snore_freq3", "p"]),
                                            "p_ologit": float(ro.loc["snore_freq3", "p"])}
    # H1 primary
    h1 = _ord_table(df)
    h1.to_csv(os.path.join(out, "h1_ordinal_adjusted.csv"), index=False)
    # crude ordinal (descriptive)
    rows = []
    for e in EXPOSURES:
        terms = [e, "long_sleep"] if e == "short_sleep" else ([e, "short_sleep"] if e == "long_sleep" else [e])
        res, n, ok = design_ologit(df, "G", terms)
        r = res.loc[e]
        rows.append({"exposure": e, "OR": r["OR"], "lo": r["lo"], "hi": r["hi"], "p": r["p"], "n": n})
    pd.DataFrame(rows).to_csv(os.path.join(out, "ordinal_crude.csv"), index=False)
    # H2 focused family
    h2 = h1[h1["exposure"].isin(FOCUSED)].copy()
    h2["p_holm3"] = holm(h2["p"].values)
    h2.to_csv(os.path.join(out, "h2_focused.csv"), index=False)
    # H3 binary contrasts
    rows = []
    for e in EXPOSURES:
        for oc in ["G1v0", "G2v0"]:
            res, n = design_logit(df, oc, _terms(e))
            r = res.loc[e]
            rows.append({"exposure": e, "contrast": oc, "OR": r["OR"], "lo": r["lo"], "hi": r["hi"], "p": r["p"],
                         "n": n, "cases": int(df.loc[df[oc].notna(), oc].sum())})
    h3 = pd.DataFrame(rows)
    h3.to_csv(os.path.join(out, "h3_contrasts.csv"), index=False)
    # H4 dose-response
    res, n, ok = design_ologit(df, "G", ["dur_cat"] + CORE)
    dr = res[res.index.str.startswith("dur_cat")].copy()
    dr.to_csv(os.path.join(out, "h4_duration_categories.csv"))
    d4 = df[df["dur_cat"].isin(["a_<6", "b_6-7", "0_7-9"])].copy()
    d4["dur_score"] = d4["dur_cat"].map({"a_<6": 5.5, "b_6-7": 6.5, "0_7-9": 8.0})
    rt, nt_, _ = design_ologit(d4, "G", ["dur_score"] + CORE)
    info["h4_trend_per_hour"] = {"OR": float(rt.loc["dur_score", "OR"]), "lo": float(rt.loc["dur_score", "lo"]),
                                 "hi": float(rt.loc["dur_score", "hi"]), "p": float(rt.loc["dur_score", "p"]),
                                 "n": nt_}
    # sensitivity
    sens = {}
    sens["S1_excl_pregnant"] = _ord_table(df[df["pregnant_now"] == 0])
    sens["S2_unweighted"] = _ord_table(df.assign(w_one=1.0), weight="w_one")
    sens["S3_adj_ever_pregnant"] = _ord_table(df, extra=("ever_pregnant",))
    sens["S4_partnered"] = _ord_table(df[df["marital"] == "Married/partner"])
    for k, t in sens.items():
        t.to_csv(os.path.join(out, f"sens_{k}.csv"), index=False)
    with open(os.path.join(out, "round3_info.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(json.dumps(info, indent=1))
    print(h1.round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run(a.data, a.out)
