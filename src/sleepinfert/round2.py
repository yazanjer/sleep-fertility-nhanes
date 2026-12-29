"""Round 2 driver (pre-specified in docs/ROUND2_PREREG.md, commit 3a38827).

  python -m sleepinfert.round2 --stage data  --raw /workspace/data/raw --out out   # cohort + actigraphy features
  python -m sleepinfert.round2 --stage assoc --out out                             # H1, H2, S1-S5, descriptive
  python -m sleepinfert.round2 --stage cv    --out out                             # H3 (nested CV)
  python -m sleepinfert.round2 --stage h4    --out out                             # H4 (enrichment, net benefit)
Outputs go to <out>/r2/ and are pushed to branch r/r2-<stage>.
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd
import requests
import yaml
from scipy import stats

from . import actigraphy as A
from .features import COVARIATES, FEATURE_SETS
from .nested_cv import run_nested
from .nhanes import build_cycle, download, read_xpt
from .survey import _svy_logit, corrected_ttest, holm, w_mean_se
from .utils import git_commit, log, push_dir, save_json

PAX = ["PAXHR_H", "PAXDAY_H", "PAXHD_H"]
CORE = ["age", "race_eth", "education", "marital", "pir", "bmi", "smoking", "phq7_nosleep"]
SR = ["sleep_dur_wd", "trouble_sleep_dr"]
ACT = A.FEATURES + A.ADJUST + ["cdi"]
SETS = {"C": COVARIATES, "CSR": COVARIATES + SR, "CA": COVARIATES + ACT, "CSRA": COVARIATES + SR + ACT}


# ------------------------------------------------------------------ data
def stage_data(raw, out):
    os.makedirs(raw, exist_ok=True)
    man = download(raw, cycles=("H",))
    for f in PAX:
        dst = os.path.join(raw, f + ".xpt")
        if not os.path.exists(dst):
            u = f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2013/DataFiles/{f}.xpt"
            r = requests.get(u, timeout=600, headers={"User-Agent": "Mozilla/5.0 research-client"})
            r.raise_for_status()
            open(dst, "wb").write(r.content)
            man[f] = {"url": u, "bytes": len(r.content)}
    d = build_cycle(raw, "H")
    d["w_comb"] = d["w_mec"]
    flow = {"all_participants": int(len(d))}
    d = d[(d["female"] == 1) & (d["age"] >= 20) & (d["age"] <= 44)]
    flow["women_20_44"] = int(len(d))
    d = d[d["w_mec"] > 0]
    flow["mec_examined"] = int(len(d))
    d = d[d["rhq074"].isin([1, 2])]
    flow["rhq074_answered"] = int(len(d))
    flow["rhq074_answered_cases"] = int((d["rhq074"] == 1).sum())
    hd = read_xpt(os.path.join(raw, "PAXHD_H.xpt")).reset_index()
    day = read_xpt(os.path.join(raw, "PAXDAY_H.xpt")).reset_index()
    sts = hd.set_index("SEQN")["PAXSTS"]
    d = d[d.index.map(sts) == 1]
    flow["accelerometer_data"] = int(len(d))
    vd = A.valid_days(day)
    d = d.join(vd)
    d = d[d["act_valid_days"] >= A.MIN_VALID]
    flow["valid_days_ge3"] = int(len(d))
    flow["valid_days_ge4"] = int((d["act_valid_days"] >= 4).sum())
    t0 = time.time()
    hr = pd.read_sas(os.path.join(raw, "PAXHR_H.xpt"), format="xport", encoding="latin1")
    hr["SEQN"] = hr["SEQN"].astype(int)
    hr = hr[hr["SEQN"].isin(d.index)]
    H = A.hourly_frame(hr, hd[hd["SEQN"].isin(d.index)])
    feats = A.person_features(H).set_index("SEQN")
    log(f"actigraphy features for {len(feats)} participants in {time.time() - t0:.0f}s")
    d = d.join(feats)
    d["y"] = (d["rhq074"] == 1).astype(int)
    d = A.add_cdi(d.reset_index())
    flow["cases"] = int(d["y"].sum())
    flow["nights_ge3"] = int((d["act_nights"] >= 3).sum())
    flow["weighted_prevalence"] = float(np.average(d["y"], weights=d["w_comb"]))
    flow["missing"] = {c: int(d[c].isna().sum()) for c in ACT}
    os.makedirs(out, exist_ok=True)
    d.to_csv(os.path.join(out, "analytic_r2.csv"), index=False)
    # anonymised hourly raster of 4 randomly drawn participants (data-sample figure; no SEQN, no outcome)
    rng = np.random.default_rng(15)
    pick = rng.choice(d["SEQN"].values, 4, replace=False)
    A.raster_extract(H, pick).to_csv(os.path.join(out, "raster_sample.csv"), index=False)
    # weighted mean 24-h profiles (sleep fraction, activity) per clock hour, all women (no outcome split)
    Hs = H[H["obs"]].copy()
    Hs["sleep_frac"] = Hs["sleep"] / Hs["wear"]
    prof = Hs.groupby(["SEQN", "clock"])[["sleep_frac", "mims_pm"]].mean().reset_index()
    prof.groupby("clock")[["sleep_frac", "mims_pm"]].agg(["mean", "std"]).to_csv(os.path.join(out, "profile24.csv"))
    save_json(os.path.join(out, "cohort_flow_r2.json"), {"flow": flow, "files": man, "commit": git_commit()})
    log(f"round-2 cohort {flow}")


# ------------------------------------------------------------------ association (H1, H2, S1-S5)
def _zscore(d, c, w="w_comb"):
    m = d[c].notna()
    mu = np.average(d.loc[m, c], weights=d.loc[m, w])
    sd = np.sqrt(np.average((d.loc[m, c] - mu) ** 2, weights=d.loc[m, w]))
    return (d[c] - mu) / sd, float(mu), float(sd)


def svy_or(d, expo, adjust, weighted=True):
    cols = ["y", "w_comb", "strata_u", "cluster_u", expo] + adjust
    dd = d[cols].dropna()
    X = pd.get_dummies(dd[[expo] + adjust], drop_first=True, dtype=float)
    X.insert(0, "const", 1.0)
    w = dd["w_comb"].values if weighted else np.ones(len(dd))
    b, se, V, ddf = _svy_logit(dd["y"], X.values, w, dd["strata_u"].values, dd["cluster_u"].values)
    j = list(X.columns).index(expo)
    tcrit = stats.t.ppf(0.975, ddf)
    p = 2 * stats.t.sf(abs(b[j] / se[j]), ddf)
    return {"OR": float(np.exp(b[j])), "lo": float(np.exp(b[j] - tcrit * se[j])),
            "hi": float(np.exp(b[j] + tcrit * se[j])), "p": float(p), "n": int(len(dd)), "cases": int(dd["y"].sum()),
            "ddf": int(ddf)}


def rcs_basis(x, knots):
    """Harrell restricted cubic spline basis (k knots -> k-1 columns incl. linear)."""
    k = np.asarray(knots, float)
    t = k[-1] - k[-2]
    norm = (k[-1] - k[0]) ** 2
    cols = [x]
    for j in range(len(k) - 2):
        v = (np.clip(x - k[j], 0, None) ** 3 - np.clip(x - k[-2], 0, None) ** 3 * (k[-1] - k[j]) / t
             + np.clip(x - k[-1], 0, None) ** 3 * (k[-2] - k[j]) / t) / norm
        cols.append(v)
    return np.column_stack(cols)


def rcs_curve(d, expo, adjust, n_grid=40):
    dd = d[["y", "w_comb", "strata_u", "cluster_u", expo] + adjust].dropna()
    x = dd[expo].values
    kn = np.percentile(x, [5, 35, 65, 95])
    B = rcs_basis(x, kn)
    Z = pd.get_dummies(dd[adjust], drop_first=True, dtype=float).values
    X = np.column_stack([np.ones(len(dd)), B, Z])
    b, se, V, ddf = _svy_logit(dd["y"], X, dd["w_comb"].values, dd["strata_u"].values, dd["cluster_u"].values)
    nb = B.shape[1]
    grid = np.linspace(*np.percentile(x, [2, 98]), n_grid)
    ref = float(np.median(x))
    G = rcs_basis(grid, kn) - rcs_basis(np.array([ref]), kn)
    bb, VV = b[1:1 + nb], V[1:1 + nb, 1:1 + nb]
    lp = G @ bb
    sel = np.sqrt(np.einsum("ij,jk,ik->i", G, VV, G))
    tc = stats.t.ppf(0.975, ddf)
    # overall and non-linearity Wald tests
    W = float(bb @ np.linalg.pinv(VV) @ bb)
    p_overall = float(stats.f.sf(W / nb * (ddf - nb + 1) / ddf, nb, ddf - nb + 1))
    bn, Vn = bb[1:], VV[1:, 1:]
    Wn = float(bn @ np.linalg.pinv(Vn) @ bn)
    k2 = len(bn)
    p_nonlin = float(stats.f.sf(Wn / k2 * (ddf - k2 + 1) / ddf, k2, ddf - k2 + 1))
    return pd.DataFrame({"x": grid, "or": np.exp(lp), "lo": np.exp(lp - tc * sel), "hi": np.exp(lp + tc * sel)}), \
        {"knots": kn.tolist(), "ref": ref, "p_overall": p_overall, "p_nonlinear": p_nonlin, "n": int(len(dd))}


def stage_assoc(out):
    d = pd.read_csv(os.path.join(out, "analytic_r2.csv"))
    sc = {}
    for c in A.FEATURES + ["cdi", "act_mims", "sleep_dur_wd"]:
        d[c + "_z"], mu, sd = _zscore(d, c)
        sc[c] = {"mean_w": mu, "sd_w": sd}
    rows = []
    r = svy_or(d, "cdi_z", CORE)
    rows.append({"hypothesis": "H1", "exposure": "cdi", "model": "primary", **r})
    sec = []
    for c in A.FEATURES:
        sec.append({"hypothesis": "H2", "exposure": c, "model": "adjusted", **svy_or(d, c + "_z", CORE)})
    for s, q in zip(sec, holm([s["p"] for s in sec])):
        s["p_holm"] = q
    rows += sec
    # crude estimates for reference
    for c in ["cdi"] + A.FEATURES:
        rows.append({"hypothesis": "crude", "exposure": c, "model": "crude", **svy_or(d, c + "_z", [])})
    # sensitivity S1-S5 for H1
    sens = {"S1_valid_days_ge4": (d[d["act_valid_days"] >= 4], CORE, True),
            "S2_adjust_mims": (d, CORE + ["act_mims_z"], True),
            "S3_exclude_pregnant": (d[d["pregnant_now"] == 0], CORE, True),
            "S4_adjust_selfreport_sleep": (d, CORE + ["sleep_dur_wd_z"], True),
            "S5_unweighted": (d, CORE, False)}
    for k, (dd, adj, wt) in sens.items():
        rows.append({"hypothesis": "H1-sens", "exposure": "cdi", "model": k, **svy_or(dd, "cdi_z", adj, wt)})
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out, "assoc.csv"), index=False)
    # descriptive: self-report vs actigraphy agreement (weighted)
    m = d["sleep_dur_wd"].notna() & d["act_sleep_dur"].notna()
    diff = (d.loc[m, "sleep_dur_wd"] - d.loc[m, "act_sleep_dur"])
    mu, se, n = w_mean_se(diff, d.loc[m, "w_comb"], d.loc[m, "strata_u"], d.loc[m, "cluster_u"])
    r_p = float(np.corrcoef(d.loc[m, "sleep_dur_wd"], d.loc[m, "act_sleep_dur"])[0, 1])
    r_s = float(stats.spearmanr(d.loc[m, "sleep_dur_wd"], d.loc[m, "act_sleep_dur"]).correlation)
    desc = {"agreement": {"mean_diff_selfreport_minus_act_h": mu, "se": se, "n": n, "pearson_r": r_p,
                          "spearman_r": r_s, "sd_diff": float(diff.std())},
            "scales": sc}
    # weighted descriptive means of features by outcome
    tab = []
    for c in ACT + SR:
        row = {"variable": c}
        for g, lab in [(None, "all"), (0, "no"), (1, "yes")]:
            s = d if g is None else d[d["y"] == g]
            mu, se, n = w_mean_se(s[c], s["w_comb"], s["strata_u"], s["cluster_u"])
            row.update({f"{lab}_mean": mu, f"{lab}_se": se, f"{lab}_n": n})
        tab.append(row)
    pd.DataFrame(tab).to_csv(os.path.join(out, "table_act_weighted.csv"), index=False)
    for c in ["act_sleep_dur", "cdi"]:
        cur, meta = rcs_curve(d, c, CORE)
        cur.to_csv(os.path.join(out, f"rcs_{c}.csv"), index=False)
        desc[f"rcs_{c}"] = meta
    # correlation matrix of objective features (descriptive)
    d[A.FEATURES + ["act_mims", "cdi", "sleep_dur_wd"]].corr(method="spearman").to_csv(
        os.path.join(out, "act_spearman.csv"))
    desc["commit"] = git_commit()
    save_json(os.path.join(out, "assoc_meta.json"), desc)
    log(res.to_string())


# ------------------------------------------------------------------ discrimination (H3)
def stage_cv(out, cfg, n_jobs):
    d = pd.read_csv(os.path.join(out, "analytic_r2.csv"))
    c = dict(cfg)
    c.update({"outcome": "y", "repeats": cfg.get("r2_repeats", 5), "pdp_grid": {}})
    sub = os.path.join(out, "cv")
    os.makedirs(sub, exist_ok=True)
    for fs, cols in SETS.items():
        for m in ["LR", "LGBM", "CAT"]:
            tag = f"{fs}_{m}"
            if os.path.exists(os.path.join(sub, f"{tag}.json")):
                continue
            t0 = time.time()
            summary, preds, _ = run_nested(d, cols, m, c, n_jobs=n_jobs, extras=False)
            summary.update({"feature_set": fs, "commit": git_commit(), "wall_seconds": time.time() - t0})
            save_json(os.path.join(sub, f"{tag}.json"), summary)
            preds.to_csv(os.path.join(sub, f"{tag}_oof.csv.gz"), index=False, float_format="%.6g")
            aucs = [p["cal"]["auc_w"] for p in summary["pooled"]]
            log(f"r2 {tag}: pooled weighted AUROC {np.mean(aucs):.4f} +/- {np.std(aucs, ddof=1):.4f}")
            push_dir("r/r2-cv", sub)
    # H3 tests
    import json
    rows = []
    for a, b, fam in [("CA", "C", "primary"), ("CA", "CSR", "secondary_CA_vs_CSR"),
                      ("CSRA", "CSR", "secondary_CSRA_vs_CSR"), ("CSR", "C", "descriptive_CSR_vs_C")]:
        fam_rows = []
        for m in ["LR", "LGBM", "CAT"]:
            ja = json.load(open(os.path.join(sub, f"{a}_{m}.json")))
            jb = json.load(open(os.path.join(sub, f"{b}_{m}.json")))
            fa = {(f["rep"], f["fold"]): f["metrics_cal"]["auc_w"] for f in ja["folds"]}
            fb = {(f["rep"], f["fold"]): f["metrics_cal"]["auc_w"] for f in jb["folds"]}
            k = sorted(fa)
            dlt, t, p = corrected_ttest([fa[i] for i in k], [fb[i] for i in k], 0.8, 0.2)
            pa = [x["cal"]["auc_w"] for x in ja["pooled"]]
            pb = [x["cal"]["auc_w"] for x in jb["pooled"]]
            fam_rows.append({"family": fam, "a": a, "b": b, "model": m, "auc_a_pooled": float(np.mean(pa)),
                             "auc_a_sd": float(np.std(pa, ddof=1)), "auc_b_pooled": float(np.mean(pb)),
                             "auc_b_sd": float(np.std(pb, ddof=1)), "delta_fold_mean": dlt, "t": t, "p": p})
        for r, q in zip(fam_rows, holm([r["p"] for r in fam_rows])):
            r["p_holm"] = q
        rows += fam_rows
    pd.DataFrame(rows).to_csv(os.path.join(sub, "h3_tests.csv"), index=False)


# ------------------------------------------------------------------ H4: enrichment and net benefit (LR)
def _wq(x, w, q):
    o = np.argsort(x)
    cw = np.cumsum(w[o]) / w.sum()
    return x[o][np.searchsorted(cw, q)]


def _h4_metrics(y, w, pa, pb, thr):
    r = {}
    prev = np.sum(w * y) / w.sum()
    for lab, p in [("CA", pa), ("C", pb)]:
        cut = _wq(p, w, 0.9)
        top = p >= cut
        r[f"enrich_{lab}"] = (np.sum(w[top] * y[top]) / w[top].sum()) / prev
        for t in thr:
            pos = p >= t
            tp = np.sum(w * (pos & (y == 1))) / w.sum()
            fp = np.sum(w * (pos & (y == 0))) / w.sum()
            r[f"nb_{lab}_{t}"] = tp - fp * t / (1 - t)
    r["enrich_diff"] = r["enrich_CA"] - r["enrich_C"]
    for t in thr:
        r[f"nb_diff_{t}"] = r[f"nb_CA_{t}"] - r[f"nb_C_{t}"]
        r[f"nb_all_{t}"] = prev - (1 - prev) * t / (1 - t)
    return r


def stage_h4(out, boot=2000):
    sub = os.path.join(out, "cv")
    d = pd.read_csv(os.path.join(out, "analytic_r2.csv"))
    P = {}
    for fs in ["CA", "C"]:
        o = pd.read_csv(os.path.join(sub, f"{fs}_LR_oof.csv.gz"))
        P[fs] = o.groupby("SEQN")["p_cal"].mean()
    dd = d.set_index("SEQN").loc[P["C"].index]
    y, w = dd["y"].values.astype(int), dd["w_comb"].values
    pa, pb = P["CA"].loc[dd.index].values, P["C"].loc[dd.index].values
    thr = [0.05, 0.10, 0.15, 0.20]
    point = _h4_metrics(y, w, pa, pb, thr)
    rng = np.random.default_rng(0)
    cl = dd["cluster_u"].values
    strata = dd.groupby("cluster_u")["strata_u"].first()
    by_h = {h: list(g.index) for h, g in strata.groupby(strata)}
    idx = {c: np.where(cl == c)[0] for c in np.unique(cl)}
    bs = []
    for _ in range(boot):
        sel = np.concatenate([idx[c] for h, cs in by_h.items() for c in rng.choice(cs, len(cs), replace=True)])
        if y[sel].sum() == 0:
            continue
        bs.append(_h4_metrics(y[sel], w[sel], pa[sel], pb[sel], thr))
    B = pd.DataFrame(bs)
    rows = [{"metric": k, "point": v, "lo": float(B[k].quantile(0.025)), "hi": float(B[k].quantile(0.975))}
            for k, v in point.items()]
    pd.DataFrame(rows).to_csv(os.path.join(out, "h4_clinical.csv"), index=False)
    # decision curve on a fine grid (point estimates)
    grid = np.round(np.arange(0.02, 0.41, 0.01), 2)
    pt = _h4_metrics(y, w, pa, pb, list(grid))
    pd.DataFrame([{"threshold": t, "nb_CA": pt[f"nb_CA_{t}"], "nb_C": pt[f"nb_C_{t}"], "nb_all": pt[f"nb_all_{t}"]}
                  for t in grid]).to_csv(os.path.join(out, "h4_dca.csv"), index=False)
    pd.DataFrame({"SEQN": dd.index, "y": y, "w": w, "p_CA": pa, "p_C": pb}).to_csv(
        os.path.join(out, "h4_preds.csv.gz"), index=False, float_format="%.6g")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="out")
    ap.add_argument("--config", default="configs/main.yaml")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    if a.quick:
        cfg.update({"n_iter": 2, "r2_repeats": 1})
    out = os.path.join(a.out, "r2")
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    if a.stage == "data":
        stage_data(a.raw, out)
    elif a.stage == "assoc":
        stage_assoc(out)
    elif a.stage == "cv":
        stage_cv(out, cfg, a.jobs)
    elif a.stage == "h4":
        stage_h4(out, boot=200 if a.quick else 2000)
    save_json(os.path.join(out, f"_stage_r2_{a.stage}.json"), {"stage": a.stage, "seconds": time.time() - t0,
                                                               "commit": git_commit(), "quick": a.quick,
                })
    push_dir(f"r/r2-{a.stage}", out)


if __name__ == "__main__":
    main()
