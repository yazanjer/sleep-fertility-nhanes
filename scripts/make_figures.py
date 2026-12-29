"""Figures for the manuscript, drawn only from collected run outputs in results/.

  python scripts/make_figures.py            # writes paper/figures/fig*.png (300 dpi) and .pdf
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from sleepinfert.features import LABELS  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
R = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "paper", "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
                     "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 6.8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300, "pdf.fonttype": 42})
# muted, print-safe palette
C = {"LR": "#4C6A92", "RF": "#8C7853", "XGB": "#A65E5E", "LGBM": "#5E8C6A", "CAT": "#7A5C8E", "TABPFN": "#B08B3E",
     "no": "#7F8FA6", "yes": "#B5654A", "grey": "#9A9A9A"}
NAMES = {"LR": "Logistic regression", "RF": "Random forest", "XGB": "XGBoost", "LGBM": "LightGBM",
         "CAT": "CatBoost", "TABPFN": "TabPFN"}


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def jload(p):
    return json.load(open(os.path.join(R, p)))


def oof(stage, tag, rep=0):
    d = pd.read_csv(os.path.join(R, stage, f"{tag}_oof.csv.gz"))
    return d[d["rep"] == rep]


# ------------------------------------------------------------------ Fig 1 architecture
def fig_architecture():
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec="#444444",
                                    lw=0.7))
        ax.text(x + w / 2, y + h - 2.0, title, ha="center", va="top", fontsize=7.4, fontweight="bold")
        ax.text(x + w / 2, y + h - 5.4, body, ha="center", va="top", fontsize=6.2, linespacing=1.25)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=8, lw=0.8, color="#333333"))

    fc1, fc2, fc3, fc4 = "#E8EDF3", "#EEF0E6", "#F3EBE4", "#ECE6F0"
    box(1, 40, 22, 20, "(A) Data acquisition",
        "NHANES public-use XPT files\nDEMO, RHQ, SLQ, BMX, SMQ,\nALQ, DPQ, DIQ, PAQ\ncycles 2015-16 (I),\n2017-Mar 2020 (P); 2013-14 (H)", fc1)
    box(26, 40, 22, 20, "(B) Cohort and features",
        "women 20-44 y, RHQ074 answered\nweekday/weekend sleep duration, timing,\nmidpoint, social jetlag, chronotype (Eq. 1-5),\nsymptoms; covariates;\ncombined MEC weights (Eq. 6)", fc1)
    box(51, 40, 22, 20, "(C) Outer loop (Alg. 1)",
        "5 repeats x 5-fold stratified CV\nfeature sets C, S, CS (+ SX, CSX)\nouter test fold never used\nfor any fitting step", fc2)
    box(76, 40, 23, 20, "(D) Inner loop (Alg. 2)",
        "3-fold CV on outer-train only\nmedian imputation + indicators,\none-hot encoding, scaling\nrandom search (12 configs)\nselection by weighted AUROC", fc2)
    box(76, 13, 23, 22, "(E) Models",
        "logistic regression (L2)\nrandom forest\nXGBoost, LightGBM\nCatBoost\nTabPFN (optional)\nPlatt recalibration (Eq. 11)", fc3)
    box(51, 13, 22, 22, "(F) Evaluation (Alg. 3)",
        "survey-weighted AUROC, AUPRC,\nBrier, calibration slope and\nintercept, ECE (Eq. 7-10)\ncorrected resampled t-test\n+ Holm; decision curves", fc4)
    box(26, 13, 22, 22, "(G) Explanation",
        "TreeSHAP on outer test folds\npartial dependence (weighted)\ngrouped permutation\nimportance of sleep groups", fc4)
    box(1, 13, 22, 22, "(H) Robustness",
        "temporal validation I -> P\n(PSU bootstrap)\nsecondary outcome RHQ076\nweighted training, MICE,\ncomplete cases, H+I+P", fc4)
    box(1, 0.5, 98, 9.5, "", "", "#F7F7F7")
    ax.text(50, 6.6, "Design-based statistics (Taylor linearisation over strata and PSUs): weighted prevalence, Table 1,\n"
            "survey-weighted logistic regression of the outcome on sleep exposures (Table 4)",
            ha="center", va="center", fontsize=6.0)
    ax.text(50, 2.6, "Artefacts: per-fold metrics, out-of-fold predictions, SHAP values -> GitHub r/* branches; "
            "final pipelines saved", ha="center", va="center", fontsize=6.4, color="#333333")
    arrow(23.6, 50, 25.4, 50)
    arrow(48.6, 50, 50.4, 50)
    arrow(73.6, 50, 75.4, 50)
    arrow(87.5, 39.4, 87.5, 35.6)
    arrow(75.4, 24, 73.6, 24)
    arrow(50.4, 24, 48.6, 24)
    arrow(25.4, 24, 23.6, 24)
    arrow(62, 39.4, 62, 35.6)
    save(fig, "fig1_architecture")


# ------------------------------------------------------------------ Fig 2 data samples
def wkde(x, w, grid, bw):
    x, w = np.asarray(x), np.asarray(w)
    m = ~np.isnan(x)
    x, w = x[m], w[m] / w[m].sum()
    return (w[None, :] * stats.norm.pdf((grid[:, None] - x[None, :]) / bw) / bw).sum(axis=1)


def fig_data():
    df = pd.read_csv(os.path.join(R, "data", "analytic.csv"))
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.4))
    lab = {0: "No infertility history", 1: "Infertility history (RHQ074)"}
    # (a) weekday sleep duration
    ax = axs[0, 0]
    bins = np.arange(2.5, 14.6, 1.0)
    for y in (0, 1):
        s = df[df["y"] == y]
        h, _ = np.histogram(s["sleep_dur_wd"], bins=bins, weights=s["w_comb"])
        ax.step(bins[:-1] + 0.5, 100 * h / h.sum(), where="mid", color=C["yes" if y else "no"], lw=1.2,
                label=f"{lab[y]} (n={len(s)})")
    ax.set_xlabel("Weekday sleep duration (h)")
    ax.set_ylabel("Weighted % of group")
    ax.set_title("(a) Sleep duration, weekdays")
    # (b) weekday midpoint
    ax = axs[0, 1]
    grid = np.linspace(4, 14, 200)
    for y in (0, 1):
        s = df[df["y"] == y]
        ax.plot(grid + 18 - 24, wkde(s["mid_wd"], s["w_comb"], grid, 0.45), color=C["yes" if y else "no"], lw=1.2)
    ax.set_xlabel("Weekday sleep midpoint (clock h)")
    ax.set_ylabel("Weighted density")
    ax.set_title("(b) Sleep midpoint, weekdays")
    ax.set_xticks([-2, 0, 2, 4, 6, 8])
    ax.set_xticklabels(["22:00", "00:00", "02:00", "04:00", "06:00", "08:00"])
    # (c) bedtime / wake time scatter of individual participants (sample)
    ax = axs[0, 2]
    rng = np.random.default_rng(0)
    for y in (0, 1):
        s = df[(df["y"] == y)].dropna(subset=["bedtime_wd_c", "waketime_wd"])
        s = s.iloc[rng.permutation(len(s))[:250 if y == 0 else 150]]
        jit = rng.uniform(-0.12, 0.12, (len(s), 2))
        ax.scatter(s["bedtime_wd_c"] + 18 - 24 + jit[:, 0], s["waketime_wd"] + jit[:, 1], s=4, alpha=0.55,
                   color=C["yes" if y else "no"], lw=0)
    ax.set_xlim(-4, 6)
    ax.set_ylim(2, 13)
    ax.set_xlabel("Weekday bedtime (h relative to midnight)")
    ax.set_ylabel("Weekday wake time (clock h)")
    ax.set_title("(c) Individual bed/wake times")
    # (d) snoring frequency
    ax = axs[1, 0]
    cats = [0, 1, 2, 3]
    names = ["Never", "Rarely", "Occas.", "Freq."]
    for k, y in enumerate((0, 1)):
        s = df[(df["y"] == y) & df["snore_freq"].notna()]
        pct = [100 * s.loc[s["snore_freq"] == c, "w_comb"].sum() / s["w_comb"].sum() for c in cats]
        ax.bar(np.arange(4) + (k - 0.5) * 0.38, pct, width=0.36, color=C["yes" if y else "no"])
    ax.set_xticks(range(4))
    ax.set_xticklabels(names)
    ax.set_ylabel("Weighted % of group")
    ax.set_title("(d) Snoring frequency")
    # (e) daytime sleepiness
    ax = axs[1, 1]
    cats = [0, 1, 2, 3, 4]
    for k, y in enumerate((0, 1)):
        s = df[(df["y"] == y) & df["daytime_sleepy"].notna()]
        pct = [100 * s.loc[s["daytime_sleepy"] == c, "w_comb"].sum() / s["w_comb"].sum() for c in cats]
        ax.bar(np.arange(5) + (k - 0.5) * 0.38, pct, width=0.36, color=C["yes" if y else "no"])
    ax.set_xticks(range(5))
    ax.set_xticklabels(["Never", "Rarely", "Some-\ntimes", "Often", "Almost\nalways"], fontsize=6)
    ax.set_title("(e) Daytime sleepiness")
    # (f) social jetlag (P only)
    ax = axs[1, 2]
    p = df[df["cycle"] == "P"]
    grid = np.linspace(-4, 6, 200)
    for y in (0, 1):
        s = p[p["y"] == y]
        ax.plot(grid, wkde(s["social_jetlag"], s["w_comb"], grid, 0.35), color=C["yes" if y else "no"], lw=1.2)
    ax.axvline(0, color=C["grey"], lw=0.6, ls=":")
    ax.set_xlabel("Social jetlag (h, weekend - weekday midpoint)")
    ax.set_ylabel("Weighted density")
    ax.set_title("(f) Social jetlag (2017-2020 only)")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, fontsize=7)
    save(fig, "fig2_data_samples")


# ------------------------------------------------------------------ Fig 3 ROC / PR
def models_available(stage, fs):
    out = []
    for m in ["LR", "RF", "XGB", "LGBM", "CAT", "TABPFN"]:
        for st in (stage, "tabpfn"):
            if os.path.exists(os.path.join(R, st, f"{fs}_{m}_oof.csv.gz")):
                out.append((st, m))
                break
    return out


def fig_roc():
    perf = pd.read_csv(os.path.join(R, "summary", "performance.csv"))
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5))
    for st, m in models_available("main", "CS"):
        d = oof(st, f"CS_{m}")
        fpr, tpr, _ = roc_curve(d["y"], d["p_cal"], sample_weight=d["w"])
        a = perf[(perf.analysis == "main_IP") & (perf.feature_set == "CS") & (perf.model == m)]["auc_w_mean"].iloc[0]
        axs[0].plot(fpr, tpr, color=C[m], lw=1.0, label=f"{NAMES[m]} {a:.3f}")
        pr, rc, _ = precision_recall_curve(d["y"], d["p_cal"], sample_weight=d["w"])
        axs[1].plot(rc, pr, color=C[m], lw=1.0)
    axs[0].plot([0, 1], [0, 1], color=C["grey"], lw=0.6, ls=":")
    axs[0].set_xlabel("1 - specificity (weighted)")
    axs[0].set_ylabel("Sensitivity (weighted)")
    axs[0].set_title("(a) ROC, covariates + sleep (CS)")
    axs[0].legend(frameon=False, loc="lower right", title="mean weighted AUROC", title_fontsize=6)
    prev = perf[(perf.analysis == "main_IP")]["prev_w"].iloc[0]
    axs[1].axhline(prev, color=C["grey"], lw=0.6, ls=":")
    axs[1].text(0.5, prev - 0.012, f"weighted prevalence {prev:.3f}", ha="center", va="top", fontsize=6, color="#555555")
    axs[1].set_xlabel("Recall (weighted)")
    axs[1].set_ylabel("Precision (weighted)")
    axs[1].set_title("(b) Precision-recall, CS")
    axs[1].set_ylim(0, 0.6)
    # (c) AUROC by feature set and model
    ax = axs[2]
    sets = ["S", "C", "CS"]
    ms = [m for m in ["LR", "RF", "XGB", "LGBM", "CAT", "TABPFN"] if
          ((perf.analysis == "main_IP") & (perf.model == m)).any()]
    for i, m in enumerate(ms):
        for j, fs in enumerate(sets):
            r = perf[(perf.analysis == "main_IP") & (perf.feature_set == fs) & (perf.model == m)]
            if len(r):
                x = j + (i - (len(ms) - 1) / 2) * 0.13
                ax.errorbar(x, r["auc_w_mean"].iloc[0], yerr=r["auc_w_sd"].iloc[0], fmt="o", ms=2.8, color=C[m],
                            lw=0.8, capsize=1.5, label=NAMES[m] if j == 0 else None)
    ax.axhline(0.5, color=C["grey"], lw=0.6, ls=":")
    ax.set_xticks(range(3))
    ax.set_xticklabels(["Sleep only (S)", "Covariates (C)", "C + sleep (CS)"], fontsize=6.5)
    ax.set_ylabel("Weighted AUROC (mean +/- SD, 5 repeats)")
    ax.set_title("(c) Discrimination by feature set")
    ax.legend(frameon=False, fontsize=5.6, loc="lower right")
    fig.tight_layout()
    save(fig, "fig3_discrimination")


# ------------------------------------------------------------------ Fig 4 incremental value forest
def fig_forest():
    T = pd.read_csv(os.path.join(R, "summary", "tests.csv"))
    rows = []

    def ci(r):
        se = abs(r["delta_auc_w"] / r["t"]) if r["t"] not in (0, np.nan) and np.isfinite(r["t"]) and r["t"] != 0 else 0
        q = stats.t.ppf(0.975, r["n_folds"] - 1)
        return r["delta_auc_w"] - q * se, r["delta_auc_w"] + q * se

    groups = [("main_IP", "CS vs C", "2015-2020, CS - C"), ("extended_P", "CS vs C", "2017-2020, CS - C"),
              ("extended_P", "CSX vs C", "2017-2020, CSX - C")]
    for a, comp, lab in groups:
        for _, r in T[(T.analysis == a) & (T.comparison == comp)].iterrows():
            lo, hi = ci(r)
            rows.append((lab, NAMES[r["model"]], r["delta_auc_w"], lo, hi, r["p_holm"]))
    tb = os.path.join(R, "temporal", "temporal_boot.csv")
    if os.path.exists(tb):
        for _, r in pd.read_csv(tb).iterrows():
            rows.append(("Temporal I -> P, CS - C", NAMES[r["model"]], r["delta"], r["delta_lo"], r["delta_hi"],
                         r["p_boot_two_sided"]))
    sens = T[T.analysis.str.startswith("sens_")]
    SL = {"outcome_rhq076": "Outcome RHQ076", "exclude_pregnant": "Exclude pregnant", "complete_case": "Complete cases",
          "weighted_training": "Weighted training", "iterative_imputation": "Iterative imputation",
          "age_30_44": "Age 30-44 y", "cycles_HIP_harmonised": "H+I+P harmonised"}
    n = len(rows)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 0.15 * n + 1.0), gridspec_kw={"width_ratios": [1.55, 1]})
    ylabels = []
    prev = None
    y = n
    for g, m, d, lo, hi, p in rows:
        y -= 1
        col = C[[k for k, v in NAMES.items() if v == m][0]]
        ax.plot([lo, hi], [y, y], color=col, lw=1.0)
        ax.plot(d, y, "o", ms=3, color=col)
        ax.text(0.082, y, f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}] p" + (f"={p:.2f}" if p >= 0.01 else f"={p:.3f}" if p >= 0.001 else "<0.001"), va="center", fontsize=5.4)
        ylabels.append((y, (g + "  |  " if g != prev else "") + m))
        prev = g
    ax.axvline(0, color="#555555", lw=0.6)
    ax.set_yticks([t[0] for t in ylabels])
    ax.set_yticklabels([t[1] for t in ylabels], fontsize=5.6)
    ax.set_xlim(-0.04, 0.08)
    ax.set_xlabel("Change in weighted AUROC (95% CI)")
    ax.set_title("(a) Main, extended and temporal analyses (p: Holm / bootstrap)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    variants = [v for v in SL if ("sens_" + v) in set(sens.analysis)]
    ms = ["LR", "RF", "XGB", "LGBM", "CAT"]
    for i, v in enumerate(variants):
        yb = len(variants) - 1 - i
        for k, m in enumerate(ms):
            r = sens[(sens.analysis == "sens_" + v) & (sens.model == m)]
            if not len(r):
                continue
            r = r.iloc[0]
            lo, hi = ci(r)
            yy = yb + (k - 2) * 0.14
            bx.plot([lo, hi], [yy, yy], color=C[m], lw=0.9)
            bx.plot(r["delta_auc_w"], yy, "o", ms=2.6, color=C[m], label=NAMES[m] if i == 0 else None)
        mh = sens[sens.analysis == "sens_" + v].p_holm.min()
        bx.text(0.118, yb, f"min p={mh:.2f}", va="center", ha="right", fontsize=5.4)
    bx.axvline(0, color="#555555", lw=0.6)
    bx.set_yticks(range(len(variants)))
    bx.set_yticklabels([SL[v] for v in variants][::-1], fontsize=6.2)
    bx.set_ylim(-0.6, len(variants) - 0.4)
    bx.set_xlim(-0.045, 0.12)
    bx.set_xlabel("Change in weighted AUROC (95% CI)")
    bx.set_title("(b) Sensitivity analyses (CS - C)")
    bx.legend(frameon=False, fontsize=5.6, loc="lower right", bbox_to_anchor=(1.0, -0.26), ncol=3)
    bx.spines["left"].set_visible(False)
    bx.tick_params(axis="y", length=0)
    fig.tight_layout()
    save(fig, "fig4_incremental_value")


# ------------------------------------------------------------------ Fig 5 calibration + DCA
def wcal(y, p, w, bins=10):
    q = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(q, p, side="right") - 1, 0, bins - 1)
    xs, ys = [], []
    for b in range(bins):
        mk = idx == b
        if mk.sum() > 5:
            xs.append(np.average(p[mk], weights=w[mk]))
            ys.append(np.average(y[mk], weights=w[mk]))
    return np.array(xs), np.array(ys)


def net_benefit(y, p, w, th):
    W = w.sum()
    tp = np.array([w[(p >= t) & (y == 1)].sum() / W for t in th])
    fp = np.array([w[(p >= t) & (y == 0)].sum() / W for t in th])
    return tp - fp * th / (1 - th)


def best_model(fs, analysis="main_IP", pool=("XGB", "LGBM", "CAT", "RF", "LR")):
    perf = pd.read_csv(os.path.join(R, "summary", "performance.csv"))
    p = perf[(perf.analysis == analysis) & (perf.feature_set == fs) & perf.model.isin(pool)]
    return p.sort_values("auc_w_mean").iloc[-1]["model"]


def fig_calibration():
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5))
    bm = best_model("CS")
    d = oof("main", f"CS_{bm}")
    lr = oof("main", "CS_LR")
    for ax, (dd, m) in zip(axs[:2], [(lr, "LR"), (d, bm)]):
        y, w = dd["y"].values, dd["w"].values
        for col, lab, ls in [("p_raw", "before recalibration", "--"), ("p_cal", "after Platt (inner OOF)", "-")]:
            x, o = wcal(y, dd[col].values, w)
            ax.plot(x, o, ls, marker="o", ms=2.5, color=C[m], lw=1.0, label=lab)
        ax.plot([0, 0.45], [0, 0.45], color=C["grey"], lw=0.6, ls=":")
        ax.set_xlim(0, 0.45)
        ax.set_ylim(0, 0.45)
        ax.set_xlabel("Predicted risk (weighted decile mean)")
        ax.set_ylabel("Observed proportion (weighted)")
        ax.legend(frameon=False, loc="upper left")
    axs[0].set_title("(a) Calibration, logistic regression (CS)")
    axs[1].set_title(f"(b) Calibration, {NAMES[bm]} (CS)")
    ax = axs[2]
    th = np.linspace(0.05, 0.35, 61)
    y, w = d["y"].values, d["w"].values
    prev = np.average(y, weights=w)
    ax.plot(th, prev - (1 - prev) * th / (1 - th), color=C["grey"], lw=0.8, ls="--", label="treat all")
    ax.axhline(0, color="#555555", lw=0.6, label="treat none")
    bc = best_model("C")
    for fs, m, ls in [("C", bc, ":"), ("CS", bm, "-")]:
        dd = oof("main", f"{fs}_{m}")
        ax.plot(th, net_benefit(dd["y"].values, dd["p_cal"].values, dd["w"].values, th), ls,
                color=C[m] if fs == "CS" else "#333333", lw=1.1,
                label=f"{NAMES[m]} ({fs})")
    ax.set_ylim(-0.03, 0.1)
    ax.set_xlabel("Threshold probability")
    ax.set_ylabel("Net benefit (weighted)")
    ax.set_title("(c) Decision curves")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    save(fig, "fig5_calibration_dca")
    return bm


# ------------------------------------------------------------------ Fig 6 SHAP
def fig_shap():
    bm = best_model("CS", pool=("XGB", "LGBM", "CAT"))
    sh = pd.read_csv(os.path.join(R, "main", f"CS_{bm}_shap.csv.gz"))
    df = pd.read_csv(os.path.join(R, "data", "analytic.csv")).set_index("SEQN")
    feats = [c for c in sh.columns if c != "SEQN"]
    imp = sh[feats].abs().mean().sort_values(ascending=False)
    top = list(imp.index[:16])
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axs[0]
    sleep = {"sleep_dur_wd", "bedtime_wd_c", "waketime_wd", "mid_wd", "snore_freq", "snort_freq", "daytime_sleepy",
             "trouble_sleep_dr"}
    cols = [C["yes"] if f in sleep else C["no"] for f in top]
    ax.barh(range(len(top))[::-1], imp[top].values, color=cols)
    ax.set_yticks(range(len(top))[::-1])
    ax.set_yticklabels([LABELS.get(f, f) for f in top], fontsize=6)
    ax.set_xlabel("Mean |SHAP| (log-odds)")
    ax.set_title(f"(a) Global importance, {NAMES[bm]} (CS)")
    ax.text(0.97, 0.03, "sleep features in rust,\ncovariates in grey", transform=ax.transAxes, ha="right",
            fontsize=6, color="#444444")
    ax = axs[1]
    sf = [f for f in imp.index if f in sleep]
    X = df.loc[sh["SEQN"]]
    for k, f in enumerate(sf[::-1]):
        v = sh[f].values
        x = X[f].values.astype(float)
        ok = ~np.isnan(x)
        lo, hi = np.nanpercentile(x, [5, 95]) if ok.any() else (0, 1)
        z = np.clip((x - lo) / (hi - lo + 1e-9), 0, 1)
        jit = np.random.default_rng(k).normal(0, 0.09, len(v))
        ax.scatter(v[ok], k + jit[ok], c=z[ok], cmap="cividis", s=2.5, lw=0, alpha=0.7)
        ax.scatter(v[~ok], k + jit[~ok], color="#BBBBBB", s=2.5, lw=0, alpha=0.7)
    ax.axvline(0, color="#555555", lw=0.6)
    ax.set_yticks(range(len(sf)))
    ax.set_yticklabels([LABELS.get(f, f) for f in sf[::-1]], fontsize=6)
    ax.set_xlabel("SHAP value (log-odds), outer test folds, repeat 0")
    ax.set_title("(b) Sleep features: per-participant SHAP")
    sm = plt.cm.ScalarMappable(cmap="cividis")
    cb = fig.colorbar(sm, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("feature value (low -> high)", fontsize=6)
    cb.set_ticks([])
    fig.tight_layout()
    save(fig, "fig6_shap")
    return bm, imp


# ------------------------------------------------------------------ Fig 7 PDP
def fig_pdp():
    bm = best_model("CS", pool=("XGB", "LGBM", "CAT"))
    main_lr, main_b = jload("main/CS_LR.json"), jload(f"main/CS_{bm}.json")
    panels = [("main", "sleep_dur_wd"), ("main", "mid_wd"), ("main", "snore_freq"), ("main", "daytime_sleepy")]
    ext_ok = os.path.exists(os.path.join(R, "extended", f"CSX_{bm}.json"))
    if ext_ok:
        ext_lr, ext_b = jload("extended/CSX_LR.json"), jload(f"extended/CSX_{bm}.json")
        panels += [("ext", "abs_social_jetlag"), ("ext", "sleep_catchup")]
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.0))
    for ax, (src, f) in zip(axs.ravel(), panels):
        pair = (main_lr, main_b) if src == "main" else (ext_lr, ext_b)
        for run, m in zip(pair, ("LR", bm)):
            if f in run["pdp"]:
                g = np.array(run["pdp_grid"][f])
                xx = g + 18 - 24 if f == "mid_wd" else g
                ax.plot(xx, 100 * np.array(run["pdp"][f]), marker="o", ms=2, lw=1.0, color=C[m], label=NAMES[m])
        ax.set_xlabel(LABELS[f].replace(" (h after 18:00)", " (h after midnight)"))
        ax.set_ylabel("Mean predicted risk (%)")
        ax.set_title(("2015-2020: " if src == "main" else "2017-2020: ") + LABELS[f].split(" (")[0], fontsize=7.5)
        ax.legend(frameon=False, fontsize=5.8)
    for ax in axs.ravel()[len(panels):]:
        ax.axis("off")
    fig.tight_layout()
    save(fig, "fig7_pdp")


if __name__ == "__main__":
    which = sys.argv[1:] or ["arch", "data", "roc", "forest", "cal", "shap", "pdp"]
    fns = {"arch": fig_architecture, "data": fig_data, "roc": fig_roc, "forest": fig_forest, "cal": fig_calibration,
           "shap": fig_shap, "pdp": fig_pdp}
    for k in which:
        fns[k]()
