"""Round-2 figures (v2 manuscript), drawn only from run outputs collected in results/r2/.

  python scripts/make_figures_r2.py      # paper/figures/fig*_v2*.png (300 dpi) + .pdf
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import matplotlib.transforms  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from sleepinfert.actigraphy import LABELS as ALAB  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
R2 = os.environ.get("R2_DIR", os.path.join(ROOT, "results", "r2"))
FIG = os.path.join(ROOT, "paper", "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
                     "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 6.8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300, "pdf.fonttype": 42})
C = {"LR": "#4C6A92", "LGBM": "#5E8C6A", "CAT": "#7A5C8E", "C": "#9A9A9A", "CSR": "#7F8FA6", "CA": "#B5654A",
     "CSRA": "#8C7853", "accent": "#A65E5E", "grey": "#9A9A9A"}
NAMES = {"LR": "Logistic regression", "LGBM": "LightGBM", "CAT": "CatBoost"}
FSN = {"C": "C (covariates)", "CSR": "C + self-reported sleep", "CA": "C + actigraphy", "CSRA": "C + SR + actigraphy"}


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def fig_architecture():
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 66)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec="#444444",
                                    lw=0.7))
        ax.text(x + w / 2, y + h - 1.8, title, ha="center", va="top", fontsize=7.2, fontweight="bold")
        ax.text(x + w / 2, y + h - 5.0, body, ha="center", va="top", fontsize=6.0, linespacing=1.25)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=8, lw=0.8, color="#333333"))

    f1, f2, f3, f4 = "#E8EDF3", "#F3EBE4", "#EEF0E6", "#ECE6F0"
    ax.text(1, 64.2, "Study 1: self-reported sleep\nNHANES 2015-2016, 2017-March 2020", fontsize=6.6, style="italic",
            va="top")
    box(1, 43, 30, 15.5, "(A1) Questionnaire features",
        "SLQ: weekday/weekend duration, bed/wake\ntimes, midpoint, social jetlag, MSFsc,\nsnoring, snorting, sleepiness,\n"
        "trouble sleeping (Eqs. 1-5)", f1)
    ax.text(1, 39.2, "Study 2 (pre-registered): accelerometry\nNHANES 2013-2014", fontsize=6.6, style="italic", va="top")
    box(1, 13, 30, 20, "(A2) Actigraphy features (Alg. 4)",
        "PAXHR hourly sleep/wake/non-wear minutes\n+ MIMS -> valid days and nights ->\nduration, timing, efficiency, SRI,\n"
        "IS, IV, RA, L5/M10 (Eqs. 13-19)\n-> Circadian Disruption Index (Eq. 20)", f2)
    box(35, 30, 30, 22, "(B) Shared cohort and design layer",
        "women 20-44 y, MEC-examined,\noutcome RHQ074 (>= 12 months\nwithout pregnancy)\ncovariates C (16 variables)\n"
        "MEC weights, strata, PSUs (Eq. 6)", f3)
    box(69, 43, 30, 15.5, "(C) Prediction (Algs. 1-3)",
        "5x5 repeated nested CV, inner random\nsearch, in-fold preprocessing,\nPlatt recalibration, weighted AUROC;\n"
        "corrected t-test + Holm", f4)
    box(69, 13, 30, 20, "(D) Pre-registered tests (Alg. 5)",
        "H1-H2: survey-weighted logistic\nregression, ORs per SD, Holm;\nH3: incremental AUROC (from C);\n"
        "H4: top-decile enrichment, net benefit;\nsensitivity S1-S5, splines", f4)
    box(1, 1, 98, 8.5, "", "", "#F7F7F7")
    ax.text(50, 6.7, "Pre-specification: docs/ROUND2_PREREG.md committed (3a38827) before any Study 2 feature was computed",
            ha="center", va="center", fontsize=6.4)
    ax.text(50, 3.2, "Artefacts: per-person features, fold metrics, OOF predictions -> GitHub r/* branches; archives -> "
            "archive", ha="center", va="center", fontsize=6.2, color="#333333")
    arrow(31.6, 50, 34.4, 46)
    arrow(31.6, 23, 34.4, 36)
    arrow(65.6, 46, 68.4, 50)
    arrow(65.6, 36, 68.4, 23)
    arrow(84, 42.4, 84, 33.6)
    save(fig, "fig1_v2_architecture")


def fig_raster():
    r = pd.read_csv(os.path.join(R2, "raster_sample.csv"))
    prof = pd.read_csv(os.path.join(R2, "profile24.csv"), header=[0, 1], index_col=0)
    pids = sorted(r["pid"].unique())
    fig = plt.figure(figsize=(7.2, 4.4))
    gs = fig.add_gridspec(len(pids), 2, width_ratios=[3.2, 1.25], wspace=0.28, hspace=0.55)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("s", ["#F4F1EA", "#4C6A92"])
    for k, pid in enumerate(pids):
        ax = fig.add_subplot(gs[k, 0])
        g = r[r["pid"] == pid].set_index("abs_h")
        hmax = int(g.index.max()) + 1
        days = (hmax + 23) // 24
        frac = np.full((days, 24), np.nan)
        act = np.full(days * 24, np.nan)
        for h, row in g.iterrows():
            if row["wear_min"] >= 30:
                frac[int(h) // 24, int(h) % 24] = row["sleep_min"] / row["wear_min"]
                act[int(h)] = row["mims_pm"]
        # double-plot style: each row is one day (00:00-24:00), shading = fraction of worn minutes classified as sleep
        ax.imshow(frac, aspect="auto", cmap=cmap, vmin=0, vmax=1, extent=[0, 24, days, 0], interpolation="nearest")
        nw = np.isnan(frac)
        ax.imshow(np.where(nw, 1.0, np.nan), aspect="auto", cmap=matplotlib.colors.ListedColormap(["#D9C3B0"]),
                  extent=[0, 24, days, 0], interpolation="nearest")
        ax.set_yticks(np.arange(days) + 0.5)
        ax.set_yticklabels([str(i + 1) for i in range(days)], fontsize=5.5)
        ax.set_ylabel(f"{pid}\nday", fontsize=6.5)
        ax.set_xticks(range(0, 25, 3))
        if k < len(pids) - 1:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("Clock time (h)")
        if k == 0:
            ax.set_title("(a) Hourly sleep fraction of four anonymised participants (blue = sleep, tan = non-wear)",
                         fontsize=7.2, loc="left")
    ax2 = fig.add_subplot(gs[:, 1])
    h = prof.index.values.astype(int)
    m, s = prof[("sleep_frac", "mean")].values, prof[("sleep_frac", "std")].values
    ax2.plot(h, m, color=C["LR"], lw=1.2, label="sleep fraction")
    ax2.fill_between(h, np.clip(m - s, 0, 1), np.clip(m + s, 0, 1), color=C["LR"], alpha=0.15, lw=0)
    ax2.set_ylim(0, 1)
    ax2.set_xlim(0, 23)
    ax2.set_xticks(range(0, 24, 4))
    ax2.set_xlabel("Clock hour")
    ax2.set_ylabel("Fraction of worn minutes asleep")
    ax3 = ax2.twinx()
    ax3.spines["right"].set_visible(True)
    ma = prof[("mims_pm", "mean")].values
    ax3.plot(h, ma, color=C["CA"], lw=1.0, ls="--", label="MIMS/min")
    ax3.set_ylabel("Activity (MIMS per minute)", color=C["CA"])
    ax2.set_title("(b) Mean 24-h profile, all women\n(mean +/- SD across participants)", fontsize=7.2, loc="left")
    save(fig, "fig5_v2_actigraphy_samples")


def fig_forest():
    a = pd.read_csv(os.path.join(R2, "assoc.csv"))
    rcs = pd.read_csv(os.path.join(R2, "rcs_act_sleep_dur.csv"))
    meta = json.load(open(os.path.join(R2, "assoc_meta.json")))
    rows = [("H1", "cdi", "primary")] + [("H2", e, "adjusted") for e in a[a.hypothesis == "H2"].exposure] + \
        [("H1-sens", "cdi", m) for m in a[a.hypothesis == "H1-sens"].model]
    fig = plt.figure(figsize=(7.2, 4.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.5, 1], wspace=0.95)
    ax = fig.add_subplot(gs[0])
    y = 0
    yt, yl = [], []
    for hyp, e, m in rows:
        r = a[(a.hypothesis == hyp) & (a.exposure == e) & (a.model == m)].iloc[0]
        col = C["accent"] if hyp == "H1" else (C["LR"] if hyp == "H2" else C["grey"])
        ax.plot([r.lo, r.hi], [y, y], color=col, lw=1.1)
        ax.plot(r.OR, y, "D" if hyp == "H1" else "o", color=col, ms=4.5 if hyp == "H1" else 3.5)
        pl = f"p = {r.p:.3f}" + (f"; Holm {r.p_holm:.2f}" if hyp == "H2" else "")
        ax.text(1.02, y, f"{r.OR:.2f} ({r.lo:.2f}-{r.hi:.2f})\n{pl}", va="center", fontsize=5.2,
                transform=matplotlib.transforms.blended_transform_factory(ax.transAxes, ax.transData), clip_on=False)
        if hyp == "H1":
            lab = "H1 (primary): CDI"
        elif hyp == "H1-sens":
            lab = m.split("_")[0] + ": " + m.split("_", 1)[1].replace("_", " ").replace("ge4", ">= 4").replace("mims", "activity (MIMS)").replace("selfreport", "self-reported")
        else:
            lab = ALAB.get(e, e)
        yt.append(y)
        yl.append(lab)
        y -= 1
        if hyp == "H1" or (hyp == "H2" and e == "act_m10_onset"):
            y -= 0.6
    ax.axvline(1, color="#333333", lw=0.6, ls=":")
    ax.set_xscale("log")
    ax.set_xlim(0.5, 2.2)
    ax.set_xticks([0.5, 0.7, 1, 1.4, 2])
    ax.set_xticklabels(["0.5", "0.7", "1", "1.4", "2"])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_yticks(yt)
    ax.set_yticklabels(yl, fontsize=6.0)
    ax.set_xlabel("Adjusted OR per 1 SD (95% CI)")
    ax.set_title("(a) Pre-specified associations (H1, H2) and H1 sensitivity S1-S5", fontsize=7.2, loc="left")
    ax.text(0.52, yt[-5] + 0.9, "sensitivity analyses of H1", fontsize=5.8, style="italic", color="#555555")
    ax2 = fig.add_subplot(gs[1])
    ax2.plot(rcs.x, rcs["or"], color=C["LR"], lw=1.2)
    ax2.fill_between(rcs.x, rcs.lo, rcs.hi, color=C["LR"], alpha=0.15, lw=0)
    ax2.axhline(1, color="#333333", lw=0.6, ls=":")
    ax2.set_yscale("log")
    ax2.set_yticks([0.25, 0.5, 1, 2])
    ax2.set_yticklabels(["0.25", "0.5", "1", "2"])
    ax2.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    m = meta["rcs_act_sleep_dur"]
    ax2.axvline(m["ref"], color=C["grey"], lw=0.6)
    ax2.set_xlabel("Accelerometer sleep duration (h/night)")
    ax2.set_ylabel("Adjusted OR vs median")
    ax2.set_title("(b) Dose-response (restricted cubic spline)", fontsize=7.2, loc="left")
    ax2.text(0.03, 0.04, f"overall p = {m['p_overall']:.2f}\nnon-linearity p = {m['p_nonlinear']:.2f}\n"
             f"n = {m['n']}, knots at 5/35/65/95th pct", transform=ax2.transAxes, fontsize=5.8)
    save(fig, "fig6_v2_associations")


def fig_cv():
    t = pd.read_csv(os.path.join(R2, "cv", "h3_tests.csv"))
    dca = pd.read_csv(os.path.join(R2, "h4_dca.csv"))
    h4 = pd.read_csv(os.path.join(R2, "h4_clinical.csv")).set_index("metric")
    fig = plt.figure(figsize=(7.2, 3.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.45, 1], wspace=0.3)
    ax = fig.add_subplot(gs[0])
    models = ["LR", "LGBM", "CAT"]
    fsets = ["C", "CSR", "CA", "CSRA"]
    auc = {}
    for _, r in t.iterrows():
        auc[(r.a, r.model)] = (r.auc_a_pooled, r.auc_a_sd)
        auc[(r.b, r.model)] = (r.auc_b_pooled, r.auc_b_sd)
    wbar = 0.2
    for j, fs in enumerate(fsets):
        xs = np.arange(len(models)) + (j - 1.5) * wbar
        v = [auc[(fs, m)] for m in models]
        ax.bar(xs, [x[0] - 0.5 for x in v], wbar * 0.92, bottom=0.5, color=C[fs], label=FSN[fs])
        ax.errorbar(xs, [x[0] for x in v], yerr=[x[1] for x in v], fmt="none", ecolor="#333333", lw=0.7, capsize=1.5)
    prim = t[t.family == "primary"].set_index("model")
    for i, m in enumerate(models):
        r = prim.loc[m]
        ax.text(i, 0.698, f"CA-C: {r.delta_fold_mean:+.3f}\nHolm p = {r.p_holm:.2f}", ha="center", fontsize=5.6)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([NAMES[m] for m in models])
    ax.set_ylim(0.5, 0.80)
    ax.set_ylabel("Weighted AUROC (pooled OOF, mean +/- SD of 5 repeats)")
    ax.legend(ncol=2, loc="upper center", fontsize=5.8, frameon=False)
    ax.set_title("(a) H3: discrimination by feature set", fontsize=7.2, loc="left")
    ax2 = fig.add_subplot(gs[1])
    ax2.plot(dca.threshold, dca.nb_C, color=C["C"], lw=1.2, label="C")
    ax2.plot(dca.threshold, dca.nb_CA, color=C["CA"], lw=1.2, label="C + actigraphy")
    ax2.plot(dca.threshold, dca.nb_all, color="#333333", lw=0.7, ls="--", label="treat all")
    ax2.axhline(0, color="#333333", lw=0.6, ls=":", label="treat none")
    ax2.set_ylim(-0.02, max(0.12, dca.nb_C.max() * 1.1))
    ax2.set_xlabel("Threshold probability")
    ax2.set_ylabel("Weighted net benefit")
    ax2.legend(fontsize=5.8, frameon=False)
    ax2.set_title("(b) H4: decision curves (logistic regression)", fontsize=7.2, loc="left")
    ax2.text(0.98, 0.97, f"top-decile enrichment\nC: {h4.loc['enrich_C', 'point']:.2f}  "
             f"CA: {h4.loc['enrich_CA', 'point']:.2f}", transform=ax2.transAxes, ha="right", va="top", fontsize=5.8)
    save(fig, "fig7_v2_prediction")


if __name__ == "__main__":
    fig_architecture()
    fig_raster()
    fig_forest()
    fig_cv()
