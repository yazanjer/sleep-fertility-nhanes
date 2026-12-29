"""v4 figure (Study 3): survey-weighted proportional-odds and contrast odds ratios for the graded fertility-difficulty
outcome, drawn only from results/r3/*.csv and round3_info.json (no new estimation).  python scripts/make_figures_v4.py"""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
R3 = os.path.join(ROOT, "results", "r3")
FIG = os.path.join(ROOT, "paper", "figures")
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
                     "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
h1 = pd.read_csv(os.path.join(R3, "h1_ordinal_adjusted.csv")).set_index("exposure")
h3 = pd.read_csv(os.path.join(R3, "h3_contrasts.csv"))
cat = pd.read_csv(os.path.join(R3, "h4_duration_categories.csv"), index_col=0)
info = json.load(open(os.path.join(R3, "round3_info.json")))
LAB = {"short_sleep": "Average sleep < 7 h", "long_sleep": "Average sleep > 9 h",
       "sleep_dur_avg": "Average sleep, per hour", "late_mid": "Weekday midpoint at/after 03:00",
       "sj_ge2": "|Social jetlag| >= 2 h", "abs_social_jetlag": "|Social jetlag|, per hour",
       "snore_freq3": "Snoring >= 3 nights/week", "trouble_sleep_dr": "Told doctor of trouble sleeping",
       "sleepy_often": "Overly sleepy >= 5 times/month"}
order = ["short_sleep", "snore_freq3", "late_mid", "long_sleep", "sleep_dur_avg", "sj_ge2", "abs_social_jetlag",
         "trouble_sleep_dr", "sleepy_often"]
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.5), gridspec_kw={"width_ratios": [2.3, 1]})
y = np.arange(len(order))[::-1]
series = [(0.24, "Ordinal (G = 0 < 1 < 2)", None, "#B5654A", "s"),
          (0.0, "Delay without care vs none (G1 vs G0)", "G1v0", "#7A8FA6", "o"),
          (-0.24, "Sought care vs none (G2 vs G0)", "G2v0", "#9A9A9A", "^")]
for off, lab, key, col, mk in series:
    for yi, e in zip(y, order):
        r = h1.loc[e] if key is None else h3[(h3.exposure == e) & (h3.contrast == key)].iloc[0]
        sig = r.p < 0.05
        ax.errorbar(r.OR, yi + off, xerr=[[r.OR - r.lo], [r.hi - r.OR]], fmt=mk, color=col, ms=4,
                    mfc=col if sig else "white", capsize=1.8, lw=1.0, label=lab if e == order[0] else None)
ax.axvline(1, color="#444444", lw=0.8, ls="--")
ax.set_yticks(y)
ax.set_yticklabels([LAB[e] for e in order])
ax.set_xscale("log")
ax.set_xticks([0.3, 0.5, 1, 2, 4])
ax.set_xticklabels(["0.3", "0.5", "1", "2", "4"])
ax.set_xlim(0.28, 5.6)
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel("Adjusted survey-weighted OR (95% CI, log scale)")
ax.legend(loc="upper center", bbox_to_anchor=(0.62, -0.15), ncol=3, columnspacing=1.0, handletextpad=0.4, frameon=False, title="filled: p < 0.05",
          title_fontsize=6.5)
ax.set_title("(a) Sleep exposures and graded fertility difficulty", fontsize=8)
cats = [("a_<6", "< 6 h", 5.5), ("b_6-7", "6-<7 h", 6.5), ("ref", "7-9 h (ref.)", 8.0), ("c_>9", "> 9 h", 9.5)]
for i, (k, lab, _) in enumerate(cats):
    if k == "ref":
        bx.plot(i, 1.0, "D", color="#444444", ms=4)
        continue
    r = cat.loc[f"dur_cat_{k}"]
    sig = r.p < 0.05
    bx.errorbar(i, r.OR, yerr=[[r.OR - r.lo], [r.hi - r.OR]], fmt="s", color="#B5654A", ms=4.5,
                mfc="#B5654A" if sig else "white", capsize=2, lw=1.1)
bx.axhline(1, color="#444444", lw=0.8, ls="--")
bx.set_yscale("log")
bx.set_yticks([0.5, 1, 2, 4])
bx.set_yticklabels(["0.5", "1", "2", "4"])
bx.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
bx.set_xticks(range(4))
bx.set_xticklabels([c[1] for c in cats], rotation=25)
bx.set_xlabel("Average sleep duration")
bx.set_ylabel("Adjusted ordinal OR (95% CI)")
t = info["h4_trend_per_hour"]
bx.text(0.97, 0.03, f"trend < 6 to 7-9 h:\nOR {t['OR']:.2f} per hour, p = {t['p']:.3f}", transform=bx.transAxes,
        va="bottom", ha="right", fontsize=6.6)
bx.set_ylim(0.4, 5.5)
bx.set_title("(b) Dose-response", fontsize=8)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIG, f"fig_v4_graded.{ext}"), dpi=300, bbox_inches="tight")
print("wrote fig_v4_graded")
