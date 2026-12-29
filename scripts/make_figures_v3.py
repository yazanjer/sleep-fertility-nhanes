"""v3 figure: forest plot of the Study 1 survey-weighted odds ratios (crude and adjusted), drawn only from
results/describe/design_logit_sleep.csv (no new estimation).   python scripts/make_figures_v3.py"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
FIG = os.path.join(ROOT, "paper", "figures")
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
                     "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
d = pd.read_csv(os.path.join(ROOT, "results", "describe", "design_logit_sleep.csv"))
LAB = {"short_sleep": "Average sleep < 7 h (vs 7-9 h)", "long_sleep": "Average sleep > 9 h (vs 7-9 h)",
       "sleep_dur_avg": "Average sleep, per hour", "late_mid": "Weekday midpoint at/after 03:00",
       "sj_ge2": "|Social jetlag| >= 2 h", "abs_social_jetlag": "|Social jetlag|, per hour",
       "snore_freq3": "Snoring >= 3 nights/week", "trouble_sleep_dr": "Told doctor of trouble sleeping",
       "sleepy_often": "Overly sleepy >= 5 times/month"}
order = ["short_sleep", "snore_freq3", "late_mid", "long_sleep", "sleep_dur_avg", "sj_ge2", "abs_social_jetlag",
         "trouble_sleep_dr", "sleepy_often"]
fig, ax = plt.subplots(figsize=(7.0, 3.4))
y = np.arange(len(order))[::-1]
for off, model, col, mk in [(0.17, "crude", "#9A9A9A", "o"), (-0.17, "adjusted", "#B5654A", "s")]:
    for yi, e in zip(y, order):
        r = d[(d.exposure == e) & (d.model == model)].iloc[0]
        sig = r.p < 0.05
        ax.errorbar(r.OR, yi + off, xerr=[[r.OR - r.lo], [r.hi - r.OR]], fmt=mk, color=col, ms=4.5,
                    mfc=col if sig else "white", capsize=2, lw=1.1, label=model.capitalize() if e == order[0] else None)
        if model == "adjusted":
            ax.text(3.65, yi + off, f"{r.OR:.2f} ({r.lo:.2f}-{r.hi:.2f}), p = {r.p:.3f}", va="center", fontsize=6.8,
                    color="#000000" if sig else "#666666", fontweight="bold" if sig else "normal")
ax.axvline(1, color="#444444", lw=0.8, ls="--")
ax.axhspan(y[2] - 0.5, y[0] + 0.5, color="#F2E6DF", zorder=-1)
ax.set_yticks(y)
ax.set_yticklabels([LAB[e] for e in order])
ax.set_xscale("log")
ax.set_xticks([0.5, 0.75, 1, 1.5, 2, 3])
ax.set_xticklabels(["0.5", "0.75", "1", "1.5", "2", "3"])
ax.set_xlim(0.45, 3.5)
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel("Survey-weighted odds ratio of infertility history (95% CI, log scale)")
ax.text(3.65, y[0] + 0.75, "Adjusted OR (95% CI), p", fontsize=6.8, fontweight="bold")
ax.legend(loc="lower right", frameon=False, title="filled: p < 0.05", title_fontsize=6.5)
ax.text(0.47, y[2] - 0.42, "adjusted p < 0.05 (unadjusted for multiplicity)", fontsize=6.5, color="#8A4A33", style="italic")
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIG, f"fig_v3_forest.{ext}"), dpi=300, bbox_inches="tight")
print("wrote fig_v3_forest")
