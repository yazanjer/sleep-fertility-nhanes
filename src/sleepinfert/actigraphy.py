"""Round 2: objective sleep and rest-activity rhythm features from NHANES 2013-2014 wrist accelerometry.

Input: hourly summaries PAXHR_H (wake-wear / sleep-wear / non-wear minutes, MIMS sum per hour), daily summaries
PAXDAY_H and header PAXHD_H (recording start time). Definitions follow docs/ROUND2_PREREG.md (commit 3a38827).
No hourly record is written to the repository.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_WEAR_HOUR = 30        # minutes of wear for an hour to count as observed
MIN_WEAR_DAY = 960        # >= 16 h wear for a valid calendar day
MIN_WEAR_NIGHT = 1200     # >= 20 h wear for a valid noon-to-noon window
MIN_SLEEP_NIGHT = 60      # >= 1 h sleep-wear in a valid window
MIN_VALID = 3             # >= 3 valid days / nights

FEATURES = ["act_sleep_dur", "act_sleep_dur_sd", "act_mid", "act_mid_sd", "act_eff", "act_day_sleep", "act_sri",
            "act_is", "act_iv", "act_ra", "act_l5_onset", "act_m10_onset"]
ADJUST = ["act_mims"]
CDI_PARTS = {"act_ra": -1, "act_is": -1, "act_iv": 1, "act_mid_sd": 1, "act_sri": -1}
LABELS = {
    "act_sleep_dur": "Sleep duration (h/night)", "act_sleep_dur_sd": "Sleep duration SD (h)",
    "act_mid": "Sleep midpoint (h after 18:00)", "act_mid_sd": "Sleep midpoint SD (h)",
    "act_eff": "Sleep-period efficiency", "act_day_sleep": "Daytime sleep 10:00-20:00 (h/day)",
    "act_sri": "Sleep regularity index (hourly)", "act_is": "Interdaily stability (IS)",
    "act_iv": "Intradaily variability (IV)", "act_ra": "Relative amplitude (RA)",
    "act_l5_onset": "L5 onset (h after 18:00)", "act_m10_onset": "M10 onset (clock h)",
    "act_mims": "Activity volume (MIMS/day)", "cdi": "Circadian Disruption Index (CDI)",
}


def _clock_hours(s) -> float:
    if isinstance(s, bytes):
        s = s.decode()
    h, m, sec = (str(s).split(":") + ["0", "0"])[:3]
    return int(h) + int(m) / 60 + float(sec) / 3600


def hourly_frame(hr: pd.DataFrame, hd: pd.DataFrame) -> pd.DataFrame:
    """Attach an absolute hour index (hours since midnight of the first recording day) and clock hour."""
    hr = hr.copy()
    for c in hr.columns:
        if hr[c].dtype.kind == "f":
            hr[c] = hr[c].mask(hr[c].abs() < 1e-20, 0.0)
    start = hd.set_index("SEQN")["PAXFTIME"].map(_clock_hours)
    hr = hr[hr["SEQN"].isin(start.index)]
    t = hr["SEQN"].map(start).values + hr["PAXSSNHP"].values / 80.0 / 3600.0
    hr["abs_h"] = np.floor(t + 1e-6).astype(int)
    hr["clock"] = hr["abs_h"] % 24
    hr["wear"] = hr["PAXWWMH"] + hr["PAXSWMH"]
    hr["sleep"] = hr["PAXSWMH"]
    hr["obs"] = hr["wear"] >= MIN_WEAR_HOUR
    hr["mims_pm"] = np.where(hr["obs"] & (hr["PAXTMH"] > 0), hr["PAXMTSH"] / hr["PAXTMH"].clip(lower=1), np.nan)
    return hr[["SEQN", "abs_h", "clock", "wear", "sleep", "obs", "mims_pm"]]


def _nights(g: pd.DataFrame):
    g = g.assign(win=np.floor((g["abs_h"] - 12) / 24).astype(int))
    rows = []
    for w, n in g.groupby("win"):
        if n["wear"].sum() < MIN_WEAR_NIGHT or n["sleep"].sum() < MIN_SLEEP_NIGHT:
            continue
        pos = n["abs_h"].values - 24 * w + 0.5          # in [12, 36): hours after midnight of window day
        s = n["sleep"].values.astype(float)
        mid = float(np.sum(pos * s) / s.sum()) - 18.0     # hours after 18:00
        main = np.where(s >= 30)[0]
        if len(main):
            a, b = main.min(), main.max()
            wear = n["wear"].values[a:b + 1].sum()
            eff = float(s[a:b + 1].sum() / wear) if wear > 0 else np.nan
        else:
            eff = np.nan
        rows.append((s.sum() / 60.0, mid, eff))
    return pd.DataFrame(rows, columns=["dur", "mid", "eff"])


def _profile_metrics(g: pd.DataFrame) -> dict:
    x = g.set_index("abs_h")["mims_pm"]
    full = x.reindex(range(x.index.min(), x.index.max() + 1))
    v = full.dropna()
    out = {k: np.nan for k in ["act_is", "act_iv", "act_ra", "act_l5_onset", "act_m10_onset", "act_mims"]}
    if len(v) < 72:
        return out
    xbar = v.mean()
    ss = np.sum((v - xbar) ** 2)
    prof = v.groupby(v.index % 24).mean().reindex(range(24))
    if ss > 0 and prof.notna().all():
        out["act_is"] = float(len(v) * np.sum((prof - xbar) ** 2) / (24 * ss))
        d = full.diff().dropna()
        out["act_iv"] = float(len(v) * np.sum(d ** 2) / ((len(d)) * ss)) if len(d) > 1 else np.nan
        p = prof.values
        ext = np.concatenate([p, p])
        m10 = np.array([ext[i:i + 10].mean() for i in range(24)])
        l5 = np.array([ext[i:i + 5].mean() for i in range(24)])
        M10, L5 = m10.max(), l5.min()
        out["act_ra"] = float((M10 - L5) / (M10 + L5)) if (M10 + L5) > 0 else np.nan
        out["act_m10_onset"] = float(np.argmax(m10))
        out["act_l5_onset"] = float((np.argmin(l5) - 18) % 24)
        out["act_mims"] = float(xbar * 1440)
    return out


def _sri(g: pd.DataFrame) -> float:
    s = g.set_index("abs_h")
    st = pd.Series(np.where(s["obs"], (s["sleep"] / s["wear"].clip(lower=1) >= 0.5).astype(float), np.nan),
                   index=s.index)
    st = st.reindex(range(st.index.min(), st.index.max() + 1))
    a, b = st.values[:-24], st.values[24:]
    m = ~np.isnan(a) & ~np.isnan(b)
    if m.sum() < 48:
        return np.nan
    return float(200 * np.mean(a[m] == b[m]) - 100)


def _day_sleep(g: pd.DataFrame) -> float:
    d = g[(g["clock"] >= 10) & (g["clock"] < 20)].assign(day=lambda z: z["abs_h"] // 24)
    per = d.groupby("day").agg(n=("obs", "sum"), s=("sleep", "sum"))
    per = per[per["n"] >= 8]
    return float(per["s"].mean() / 60.0) if len(per) else np.nan


def person_features(hr: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for seqn, g in hr.groupby("SEQN", sort=False):
        g = g.sort_values("abs_h")
        nt = _nights(g)
        r = {"SEQN": int(seqn), "act_nights": int(len(nt))}
        if len(nt) >= MIN_VALID:
            r.update({"act_sleep_dur": nt["dur"].mean(), "act_sleep_dur_sd": nt["dur"].std(ddof=1),
                      "act_mid": nt["mid"].mean(), "act_mid_sd": nt["mid"].std(ddof=1),
                      "act_eff": nt["eff"].mean()})
        r["act_day_sleep"] = _day_sleep(g)
        r["act_sri"] = _sri(g)
        r.update(_profile_metrics(g))
        rows.append(r)
    return pd.DataFrame(rows)


def valid_days(day: pd.DataFrame) -> pd.Series:
    wear = day["PAXWWMD"] + day["PAXSWMD"]
    return day.assign(v=(wear >= MIN_WEAR_DAY).astype(int)).groupby("SEQN")["v"].sum().rename("act_valid_days")


def add_cdi(df: pd.DataFrame, weight: str = "w_comb") -> pd.DataFrame:
    """CDI = mean of signed weighted z-scores of its five parts (Eq. in the prereg); NaN if any part is missing."""
    zs = []
    for c, sgn in CDI_PARTS.items():
        x = df[c]
        m = x.notna()
        mu = np.average(x[m], weights=df.loc[m, weight])
        sd = np.sqrt(np.average((x[m] - mu) ** 2, weights=df.loc[m, weight]))
        zs.append(sgn * (x - mu) / sd)
    df = df.copy()
    df["cdi"] = pd.concat(zs, axis=1).mean(axis=1, skipna=False)
    return df


def raster_extract(hr: pd.DataFrame, seqns, days: int = 7) -> pd.DataFrame:
    """Anonymised hourly sleep fraction / activity for a few participants (data-sample figure)."""
    out = []
    for k, s in enumerate(seqns):
        g = hr[hr["SEQN"] == s].sort_values("abs_h")
        g = g[g["abs_h"] < g["abs_h"].min() // 24 * 24 + 24 * (days + 1)]
        out.append(pd.DataFrame({"pid": f"P{k + 1}", "abs_h": g["abs_h"] - g["abs_h"].min() // 24 * 24,
                                 "sleep_min": g["sleep"], "wear_min": g["wear"], "mims_pm": g["mims_pm"]}))
    return pd.concat(out, ignore_index=True)
