"""Download NHANES public-use XPT files and build the analytic cohort.

Cycles: H = 2013-2014, I = 2015-2016, P = 2017-March 2020 pre-pandemic (P supersedes J = 2017-2018).
Only I and P carry sleep timing (SLQ300-SLQ330); H is used for a harmonised sensitivity analysis.

  python -m sleepinfert.nhanes --raw data/raw --out data   # writes data/analytic.csv, data/cohort_flow.json
"""
from __future__ import annotations

import argparse
import hashlib
import os
import time

import numpy as np
import pandas as pd
import requests

from .utils import log, save_json

CYCLES = {
    "H": {"year": 2013, "label": "2013-2014", "suffix": "_H", "prefix": "", "years": 2.0,
          "wmec": "WTMEC2YR", "wint": "WTINT2YR"},
    "I": {"year": 2015, "label": "2015-2016", "suffix": "_I", "prefix": "", "years": 2.0,
          "wmec": "WTMEC2YR", "wint": "WTINT2YR"},
    "P": {"year": 2017, "label": "2017-March 2020 pre-pandemic", "suffix": "", "prefix": "P_", "years": 3.2,
          "wmec": "WTMECPRP", "wint": "WTINTPRP"},
}
COMPONENTS = ["DEMO", "RHQ", "SLQ", "BMX", "SMQ", "ALQ", "DPQ", "DIQ", "PAQ"]
MISSING_CODES = {7, 9, 77, 99, 777, 999, 7777, 9999, 77777, 99999}


def file_name(comp: str, cyc: str) -> str:
    c = CYCLES[cyc]
    return f"{c['prefix']}{comp}{c['suffix']}"


def urls(comp: str, cyc: str):
    c = CYCLES[cyc]
    f = file_name(comp, cyc)
    span = {"H": "2013-2014", "I": "2015-2016", "P": "2017-2020"}[cyc]
    return [f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{c['year']}/DataFiles/{f}.xpt",
            f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{c['year']}/DataFiles/{f}.XPT",
            f"https://wwwn.cdc.gov/Nchs/Nhanes/{span}/{f}.XPT",
            f"https://wwwn.cdc.gov/Nchs/Nhanes/{span}/{f}.xpt"]


def download(raw_dir: str, cycles=("H", "I", "P")) -> dict:
    os.makedirs(raw_dir, exist_ok=True)
    manifest = {}
    for cyc in cycles:
        for comp in COMPONENTS:
            f = file_name(comp, cyc)
            dst = os.path.join(raw_dir, f + ".xpt")
            if not os.path.exists(dst):
                ok = False
                for u in urls(comp, cyc):
                    for attempt in range(3):
                        try:
                            r = requests.get(u, timeout=120, headers={"User-Agent": "Mozilla/5.0 research-client"})
                            if r.status_code == 200 and len(r.content) > 1000 and not r.content[:20].lstrip().startswith(b"<"):
                                with open(dst, "wb") as fh:
                                    fh.write(r.content)
                                ok = True
                                manifest[f] = {"url": u}
                            break
                        except requests.RequestException:
                            time.sleep(5 * (attempt + 1))
                    if ok:
                        break
                if not ok:
                    log(f"download FAILED {f}")
                    manifest[f] = {"url": None}
                    continue
            with open(dst, "rb") as fh:
                b = fh.read()
            manifest.setdefault(f, {})
            manifest[f].update({"bytes": len(b), "md5": hashlib.md5(b).hexdigest()})
            log(f"{f}: {len(b)} bytes")
    return manifest


def read_xpt(path: str) -> pd.DataFrame:
    df = pd.read_sas(path, format="xport", encoding="latin1")
    # SAS transport stores 0 as 5.4e-79 when read by pandas: restore exact zeros
    num = df.select_dtypes("number").columns
    df[num] = df[num].mask(df[num].abs() < 1e-20, 0.0)
    df["SEQN"] = df["SEQN"].astype(int)
    return df.set_index("SEQN")


def _clean(s: pd.Series, valid_max=None) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce")
    s = s.where(~s.isin(MISSING_CODES)) if valid_max is None else s.where(s <= valid_max)
    return s


def _clock(s: pd.Series) -> pd.Series:
    """'HH:MM' strings -> decimal clock hours in [0, 24); refused/don't-know codes -> NaN."""
    def one(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return np.nan
        v = str(v).strip()
        if ":" not in v:
            return np.nan
        try:
            h, m = v.split(":")[:2]
            h, m = int(h), int(m)
        except ValueError:
            return np.nan
        if not (0 <= h <= 23 and 0 <= m <= 59):
            return np.nan
        return h + m / 60.0
    return s.map(one).astype(float)


def _midpoint(bed: pd.Series, wake: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Sleep midpoint (clock hours after midnight, may be negative for pre-midnight midpoints is avoided by
    expressing it on a continuous 18:00-anchored axis) and time-in-bed from bed/wake clock times."""
    tib = (wake - bed) % 24.0
    mid = (bed + tib / 2.0) % 24.0
    # continuous axis: hours after 18:00 so that 23:00->5, 03:00->9, 08:00->14
    mid_c = (mid - 18.0) % 24.0
    return mid_c, tib


def build_cycle(raw_dir: str, cyc: str) -> pd.DataFrame:
    c = CYCLES[cyc]
    get = {}
    for comp in COMPONENTS:
        p = os.path.join(raw_dir, file_name(comp, cyc) + ".xpt")
        get[comp] = read_xpt(p) if os.path.exists(p) else pd.DataFrame()
    demo = get["DEMO"]
    out = pd.DataFrame(index=demo.index)
    out["cycle"] = cyc
    out["female"] = (demo["RIAGENDR"] == 2).astype(int)
    out["age"] = demo["RIDAGEYR"].astype(float)
    out["race_eth"] = demo["RIDRETH3"].map({1: "Mexican American", 2: "Other Hispanic", 3: "NH White",
                                             4: "NH Black", 6: "NH Asian", 7: "Other/multiracial"})
    out["education"] = _clean(demo.get("DMDEDUC2")).map({1: "<HS", 2: "<HS", 3: "HS/GED", 4: "Some college",
                                                          5: "College+"})
    if "DMDMARTL" in demo:  # H, I
        out["marital"] = _clean(demo["DMDMARTL"]).map({1: "Married/partner", 6: "Married/partner", 2: "Previously married",
                                                       3: "Previously married", 4: "Previously married",
                                                       5: "Never married"})
    else:  # P
        out["marital"] = _clean(demo["DMDMARTZ"]).map({1: "Married/partner", 2: "Previously married",
                                                       3: "Never married"})
    out["pir"] = pd.to_numeric(demo.get("INDFMPIR"), errors="coerce")
    out["pregnant_now"] = (demo.get("RIDEXPRG") == 1).astype(int)
    out["w_mec"] = pd.to_numeric(demo[c["wmec"]], errors="coerce")
    out["w_int"] = pd.to_numeric(demo[c["wint"]], errors="coerce")
    out["psu"] = demo["SDMVPSU"].astype(int)
    out["strata"] = demo["SDMVSTRA"].astype(int)

    r = get["RHQ"].reindex(out.index)
    out["rhq074"] = _clean(r.get("RHQ074"))
    out["rhq076"] = _clean(r.get("RHQ076"))
    out["menarche_age"] = _clean(r.get("RHQ010"), valid_max=60) if "RHQ010" in r else np.nan
    out.loc[out["menarche_age"] == 0, "menarche_age"] = np.nan
    out["regular_periods"] = _clean(r.get("RHQ031")).map({1: 1.0, 2: 0.0}) if "RHQ031" in r else np.nan
    ever_preg = _clean(r.get("RHQ131")).map({1: 1.0, 2: 0.0}) if "RHQ131" in r else pd.Series(np.nan, index=out.index)
    npreg = _clean(r.get("RHQ160"), valid_max=40) if "RHQ160" in r else pd.Series(np.nan, index=out.index)
    npreg = npreg.where(~(ever_preg == 0), 0.0)
    out["ever_pregnant"] = ever_preg
    out["n_pregnancies"] = npreg

    s = get["SLQ"].reindex(out.index)
    def col(name, fn=None):
        if name not in s:
            return pd.Series(np.nan, index=out.index)
        return fn(s[name]) if fn else pd.to_numeric(s[name], errors="coerce")
    if "SLD012" in s:  # I (weekday timing only) and P (weekday + weekend timing)
        out["sleep_dur_wd"] = col("SLD012")
        out["sleep_dur_we"] = col("SLD013")
        out["bed_wd"] = col("SLQ300", _clock)
        out["wake_wd"] = col("SLQ310", _clock)
        out["bed_we"] = col("SLQ320", _clock)
        out["wake_we"] = col("SLQ330", _clock)
        out["snore_freq"] = col("SLQ030", _clean)
        out["snort_freq"] = col("SLQ040", _clean)
        out["daytime_sleepy"] = col("SLQ120", _clean)
    else:  # H: weekday sleep hours only
        out["sleep_dur_wd"] = _clean(s["SLD010H"], valid_max=24)
        for k in ["sleep_dur_we", "bed_wd", "wake_wd", "bed_we", "wake_we", "snore_freq", "snort_freq",
                  "daytime_sleepy"]:
            out[k] = np.nan
    out["trouble_sleep_dr"] = _clean(s.get("SLQ050")).map({1: 1.0, 2: 0.0})

    b = get["BMX"].reindex(out.index)
    out["bmi"] = pd.to_numeric(b.get("BMXBMI"), errors="coerce")
    out["waist"] = pd.to_numeric(b.get("BMXWAIST"), errors="coerce")

    sm = get["SMQ"].reindex(out.index)
    s020, s040 = _clean(sm.get("SMQ020")), _clean(sm.get("SMQ040"))
    smk = pd.Series(np.nan, index=out.index, dtype=object)
    smk[s020 == 2] = "Never"
    smk[(s020 == 1) & (s040 == 3)] = "Former"
    smk[(s020 == 1) & s040.isin([1, 2])] = "Current"
    out["smoking"] = smk

    a = get["ALQ"].reindex(out.index)
    drinks = _clean(a.get("ALQ130"), valid_max=30)
    never = None
    for k in ("ALQ111", "ALQ101"):
        if k in a:
            v = _clean(a[k])
            never = (v == 2) if never is None else (never | (v == 2))
    for k in ("ALQ120Q", "ALQ121"):  # no drinking in the past 12 months
        if k in a:
            never = (_clean(a[k]) == 0) if never is None else (never | (_clean(a[k]) == 0))
    if never is not None:
        drinks = drinks.where(~never, 0.0)
    out["drinks_per_day"] = drinks

    d = get["DPQ"].reindex(out.index)
    items = ["DPQ010", "DPQ020", "DPQ040", "DPQ050", "DPQ060", "DPQ070", "DPQ080"]  # PHQ excl. sleep item & item 9
    if all(i in d for i in items):
        m = pd.concat([_clean(d[i], valid_max=3) for i in items], axis=1)
        out["phq7_nosleep"] = m.sum(axis=1, min_count=len(items))
    else:
        out["phq7_nosleep"] = np.nan

    di = get["DIQ"].reindex(out.index)
    out["diabetes"] = _clean(di.get("DIQ010")).map({1: 1.0, 2: 0.0, 3: 0.0})

    pa = get["PAQ"].reindex(out.index)
    out["sedentary_min"] = _clean(pa.get("PAD680"), valid_max=1440) if "PAD680" in pa else np.nan

    # derived sleep features (Eq. 1-5 in the paper)
    out["sleep_dur_avg"] = (5 * out["sleep_dur_wd"] + 2 * out["sleep_dur_we"]) / 7.0
    out["sleep_catchup"] = out["sleep_dur_we"] - out["sleep_dur_wd"]
    out["mid_wd"], tib_wd = _midpoint(out["bed_wd"], out["wake_wd"])
    out["mid_we"], tib_we = _midpoint(out["bed_we"], out["wake_we"])
    out["social_jetlag"] = ((out["mid_we"] - out["mid_wd"] + 12.0) % 24.0) - 12.0  # wrapped to [-12, 12)
    out["abs_social_jetlag"] = out["social_jetlag"].abs()
    # sleep-corrected free-day midpoint (chronotype, MSFsc; Roenneberg et al.)
    corr = np.where(out["sleep_dur_we"] > out["sleep_dur_wd"], (out["sleep_dur_we"] - out["sleep_dur_avg"]) / 2.0, 0.0)
    out["chronotype_msfsc"] = out["mid_we"] - corr
    out["bedtime_wd_c"] = (out["bed_wd"] - 18.0) % 24.0  # hours after 18:00
    out["bedtime_we_c"] = (out["bed_we"] - 18.0) % 24.0
    out["waketime_wd"] = out["wake_wd"]
    out["waketime_we"] = out["wake_we"]
    out = out.drop(columns=["bed_wd", "bed_we", "wake_wd", "wake_we"])
    # unique design strata across cycles; combined multi-cycle weights (NCHS analytic guidelines)
    out["strata_u"] = cyc + "_" + out["strata"].astype(str)
    out["cluster_u"] = out["strata_u"] + "_" + out["psu"].astype(str)
    return out


def build(raw_dir: str, cycles=("I", "P"), age_min=20, age_max=44, require_mec=True):
    parts = [build_cycle(raw_dir, c) for c in cycles]
    df = pd.concat(parts)
    total_years = sum(CYCLES[c]["years"] for c in cycles)
    df["w_comb"] = df["w_mec"] * df["cycle"].map({c: CYCLES[c]["years"] / total_years for c in cycles})
    flow = {"cycles": list(cycles), "all_participants": int(len(df))}
    df = df[df["female"] == 1]
    flow["women"] = int(len(df))
    df = df[(df["age"] >= age_min) & (df["age"] <= age_max)]
    flow[f"women_{age_min}_{age_max}"] = int(len(df))
    if require_mec:
        df = df[df["w_mec"] > 0]
        flow["mec_examined"] = int(len(df))
    df = df[df["rhq074"].isin([1, 2])]
    flow["rhq074_answered"] = int(len(df))
    df = df[df["sleep_dur_wd"].notna()]
    flow["sleep_duration_available"] = int(len(df))
    df["y"] = (df["rhq074"] == 1).astype(int)
    df["y_rhq076"] = np.where(df["rhq076"].isin([1, 2]), (df["rhq076"] == 1).astype(float), np.nan)
    flow["cases_rhq074"] = int(df["y"].sum())
    flow["by_cycle"] = {c: {"n": int((df["cycle"] == c).sum()), "cases": int(df.loc[df["cycle"] == c, "y"].sum())}
                        for c in cycles}
    flow["weighted_prevalence"] = float(np.average(df["y"], weights=df["w_comb"]))
    return df.reset_index(), flow


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data")
    ap.add_argument("--no-download", action="store_true")
    a = ap.parse_args()
    man = {} if a.no_download else download(a.raw)
    os.makedirs(a.out, exist_ok=True)
    df, flow = build(a.raw, ("I", "P"))
    df.to_csv(os.path.join(a.out, "analytic.csv"), index=False)
    dfh, flowh = build(a.raw, ("H", "I", "P"))
    dfh.to_csv(os.path.join(a.out, "analytic_HIP.csv"), index=False)
    # variable inventory (which raw variables exist in which file) for verification
    inv = {}
    for f in sorted(os.listdir(a.raw)):
        if f.endswith(".xpt"):
            try:
                inv[f] = list(pd.read_sas(os.path.join(a.raw, f), format="xport", encoding="latin1",
                                          chunksize=1).__next__().columns)
            except Exception as e:  # noqa
                inv[f] = f"read error {type(e).__name__}"
    save_json(os.path.join(a.out, "cohort_flow.json"), {"main_IP": flow, "sens_HIP": flowh, "files": man,
                                                        "inventory": inv})
    log(f"main cohort {flow}")


if __name__ == "__main__":
    main()
