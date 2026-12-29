"""Feature sets and the leakage-safe preprocessing block (fit on training folds only)."""
from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
try:
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401  (needed for sklearn<1.10)
except Exception:
    pass
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# core sleep features: available in 2015-2016 (I) and 2017-March 2020 (P)
SLEEP_DURATION = ["sleep_dur_wd"]
SLEEP_TIMING = ["bedtime_wd_c", "waketime_wd", "mid_wd"]
SLEEP_SYMPTOMS = ["snore_freq", "snort_freq", "daytime_sleepy", "trouble_sleep_dr"]
SLEEP = SLEEP_DURATION + SLEEP_TIMING + SLEEP_SYMPTOMS
# weekend / free-day features: asked only in 2017-March 2020 (P) -> extended analysis on P
SLEEP_WEEKEND = ["sleep_dur_we", "sleep_dur_avg", "sleep_catchup", "bedtime_we_c", "waketime_we", "mid_we",
                 "social_jetlag", "abs_social_jetlag", "chronotype_msfsc"]
SLEEP_EXT = SLEEP + SLEEP_WEEKEND
SLEEP_GROUPS = {"duration": SLEEP_DURATION + ["sleep_dur_we", "sleep_dur_avg", "sleep_catchup"],
                "timing": SLEEP_TIMING + ["bedtime_we_c", "waketime_we", "mid_we", "chronotype_msfsc"],
                "weekday_weekend_misalignment": ["social_jetlag", "abs_social_jetlag"],
                "symptoms": SLEEP_SYMPTOMS}

COV_NUM = ["age", "pir", "bmi", "waist", "drinks_per_day", "phq7_nosleep", "sedentary_min", "menarche_age",
           "n_pregnancies", "regular_periods", "ever_pregnant", "diabetes"]
COV_CAT = ["race_eth", "education", "marital", "smoking"]
COVARIATES = COV_NUM + COV_CAT

# harmonised set available in H, I and P (sensitivity analysis)
SLEEP_HARMONISED = ["sleep_dur_wd", "trouble_sleep_dr"]

FEATURE_SETS = {
    "C": COVARIATES,
    "S": SLEEP,
    "CS": COVARIATES + SLEEP,
    "SX": SLEEP_EXT,
    "CSX": COVARIATES + SLEEP_EXT,
    "C_h": COVARIATES,
    "CS_h": COVARIATES + SLEEP_HARMONISED,
}

LABELS = {
    "sleep_dur_wd": "Sleep duration, weekdays (h)", "sleep_dur_we": "Sleep duration, weekends (h)",
    "sleep_dur_avg": "Average sleep duration (h)", "sleep_catchup": "Weekend catch-up sleep (h)",
    "bedtime_wd_c": "Bedtime, weekdays (h after 18:00)", "waketime_wd": "Wake time, weekdays (clock h)",
    "bedtime_we_c": "Bedtime, weekends (h after 18:00)", "waketime_we": "Wake time, weekends (clock h)",
    "mid_wd": "Sleep midpoint, weekdays (h after 18:00)", "mid_we": "Sleep midpoint, weekends (h after 18:00)",
    "social_jetlag": "Social jetlag, signed (h)", "abs_social_jetlag": "Social jetlag, absolute (h)",
    "chronotype_msfsc": "Chronotype MSFsc (h after 18:00)", "snore_freq": "Snoring frequency (0-3)",
    "snort_freq": "Snorting/apnoea frequency (0-3)", "daytime_sleepy": "Daytime sleepiness (0-4)",
    "trouble_sleep_dr": "Told doctor of trouble sleeping", "age": "Age (y)", "pir": "Income-to-poverty ratio",
    "bmi": "BMI (kg/m2)", "waist": "Waist (cm)", "drinks_per_day": "Alcoholic drinks/day",
    "phq7_nosleep": "Depressive symptoms (PHQ, 7 items)", "sedentary_min": "Sedentary time (min/day)",
    "menarche_age": "Age at menarche (y)", "n_pregnancies": "Number of pregnancies",
    "regular_periods": "Regular periods (past 12 mo)", "ever_pregnant": "Ever pregnant", "diabetes": "Diabetes",
    "race_eth": "Race/ethnicity", "education": "Education", "marital": "Marital status", "smoking": "Smoking",
}


def split_cols(cols):
    num = [c for c in cols if c not in COV_CAT]
    cat = [c for c in cols if c in COV_CAT]
    return num, cat


def make_preprocessor(cols, scale: bool, imputer: str = "median") -> ColumnTransformer:
    """Median (or iterative) imputation with missingness indicators for numeric columns, one-hot encoding with an
    explicit 'missing' level for categorical columns. Fitted inside each training fold only."""
    num, cat = split_cols(cols)
    if imputer == "iterative":
        num_imp = IterativeImputer(max_iter=10, random_state=0, sample_posterior=False, add_indicator=True)
    else:
        num_imp = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
    num_steps = [("impute", num_imp)]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    trs = [("num", Pipeline(num_steps), num)]
    if cat:
        trs.append(("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="missing")),
                                     ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat))
    return ColumnTransformer(trs, remainder="drop", verbose_feature_names_out=False)


def to_frame(df, cols):
    X = df[cols].copy()
    num, cat = split_cols(cols)
    for c in num:
        X[c] = X[c].astype(float)
    for c in cat:
        X[c] = X[c].astype(object).where(X[c].notna(), np.nan)
    return X
