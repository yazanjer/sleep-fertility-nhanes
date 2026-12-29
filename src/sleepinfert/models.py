"""Model factory, hyper-parameter search spaces and survey-weighted metrics."""
from __future__ import annotations

import numpy as np
from scipy.special import expit, logit
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline

from .features import make_preprocessor

MODELS = ["LR", "RF", "XGB", "LGBM", "CAT", "TABPFN"]
NAMES = {"LR": "Logistic regression", "RF": "Random forest", "XGB": "XGBoost", "LGBM": "LightGBM",
         "CAT": "CatBoost", "TABPFN": "TabPFN"}


def _ch(rng, options):
    """Uniform choice that keeps Python types (np.random.choice would cast mixed lists to strings)."""
    return options[int(rng.integers(len(options)))]


def sample_space(model: str, rng: np.random.Generator, pos_ratio: float) -> dict:
    """One random configuration (Algorithm 2, step 2). pos_ratio = n_neg / n_pos of the training fold."""
    if model == "LR":
        return {"C": float(10 ** rng.uniform(-3, 1)), "class_weight": _ch(rng, [None, "balanced"])}
    if model == "RF":
        return {"max_depth": _ch(rng, [None, 4, 6, 8, 12]), "min_samples_leaf": int(_ch(rng, [1, 5, 10, 20, 40])),
                "max_features": _ch(rng, ["sqrt", 0.3, 0.5]),
                "class_weight": _ch(rng, [None, "balanced_subsample"])}
    if model == "XGB":
        return {"n_estimators": int(_ch(rng, [100, 200, 400, 600])), "learning_rate": float(10 ** rng.uniform(-2, -0.7)),
                "max_depth": int(_ch(rng, [2, 3, 4, 5, 6])), "subsample": float(rng.uniform(0.6, 1.0)),
                "colsample_bytree": float(rng.uniform(0.5, 1.0)), "min_child_weight": float(10 ** rng.uniform(0, 1.3)),
                "reg_lambda": float(10 ** rng.uniform(-1, 1)),
                "scale_pos_weight": float(_ch(rng, [1.0, float(np.sqrt(pos_ratio)), pos_ratio]))}
    if model == "LGBM":
        return {"n_estimators": int(_ch(rng, [100, 200, 400, 600])), "learning_rate": float(10 ** rng.uniform(-2, -0.7)),
                "num_leaves": int(_ch(rng, [4, 8, 16, 31])), "min_child_samples": int(_ch(rng, [10, 20, 40, 80])),
                "subsample": float(rng.uniform(0.6, 1.0)), "subsample_freq": 1,
                "colsample_bytree": float(rng.uniform(0.5, 1.0)), "reg_lambda": float(10 ** rng.uniform(-1, 1)),
                "scale_pos_weight": float(_ch(rng, [1.0, float(np.sqrt(pos_ratio)), pos_ratio]))}
    if model == "CAT":
        return {"iterations": int(_ch(rng, [200, 300, 500])), "learning_rate": float(10 ** rng.uniform(-2, -0.9)),
                "depth": int(_ch(rng, [3, 4, 5, 6])), "l2_leaf_reg": float(10 ** rng.uniform(0, 1)),
                "auto_class_weights": _ch(rng, [None, "SqrtBalanced", "Balanced"])}
    if model == "TABPFN":
        return {}
    raise KeyError(model)


def _estimator(model: str, params: dict, seed: int, n_jobs: int = 1):
    p = {k: (v.item() if hasattr(v, "item") else v) for k, v in params.items()}
    if model == "LR":
        return LogisticRegression(C=p["C"], class_weight=p["class_weight"], max_iter=5000, solver="lbfgs")
    if model == "RF":
        return RandomForestClassifier(n_estimators=400, random_state=seed, n_jobs=n_jobs, **p)
    if model == "XGB":
        from xgboost import XGBClassifier
        return XGBClassifier(random_state=seed, n_jobs=n_jobs, tree_method="hist", eval_metric="logloss", **p)
    if model == "LGBM":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(random_state=seed, n_jobs=n_jobs, verbose=-1, **p)
    if model == "CAT":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(random_seed=seed, thread_count=n_jobs, verbose=0, allow_writing_files=False, **p)
    if model == "TABPFN":
        from tabpfn import TabPFNClassifier
        return TabPFNClassifier(device="cpu", random_state=seed, ignore_pretraining_limits=True, n_estimators=4)
    raise KeyError(model)


def make_pipeline(model: str, params: dict, cols, seed: int, imputer: str = "median", n_jobs: int = 1) -> Pipeline:
    return Pipeline([("prep", make_preprocessor(cols, scale=(model == "LR"), imputer=imputer)),
                     ("clf", _estimator(model, params, seed, n_jobs))])


def fit_pipeline(pipe: Pipeline, X, y, w=None):
    if w is None:
        return pipe.fit(X, y)
    return pipe.fit(X, y, clf__sample_weight=np.asarray(w))


# ---------------- metrics (Eq. 6-10) ----------------
def w_auc(y, p, w=None):
    return float(roc_auc_score(y, p, sample_weight=w))


def w_ap(y, p, w=None):
    return float(average_precision_score(y, p, sample_weight=w))


def w_brier(y, p, w=None):
    w = np.ones_like(p) if w is None else np.asarray(w, float)
    return float(np.sum(w * (p - y) ** 2) / np.sum(w))


def calib_int_slope(y, p, w=None):
    """Calibration intercept (calibration-in-the-large, slope fixed at 1) and slope of logit(p)."""
    import statsmodels.api as sm
    lp = logit(np.clip(p, 1e-6, 1 - 1e-6))
    w = np.ones_like(p) if w is None else np.asarray(w, float) / np.mean(w)
    try:
        slope = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial(), var_weights=w).fit().params[1]
        icpt = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp, var_weights=w).fit().params[0]
    except Exception:
        return float("nan"), float("nan")
    return float(icpt), float(slope)


def w_ece(y, p, w=None, bins=10):
    w = np.ones_like(p) if w is None else np.asarray(w, float)
    q = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(q, p, side="right") - 1, 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += w[m].sum() / w.sum() * abs(np.average(y[m], weights=w[m]) - np.average(p[m], weights=w[m]))
    return float(e)


def all_metrics(y, p, w):
    y = np.asarray(y).astype(int)
    p = np.asarray(p, float)
    ci, cs = calib_int_slope(y, p, w)
    return {"auc_w": w_auc(y, p, w), "auc": w_auc(y, p), "ap_w": w_ap(y, p, w), "ap": w_ap(y, p),
            "brier_w": w_brier(y, p, w), "brier": w_brier(y, p), "cal_int_w": ci, "cal_slope_w": cs,
            "ece_w": w_ece(y, p, w), "prev_w": float(np.average(y, weights=w)), "n": int(len(y)),
            "cases": int(y.sum())}


class Platt:
    """Logistic recalibration of logit(p), fitted on inner out-of-fold predictions only (Eq. 11)."""

    def fit(self, p, y, w=None):
        lr = LogisticRegression(C=1e6, max_iter=1000)
        lr.fit(logit(np.clip(p, 1e-6, 1 - 1e-6)).reshape(-1, 1), y, sample_weight=w)
        self.a, self.b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        return self

    def transform(self, p):
        return expit(self.a * logit(np.clip(p, 1e-6, 1 - 1e-6)) + self.b)
