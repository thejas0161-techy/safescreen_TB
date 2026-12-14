"""Class-conditional (Mondrian) split-conformal prediction for the "Not sure" decision.

Using a held-out CALIBRATION set, for each class k we find how unusual the model's
probability for k can be for genuine class-k cases. A new X-ray's prediction SET then
contains class k if its probability is not unusually low for that class:
    set = {Normal} -> "Likely normal"     set = {TB} -> "Likely TB"
    set = both or neither -> "Not sure, refer to a doctor"
Guarantee (if new data resembles the calibration data): a true TB case is missing from the set
(and so could be called "Likely normal") at most ALPHA of the time.
"""
import numpy as np
from . import config as C

LIKELY_TB = "Likely TB - refer for confirmation"
LIKELY_NORMAL = "Likely normal"
NOT_SURE = "Not sure - refer to a doctor"


def decide(p_tb, lo, hi):
    if p_tb >= hi:
        return LIKELY_TB
    if p_tb <= lo:
        return LIKELY_NORMAL
    return NOT_SURE


def _q(scores, alpha):
    n = len(scores)
    if n == 0:
        return 1.0
    level = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
    return float(np.quantile(scores, level, method="higher"))


def conformal_band(y_cal, p_cal, alpha=None):
    """Returns (lo, hi, info): P(TB) <= lo -> Likely normal, >= hi -> Likely TB, else Not sure."""
    alpha = C.CONFORMAL_ALPHA if alpha is None else alpha
    y_cal = np.asarray(y_cal); p_cal = np.asarray(p_cal)
    t_normal = _q(p_cal[y_cal == 0], alpha)            # Normal is in the set while P(TB) <= t_normal
    t_tb = 1.0 - _q(1.0 - p_cal[y_cal == 1], alpha)    # TB is in the set while P(TB) >= t_tb
    lo, hi = float(min(t_normal, t_tb)), float(max(t_normal, t_tb))
    return round(lo, 4), round(hi, 4), {"alpha": alpha, "t_normal": t_normal, "t_tb": t_tb,
                                        "n_cal_normal": int((y_cal == 0).sum()), "n_cal_tb": int((y_cal == 1).sum())}


def band_stats(y, p, lo, hi):
    """Coverage, accuracy on answered cases, and 'referral-safe recall'
    (share of TB cases that are NOT called 'Likely normal')."""
    y = np.asarray(y); p = np.asarray(p)
    answered = (p <= lo) | (p >= hi)
    pred = (p >= hi).astype(int)
    cov = float(answered.mean())
    acc = float((pred[answered] == y[answered]).mean()) if answered.any() else float("nan")
    n_tb = max(int(y.sum()), 1)
    missed = int(((y == 1) & (p <= lo)).sum())
    return {"coverage": cov, "accuracy_when_answering": acc,
            "referral_safe_recall": 1 - missed / n_tb, "tb_called_normal": missed,
            "answered": int(answered.sum()), "total": int(len(y))}
