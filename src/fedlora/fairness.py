"""Signed group-fairness metrics. Convention: S=1 female, Y=1 nurse.

  SPD = P(Yhat=1 | S=1) - P(Yhat=1 | S=0)
  EOD = TPR(S=1) - TPR(S=0)
  FPD = FPR(S=1) - FPR(S=0)
Soft versions ("_soft") replace Yhat by p(Y=1|x), as in FADE's EOD_E/SPD_E.
Also returns the per-group counts, so global metrics can be rebuilt exactly
from summed client counts (the secure-count protocol).
"""
from __future__ import annotations

import numpy as np


def _gap(v, mask1, mask0):
    """Mean of v on mask1 minus mean on mask0 (NaN if a cell is empty)."""
    if mask1.sum() == 0 or mask0.sum() == 0:
        return float("nan")
    return float(v[mask1].mean() - v[mask0].mean())


def metrics(prob, y, s):
    """Accuracy and hard/soft EOD, SPD, FPD of probabilities prob for labels y and attribute s."""
    prob = np.asarray(prob, dtype=np.float64)
    y = np.asarray(y)
    s = np.asarray(s)
    yhat = (prob >= 0.5).astype(np.float64)
    f, m = s == 1, s == 0
    out = {
        "acc": float((yhat == y).mean()),
        "SPD": _gap(yhat, f, m),
        "EOD": _gap(yhat, f & (y == 1), m & (y == 1)),
        "FPD": _gap(yhat, f & (y == 0), m & (y == 0)),
        "SPD_soft": _gap(prob, f, m),
        "EOD_soft": _gap(prob, f & (y == 1), m & (y == 1)),
        "FPD_soft": _gap(prob, f & (y == 0), m & (y == 0)),
    }
    # sufficient statistics: for each (s, y) cell, count and number predicted positive
    counts = {}
    for a in (0, 1):
        for b in (0, 1):
            c = (s == a) & (y == b)
            counts[f"n_s{a}y{b}"] = int(c.sum())
            counts[f"pos_s{a}y{b}"] = int(yhat[c].sum())
            counts[f"psum_s{a}y{b}"] = float(prob[c].sum())
    out["counts"] = counts
    return out


def metrics_from_counts(c):
    """Rebuild hard SPD/EOD/FPD from (summed) cell counts."""
    def rate(num, den):
        return num / den if den > 0 else float("nan")
    p1 = rate(c["pos_s1y0"] + c["pos_s1y1"], c["n_s1y0"] + c["n_s1y1"])
    p0 = rate(c["pos_s0y0"] + c["pos_s0y1"], c["n_s0y0"] + c["n_s0y1"])
    return {
        "SPD": p1 - p0,
        "EOD": rate(c["pos_s1y1"], c["n_s1y1"]) - rate(c["pos_s0y1"], c["n_s0y1"]),
        "FPD": rate(c["pos_s1y0"], c["n_s1y0"]) - rate(c["pos_s0y0"], c["n_s0y0"]),
    }
