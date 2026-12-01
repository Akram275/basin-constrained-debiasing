"""Review 2, W1: supplement table for Corollary 3 (non-stationary capacity) from results/fed_acs/cap_corr.json (src/capacity/cap_corr.py).
Per setting, mean over 3 seeds of: ||grad L(theta*)||, free slack gamma'H^{-1}gamma/2 / L*, eps_fair / L* (Corollary 3), and at three slacks the
fraction of the fairness-split gap predicted by Theorem 1, by Corollary 3 (both capped at 1) and removed by certified Fed-BCD (switching).
Writes out/tab_capcor.tex.  Usage: python -m src.report.capcor_tex
"""
import json
import math

import numpy as np

from .fed_report import RES

SETS = [("income", "ACSIncome"), ("pubcov", "ACSPubCov"), ("adult_a0.5", "Adult"), ("adult_a5", "Adult, Dir(5)"), ("celeba_attr", "CelebA"),
        ("bios_surgeon", "Bios")]
EPS = ("0.001", "0.01", "0.03")
d = json.load(open(RES / "cap_corr.json"))
f2 = lambda x: f"{x:.2f}".replace("0.", ".") if x < 1 - 5e-3 else "1"
L = [r"\begin{tabular}{l@{\hspace{6pt}}ccc" + "|ccc" * len(EPS) + "}", r"\toprule",
     r" & & & & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{$\varepsilon={e.replace('0.', '.')}\,\Lc^\star$}}" for e in EPS) + r"\\",
     r"Setting & $\|\gamma\|$ & free$/\Lc^\star$ & $\varepsilon_{\mathrm{fair}}/\Lc^\star$ & " + " & ".join(["Th.\\,1 & Cor.\\,3 & ach."] * len(EPS)) + r"\\",
     r"\midrule"]
for p, name in SETS:
    v = [d[f"{p}_s{s}"] for s in (0, 1, 2)]
    gn = np.mean([x["grad_norm"] for x in v]); free = np.mean([x["a"] / 2 / x["L_star"] for x in v])
    ef = np.mean([((x["U_star"] - x["b"]) ** 2 / (2 * x["q"]) - x["a"] / 2) / x["L_star"] for x in v])
    row = [name, f"{gn:.3f}".replace("0.", "."), f"{free:.3f}".replace("0.", "."), "$" + f"{ef:+.3f}".replace("0.", ".") + "$"]
    for e in EPS:
        row += [f2(np.mean([min(1, x["pred_raw"][e]) for x in v])), f2(np.mean([min(1, max(0, x["pred_ns_raw"][e])) for x in v])),
                f2(np.mean([x["ach"][e] for x in v]))]
    L.append(" & ".join(row) + r"\\")
L += [r"\bottomrule", r"\end{tabular}"]
open(RES.parents[1] / "out" / "tab_capcor.tex", "w").write("\n".join(L) + "\n")
print("\n".join(L))
