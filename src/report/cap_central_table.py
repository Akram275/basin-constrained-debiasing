"""Basin restructure, test B: table of the centralized capacity validation (results/cap_central/*.json from src/capacity/cap_central.py).
Per setting, mean over seeds: gain at the true basin boundary along G^{-1}g / Theorem-1 stationary prediction at eps = 1e-3, 1e-2, 1e-1 L*,
gain along the plain gradient / along G^{-1}g (Corollary 2), iterated probe / along G^{-1}g, the predicted price of exact fairness
(Theorem 1, units of L*) and the median smallest tested slack where the better of the line and the probe removes 95% of the gap.
Writes out/tab_central.tex.  Usage: python -m src.report.cap_central_table
"""
import collections
import glob
import json

import numpy as np

from .fed_report import ROOT

NAMES = {"income": "ACSIncome", "pubcov": "ACSPubCov", "adult_a0.5": "Adult", "celeba_attr": "CelebA", "bios_surgeon": "Bios"}
E = ["0.001", "0.003", "0.01", "0.03", "0.1"]
R = collections.defaultdict(list)
for f in sorted(glob.glob(str(ROOT / "results" / "cap_central" / "*.json"))):
    r = json.load(open(f)); R[r["setting"]].append(r)
g2 = lambda x: f"{x:.2f}".lstrip("0") if x < 1 else f"{x:.2f}"
L = ["\\begin{tabular}{@{}l@{\\hspace{4pt}}ccc|c|cc|cc@{}}", "\\toprule",
     " & \\multicolumn{3}{c|}{line / predicted} & grad & \\multicolumn{2}{c|}{probe / line} & \\multicolumn{2}{c}{$\\varepsilon_{\\mathrm{fair}}/\\Lc^\\star$}\\\\",
     "Setting & $10^{-3}$ & $10^{-2}$ & $10^{-1}$ & $10^{-3}$ & $10^{-3}$ & $10^{-2}$ & pred. & 95\\%\\\\", "\\midrule"]
viol, tot, ratios = 0, 0, []
for p, nm in NAMES.items():
    rs = R[p]
    m = lambda e, k, d=None: np.mean([r["eps"][e][k] / (r["eps"][e][d] if d else 1) for r in rs])
    first = []
    for r in rs:
        fs = next((float(e) for e in E if max(r["eps"][e]["line_G"], r["eps"][e]["probe"]) >= .95), None)
        first.append(fs if fs is not None else float("inf")); tot += 1
        viol += fs is not None and fs < r["eps_fair_pred"]
        if fs is not None: ratios.append((p, fs / max(r["eps_fair_pred"], 1e-6)))
    ef = np.mean([r["eps_fair_pred"] for r in rs]); fm = np.median(first)
    fstr = "$>.1$" if not np.isfinite(fm) else (f"{fm:g}".lstrip("0") if fm < 1 else f"{fm:g}")
    L.append(f"{nm} & {g2(m('0.001','line_G','pred_raw'))} & {g2(m('0.01','line_G','pred_raw'))} & {g2(m('0.1','line_G','pred_raw'))} & "
             f"{g2(m('0.001','line_g','line_G'))} & {g2(m('0.001','probe','line_G'))} & {g2(m('0.01','probe','line_G'))} & "
             f"{ef:.3f}".replace("0.", ".") + f" & {fstr}\\\\")
    print(nm, len(rs), "seeds | first95", first, "| eps_fair", [round(r["eps_fair_pred"], 4) for r in rs], "| grad", [f"{r['grad_norm_L']:.1e}" for r in rs])
L += ["\\bottomrule", "\\end{tabular}"]
open(ROOT / "out" / "tab_central.tex", "w").write("\n".join(L) + "\n")
print("\n".join(L)); print(f"price undercut (95% reached below predicted eps_fair): {viol}/{tot}")
print("needed/predicted by setting:", {p: [round(x, 1) for q, x in ratios if q == p] for p in NAMES})


def rng(x):
    """Range of values as a compact LaTeX string."""
    a, b = f"{min(x):.0e}", f"{max(x):.0e}"
    return a if a == b else f"{a}--{b}"


def per_seed():
    """Supplement table: per-seed details of the centralized validation (out/tab_central_seeds.tex)."""
    rows = [r"\begin{tabular}{lrccc|ccccc|ccccc}", r"\toprule",
            r"Setting & $P$ & $\|\gamma\|$ & $\varphi/\Lc^\star$ & neg. & \multicolumn{5}{c|}{$\varepsilon_{\mathrm{fair}}/\Lc^\star$ predicted (seeds 0--4)}"
            r" & \multicolumn{5}{c}{needed slack}\\", r"\midrule"]
    for p, nm in NAMES.items():
        rs = sorted(R[p], key=lambda r: r["seed"])
        fs = [next((float(e) for e in E if max(r["eps"][e]["line_G"], r["eps"][e]["probe"]) >= .95), None) for r in rs]
        gn = [r["grad_norm_L"] for r in rs]; fr = [r["free_over_L"] for r in rs]
        rows.append(f"{nm} & {rs[0]['P']} & {rng(gn)} & {rng(fr)} & {sum(r['H_negative_curvature'] for r in rs)}/5 & "
                    + " & ".join(f"${r['eps_fair_pred']:+.3f}$".replace("0.", ".") for r in rs) + " & "
                    + " & ".join("$>.1$" if f is None else f"{f:g}".replace("0.", ".") for f in fs) + r"\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    open(ROOT / "out" / "tab_central_seeds.tex", "w").write("\n".join(rows).replace("e-0", "e-") + "\n")


if __name__ == "__main__":
    per_seed()
