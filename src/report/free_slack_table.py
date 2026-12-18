"""Review round 5, W1: table of the direct free-slack measurement (results/free_slack, src/capacity/free_slack.py)."""
import json, glob, collections
import numpy as np

NAMES = {"income": "ACSIncome", "pubcov": "ACSPubCov", "adult_a0.5": "Adult", "adult_a5": "Adult, Dir(5)",
         "celeba_attr": "CelebA", "bios_surgeon": "Bios"}
R = collections.defaultdict(list)
for f in sorted(glob.glob("results/free_slack/*.json")):
    d = json.load(open(f))
    assert abs(d["phi_over_L"] - d["check_vs_cap_multi"]["phi_over_L"]) < 1e-4, f
    assert d["lbfgs_monotone"], f
    R[(d["kind"], d["setting"])].append(d)

def row(L):
    """Table row summarizing the free slack over a group of models."""
    phi = np.array([d["phi_over_L"] for d in L])
    nw = np.array([d["newton_drop_over_L"] for d in L])
    ln = np.array([d["line_best_drop_over_L"] for d in L])
    l100 = np.array([d["lbfgs_drop_over_L"]["100"] for d in L])
    l3k = np.array([d["lbfgs_drop_over_L"]["3000"] for d in L])
    red = np.array([1 - abs(d["U_after_descent"][0]) / abs(d["U_star"][0]) for d in L])
    return phi, nw, ln, l100, l3k, red

f3 = lambda x: f"{x:.3f}".replace("0.", ".", 1) if x >= 0 else "$-$" + f"{-x:.3f}".replace("0.", ".", 1)
pc = lambda x: ("$-$" if round(100 * x) < 0 else "") + f"{abs(round(100 * x)):.0f}"
lines = []
for kind, hdr in (("fed", "FedAvg"), ("central", "Centralized")):
    lines.append(r"\midrule" + "\n" + r"\multicolumn{7}{l}{\emph{" + hdr + r" models}}\\")
    for p, n in NAMES.items():
        if (kind, p) not in R: continue
        phi, nw, ln, l100, l3k, red = row(R[(kind, p)])
        ratio = l3k / phi
        rs = f"{ratio.min():.1f}--{ratio.max():.1f}" if phi.min() > 1e-3 else "--"
        lines.append(f"{n} & {f3(phi.mean())} & {f3(nw.mean())} & {f3(ln.mean())} & {f3(l3k.mean())} & {rs} & "
                     f"{pc(red.min())}--{pc(red.max())}\\\\")
tab = r"""\begin{table}[t]
\centering\small
\caption{Direct measurement of the free slack (losses in units of $\Lc^\star$, means over seeds). Newton: change of the guard loss along
the full step $-\Hs^{-1}\gamma$ (negative means it rises), line: best point on $\theta^\star-t\Hs^{-1}\gamma$, $t\in\{.25,\dots,2\}$. L-BFGS:
decrease after 3000 monotone full-batch iterations, and its ratio to $\varphi$ (when $\varphi>10^{-3}\Lc^\star$). Last column: reduction of
$|\mathrm{EOD}|$ by this plain descent, range over seeds.}
\label{tab:freeslack}
\begin{tabular}{lrrrrrr}
\toprule
Setting & $\varphi$ & Newton & line & L-BFGS & L-BFGS$/\varphi$ & $|$EOD$|$ red.\ (\%)\\
""" + "\n".join(lines) + "\n" + r"""\bottomrule
\end{tabular}
\end{table}"""
print(tab)
fed = [d for (k, p), L in R.items() if k == "fed" for d in L]
r = [d["lbfgs_drop_over_L"]["3000"] / d["phi_over_L"] for d in fed]
r100 = [d["lbfgs_drop_over_L"]["100"] / d["phi_over_L"] for d in fed]
print("% fed ratio 3000:", round(min(r), 2), round(max(r), 2), " 100:", round(min(r100), 2), round(max(r100), 2),
      " newton rises at", sum(d["newton_drop_over_L"] < 0 for d in fed), "/", len(fed))
for p in NAMES:
    if ("fed", p) in R:
        print("%", p, "EOD red", [round(1 - abs(d["U_after_descent"][0]) / abs(d["U_star"][0]), 3) for d in R[("fed", p)]],
              "FPD", [(round(d["U_star"][1], 3), round(d["U_after_descent"][1], 3)) for d in R[("fed", p)]])
