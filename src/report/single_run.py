"""Review round 8, W2: what does ONE Fed-BCD run achieve (a single lambda or eps, no grid)? Same candidates, certificate and selection
rule as src/report/main_table.py (4 certified checkpoints of that run, within one accuracy point of FedAvg on the selection split, smallest
selection |EOD|), restricted to one hyperparameter value. Prints the mean test |EOD| per setting and the fraction of the FedAvg gap
removed, for every value. Usage: python -m src.report.single_run"""
import collections
import numpy as np
from .main_table import SETS, FAMS, P2, pick
from .fed_report import load_seed, with_w3

out = collections.defaultdict(dict)
for p, name in SETS:
    lora = p == "lora_bios"; rs_ = P2[1] if lora else P2[0]
    for s in (0, 1, 2):
        try: R = with_w3(load_seed(p, s), p, s)
        except (FileNotFoundError, IndexError): continue
        base = R["fedavg"][0]; g0 = abs(base["test"]["EOD"])
        for fam in ("pen", "sw"):
            _, _, _, _, _, mp, cert, _ = FAMS[fam]
            vals = sorted({m for m in R if mp(m)}, key=lambda m: float(m.split(":")[1]))
            for m in vals:
                c = [r for r in R[m] if r.get("round", -1) in rs_ and cert(m, r)]
                q = pick(base, c)
                out[(fam, m)].setdefault(name, []).append((abs(q["test"]["EOD"]), 1 - abs(q["test"]["EOD"]) / g0, q["test"]["acc"] - base["test"]["acc"]))
names = [n for _, n in SETS]
print("value".ljust(16) + "".join(n[:9].rjust(11) for n in names) + "   mean removed")
for k, d in out.items():
    fr = [np.mean([x[1] for x in d[n]]) for n in names if n in d]
    print(k[1].ljust(16) + "".join((f"{np.mean([x[0] for x in d[n]]):.3f}/{100*np.mean([x[1] for x in d[n]]):3.0f}%" if n in d else "-").rjust(11) for n in names)
          + f"   {100*np.mean(fr):.0f}% (min {100*min(fr):.0f}%)")

# LaTeX table for the supplement (Sec. 6)
lab = lambda m: (r"penalty, $\lambda=" if m.startswith("fedpen") else r"switching, $\varepsilon=") + m.split(":")[1] + (r"$" if m.startswith("fedpen") else r"\Lc^\star$")
print(r"""\begin{table}[h]
\centering\footnotesize
\setlength{\tabcolsep}{3pt}
\caption{One Fed-BCD run per hyperparameter value, without the grid: test $|$EOD$|$ and percentage of the FedAvg gap removed, mean of 3 seeds,
with the candidates, certificate and selection rule of Table~3 of the paper restricted to the 4 checkpoints of that run (\texttt{src/single\_run.py}).
Bios-LoRA uses $\lambda\in\{1,10,100\}$ and $\varepsilon\in\{.03,.1,.3\}$.}
\label{tab:single}
\begin{tabular}{l""" + "c" * len(names) + r"""c}
\toprule
Run & """ + " & ".join(names) + r""" & mean \\
\midrule""")
for k, d in out.items():
    fr = [np.mean([x[1] for x in d[n]]) for n in names if n in d]
    cells = [(f"{np.mean([x[0] for x in d[n]]):.3f} ({100*np.mean([x[1] for x in d[n]]):.0f})".replace("0.", ".", 1) if n in d else "--") for n in names]
    print(lab(k[1]) + " & " + " & ".join(cells) + f" & {100*np.mean(fr):.0f}\\% \\\\")
print(r"""\bottomrule
\end{tabular}
\end{table}""")
