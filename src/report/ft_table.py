"""Review 10: post-hoc federated fine-tuning with LOCAL steps (src/fedbcd/fed_acs.py fedft, scripts/run_ft.sh) for the supplement.
Rows: FedAvg, Fed-BCD penalty rule (one full-batch server step per round), the pooled-gap gradient share with 10 local Adam steps per round
(ftglob, our estimator, not ranked), and the local gap penalty with the same local steps (ftloc, ranked in Table 2). Same lambda grid,
checkpoints, certificate and selection rule. Bios-LoRA is not run. Reads results/fed_acs/main_table.json (run src.report.main_table first).
Writes out/tab_ft.tex.  Usage: python -m src.report.ft_table
"""
import json

import numpy as np

from .fed_report import RES, ROOT
from .main_table import SETS

M = json.load(open(RES / "main_table.json"))
S = [(p, nm) for p, nm in SETS if p != "lora_bios"]
labs = {"fedavg": "FedAvg", "pen": "Fed-BCD, penalty rule (1 server step)", "ftglob": "pooled gap, 10 local steps",
        "ftloc": "local gaps, 10 local steps"}
cell = lambda v: "-- & --" if not v or len(v) < 3 else f"{np.mean([x[0] for x in v]):.3f}".lstrip("0") + f" & {100*np.mean([x[1] for x in v]):.1f}"
n = len(S)
L = ["\\begin{tabular}{@{}l" + "|cc" * n + "@{}}", "\\toprule", " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{nm}}}" for _, nm in S) + "\\\\",
     "Method & " + " & ".join(["$|$EOD$|$ & Acc"] * n) + "\\\\", "\\midrule"]
for k in labs:
    L.append(labs[k] + " & " + " & ".join(cell(M[p].get(k)) for p, _ in S) + "\\\\")
L.append("\\midrule")
L.append("seeds ahead of the penalty rule (pooled / local) & " + " & ".join(
    "\\multicolumn{2}{c}{" + " / ".join(str(sum(M[p][k][i][0] < M[p]["pen"][i][0] for i in range(3))) for k in ("ftglob", "ftloc")) + "}"
    for p, _ in S) + "\\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(ROOT / "out" / "tab_ft.tex", "w").write("\n".join(L) + "\n")
for k in labs:
    print(k, {p: (round(float(np.mean([x[0] for x in M[p][k]])), 4), [x[2] for x in M[p][k]]) for p, _ in S})
