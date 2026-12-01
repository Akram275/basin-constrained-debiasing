"""Supplement table for review W3: test |EOD| mean +- std over 3 seeds for Fed-BCD and every method that uses federated statistics of the
sensitive attribute, next to the paper's baselines. Reads results/fed_acs/w3_table.json (written by src.report.w3_table), writes out/tab_w3.tex.
Usage: python -m src.report.w3_tex
"""
import json

import numpy as np

from .fed_report import RES, ROOT

T = json.load(open(RES / "w3_table.json"))
SETS = [("income", "ACSIncome"), ("pubcov", "ACSPubCov"), ("adult_a0.5", "Adult"), ("adult_a5", "Adult, Dir(5)"), ("celeba_attr", "CelebA"),
        ("bios_surgeon", "Bios"), ("lora_bios", "Bios-LoRA")]
COLS = [("FedAvg", "FedAvg"), ("Penalty (cert)", "Penalty"), ("Fed-BCD", "Switching"), ("Global penalty", "Pen.$^*$"), ("FedFair", "FedFair-A"),
        ("FedFair-SGD", "FedFair-S"), ("FedFB", "FedFB"), ("Local penalty", "Local pen."), ("FairFed", "FairFed")]
L = ["\\begin{tabular}{@{}l" + "c" * len(COLS) + "@{}}", "\\toprule",
     " & & \\multicolumn{2}{c}{Fed-BCD (ours)}" + " &" * (len(COLS) - 3) + "\\\\", "\\cmidrule(lr){3-4}", " & " + " & ".join(n for _, n in COLS) + "\\\\", "\\midrule"]
for p, name in SETS:
    r = T[p]; m = {f: np.mean([x[0] for x in r[f]]) for f, _ in COLS}
    best = min(m[f] for f, _ in COLS if f != "FedAvg")
    cell = lambda f: (lambda s: f"\\textbf{{{s}}}" if f != "FedAvg" and round(m[f], 3) == round(best, 3) else s)(
        f"{m[f]:.3f}"[1:] + f"\\,{{\\scriptsize$\\pm${np.std([x[0] for x in r[f]]):.3f}"[0:] .replace("0.", ".") + "}")
    L.append(f"{name} & " + " & ".join(cell(f) for f, _ in COLS) + "\\\\")
L += ["\\bottomrule", "\\end{tabular}"]
(ROOT / "out" / "tab_w3.tex").write_text("\n".join(L) + "\n"); print("\n".join(L))
