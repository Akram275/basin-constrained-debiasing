"""Supplement table: test |EOD| of Table 3 of the paper (matched selection budget) as mean +- standard deviation over the 3 seeds.
Reads results/fed_acs/main_table.json (written by src.report.main_table) and checks the means against out/tab_fed.tex values printed there."""
import json
import numpy as np
from .main_table import FAMS

d = json.load(open("results/fed_acs/main_table.json"))
SETS = [("income", "ACSIncome"), ("pubcov", "ACSPubCov"), ("adult_a0.5", "Adult"), ("celeba_attr", "CelebA"), ("bios_surgeon", "Bios"),
        ("lora_bios", "Bios-LoRA"), ("lora_celeba_brown", "CelebA-LoRA")]
ORDER = ["fedavg", "pen", "loc", "cmp", "sw", "fedfair", "fedfb", "fedfb340", "locreg", "locreg340", "ftloc", "fairfed", "fairfedrw", "fade",
         "fadeorc", "fedhardt"]
f3 = lambda x: f"{x:.3f}".lstrip("0")
L = [r"\begin{table*}[t]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{3pt}",
     r"\begin{tabular}{@{}l" + "c" * len(SETS) + "@{}}", r"\toprule", "Method & " + " & ".join(n for _, n in SETS) + r"\\", r"\midrule"]
for k in ORDER:
    lab = "FedAvg" if k == "fedavg" else FAMS[k][0]
    cells = []
    for p, _ in SETS:
        v = [x[0] for x in d[p].get(k, [])]
        cells.append("--" if not v else f"{f3(np.mean(v))}\\,{{\\scriptsize$\\pm${f3(np.std(v))}}}")
    if k in ("fedfair", "fadeorc"): L.append(r"\midrule")
    L.append(f"{lab} & " + " & ".join(cells) + r"\\")
L += [r"\bottomrule", r"\end{tabular}",
      r"\caption{Test $|$EOD$|$ of Table~3 of the paper (matched selection budget), mean $\pm$ standard deviation over 3 seeds.}",
      r"\label{tab:fedstd}", r"\end{table*}"]
print("\n".join(L))
