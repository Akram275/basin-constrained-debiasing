"""Review 11, W2: per-setting table of Fed-BCD from the 40-round and the 340-round FedAvg model (mean of seeds 0-2),
from results/fed_acs/conv_start.json
(run src.capacity.conv_start first). Writes out/tab_conv.tex.  Usage: python -m src.report.conv_table
"""
import json

import numpy as np

from .fed_report import RES, ROOT

NAMES = {"income": "ACSIncome", "pubcov": "ACSPubCov", "adult_a0.5": "Adult", "celeba_attr": "CelebA", "bios_surgeon": "Bios"}
o = json.load(open(RES / "conv_start.json"))
g = lambda x: f"{x:.3f}".lstrip("0")
L = ["\\begin{tabular}{@{}l|cc|cc|cc|cc|cc@{}}", "\\toprule",
     " & \\multicolumn{2}{c|}{FedAvg} & \\multicolumn{2}{c|}{penalty rule} & \\multicolumn{2}{c|}{switching rule} & \\multicolumn{2}{c|}{$\\|\\gamma\\|$} & \\multicolumn{2}{c}{free$/\\Lc^\\star$}\\\\",
     "Setting & 40 & 340 & 40 & 340 & 40 & 340 & 40 & 340 & 40 & 340\\\\", "\\midrule"]
for p, nm in NAMES.items():
    ks = [k for k in o if k.rsplit("_s", 1)[0] == p]
    r = {f: np.mean([o[k][f][0] if isinstance(o[k][f], list) else o[k][f] for k in ks]) for f in
         ("fedavg40", "fedavg340", "pen40", "pen340", "sw40", "sw340", "grad40", "grad340", "free40", "free340")}
    r = {f: [v] if f[:2] in ("fe", "pe", "sw") and not f.startswith("free") else v for f, v in r.items()}
    L.append(f"{nm} & {g(r['fedavg40'][0])} & {g(r['fedavg340'][0])} & {g(r['pen40'][0])} & {g(r['pen340'][0])} & {g(r['sw40'][0])} & {g(r['sw340'][0])}"
             f" & {r['grad40']:.3f} & {r['grad340']:.3f} & {g(r['free40'])} & {g(r['free340'])}\\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(ROOT / "out" / "tab_conv.tex", "w").write("\n".join(L) + "\n")
print("\n".join(L))
