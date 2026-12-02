"""Review 6: per-client debiasing (Zhou & Goel 2025, FT variant; src/fedbcd/localft.py) for the supplement. One model per client, so it is not
ranked with the single-model methods of Table 2. Rows: FedAvg, local fine-tuning WITHOUT a fairness term (personalization only, <src>_lce),
local fairness fine-tuning (<src>_lft, matched budget: 6 alphas x 4 checkpoints), and the two Fed-BCD rules (from main_table.json).
Same selection rule as Table 2. Writes out/tab_lft.tex.  Usage: python -m src.report.lft_table
"""
import json
import numpy as np
from .fed_report import RES, ROOT
from .main_table import SETS, logs, pick

M = json.load(open(RES / "main_table.json"))
rows = {k: {} for k in ("fedavg", "lce", "lft", "pen", "sw")}
for p, _ in SETS:
    for k in ("lce", "lft"):
        v = []
        for s in (0, 1, 2):
            L = logs(p, s, (f"_{k}",)); f = RES / f"{p}_s{s}_{k}" / "log.jsonl"
            if not f.exists(): break
            base = next(json.loads(l) for l in open(f) if json.loads(l)["method"] == "fedavg")
            c = [r for rs in L.values() for r in rs]
            q = pick(base, c); v.append((abs(q["test"]["EOD"]), q["test"]["acc"]))
            if k == "lft": rows["fedavg"].setdefault(p, []).append((abs(base["test"]["EOD"]), base["test"]["acc"]))
        if len(v) == 3: rows[k][p] = v
    for k in ("pen", "sw"): rows[k][p] = [(x[0], x[1]) for x in M[p][k]]
cell = lambda v: "-- & --" if v is None or len(v) < 3 else f"{np.mean([x[0] for x in v]):.3f}".lstrip("0") + f" & {100*np.mean([x[1] for x in v]):.1f}"
labs = {"fedavg": "FedAvg", "lce": "local FT, no fairness term", "lft": "local fairness FT~\\cite{zhou2025postfl}", "pen": "Fed-BCD, penalty rule",
        "sw": "Fed-BCD, switching rule"}
n = len(SETS)
L = ["\\begin{tabular}{@{}l" + "|cc" * n + "@{}}", "\\toprule", " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{nm}}}" for _, nm in SETS) + "\\\\",
     "Method & " + " & ".join(["$|$EOD$|$ & Acc"] * n) + "\\\\", "\\midrule"]
for k in ("fedavg", "lce", "lft", "pen", "sw"):
    if k == "pen": L.append("\\midrule")
    L.append(labs[k] + " & " + " & ".join(cell(rows[k].get(p)) for p, _ in SETS) + "\\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(ROOT / "out" / "tab_lft.tex", "w").write("\n".join(L) + "\n")
for k in rows: print(k, {p: (round(float(np.mean([x[0] for x in v])), 3), round(100 * float(np.mean([x[1] for x in v])), 1)) for p, v in rows[k].items()})
