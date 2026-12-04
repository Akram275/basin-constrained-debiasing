"""Review 7: Fed-BCD composed with FedFB (scripts/run_compose.sh). For each setting, seed and start (fb40 = the FedFB model of Table 2,
fb340 = the FedFB model of the 340-round row): the start model as retrained (check: matches Table 2), and the paper's selection rule over
{FedAvg, start, certified penalty-rule checkpoints at rounds 80,150,230,300 (Bios-LoRA 80,150), L_cert <= 1.3 L*(start)}.
Prints 3-seed means and per-seed wins; writes results/fed_acs/compose.json.  Usage: python -m src.report.compose_table
"""
import json
import numpy as np
from .fed_report import RES, load_seed
from .main_table import pick

SETS = ["income", "pubcov", "adult_a0.5", "celeba_attr", "bios_surgeon", "lora_bios"]
M = json.load(open(RES / "main_table.json")); out = {}
for p in SETS:
    for v, key in (("fb40", "fedfb"), ("fb340", "fedfb340")):
        rows = []
        if key not in M[p]: continue   # no 340-round runs on Bios-LoRA
        for s in (0, 1, 2):
            fa, fb = RES / f"{p}_s{s}_cst{v}" / "log.jsonl", RES / f"{p}_s{s}_cmp{v}" / "log.jsonl"
            meth, rnd = M[p][key][s][2].split("@")
            if meth != "fedavg" and not (fa.exists() and fb.exists()): break
            if meth == "fedavg":   # the selection rule kept FedAvg for this FedFB cell: composition = Fed-BCD from FedAvg (main_table)
                pen = M[p]["pen"][s]
                rows.append(dict(start=M[p][key][s][0], start_acc=M[p][key][s][1], table=M[p][key][s][0], comp=pen[0], comp_acc=pen[1],
                                 pick="(start = FedAvg) " + pen[2], pen=pen[0], n_cand=0)); continue
            A = [json.loads(l) for l in open(fa)]; B = [json.loads(l) for l in open(fb)]
            start = next((r for r in A if r["method"] == meth and r["round"] == int(rnd)), None)
            base = load_seed(p, s)["fedavg"][0]
            rr = {80, 150} if p == "lora_bios" else {80, 150, 230, 300}
            cands = [r for r in B if r["method"].startswith("fedpen:") and r.get("round", -1) in rr and r.get("L_cert", r.get("L", 9e9)) <= 1.3 * r.get("L_star", 0)]
            if start is None or not cands: break
            q = pick(base, [start] + cands)
            rows.append(dict(start=abs(start["test"]["EOD"]), start_acc=start["test"]["acc"], table=M[p][key][s][0], comp=abs(q["test"]["EOD"]),
                             comp_acc=q["test"]["acc"], pick=f"{q.get('method', 'fedavg')}@{q.get('round', -1)}", pen=M[p]["pen"][s][0], n_cand=len(cands)))
        if len(rows) < 3: continue
        out[f"{p}/{v}"] = rows
        f = lambda k: np.mean([r[k] for r in rows])
        print(f"{p:13s} {v:5s} FedFB start {f('start'):.3f} (Table 2: {f('table'):.3f}) acc {100*f('start_acc'):.1f} | FedFB+Fed-BCD {f('comp'):.3f} "
              f"acc {100*f('comp_acc'):.1f} | Fed-BCD from FedAvg {f('pen'):.3f} | comp<start {sum(r['comp'] < r['start'] for r in rows)}/3, "
              f"comp<pen {sum(r['comp'] < r['pen'] for r in rows)}/3 | picks {[r['pick'] for r in rows]}")
json.dump(out, open(RES / "compose.json", "w"), indent=1)

# supplement table (out/tab_compose.tex): both starts, 3-seed means, seeds where the composition has the smaller test gap
from .fed_report import ROOT
NAMES = dict(income="ACSIncome", pubcov="ACSPubCov", adult_a0_5="Adult", celeba_attr="CelebA", bios_surgeon="Bios", lora_bios="Bios-LoRA")
L = ["\\begin{tabular}{@{}l" + "cccc" * 2 + "@{}}", "\\toprule",
     " & \\multicolumn{4}{c}{from FedFB (paper, Table~2)} & \\multicolumn{4}{c}{from FedFB, 340 rounds}\\\\",
     "\\cmidrule(lr){2-5}\\cmidrule(l){6-9}",
     "Setting" + " & start & +Fed-BCD & Acc & seeds" * 2 + "\\\\", "\\midrule"]
for p in SETS:
    c = []
    for v in ("fb40", "fb340"):
        rows = out.get(f"{p}/{v}")
        if not rows: c.append("-- & -- & -- & --"); continue
        f = lambda k: np.mean([r[k] for r in rows])
        c.append(f"{f('start'):.3f} & {f('comp'):.3f} & {100 * f('comp_acc'):.1f} & {sum(r['comp'] < r['start'] for r in rows)}/3".replace("0.", "."))
    L.append(NAMES[p.replace(".", "_")] + " & " + " & ".join(c) + "\\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(ROOT / "out" / "tab_compose.tex", "w").write("\n".join(L) + "\n")
