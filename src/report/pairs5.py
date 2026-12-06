"""Review 11, W4: paired tests of the penalty rule against FedFB, the local penalty and the post-hoc local penalty.
3 seeds (Table 2, all six settings) and 5 seeds (seeds 3-4 from scripts/run_seeds34.sh, five frozen-encoder settings, no Bios-LoRA).
FedFB and the local penalty are taken at the better of their two training budgets (40 or 340 rounds, by mean test gap, which favours them),
as in the ranking of the paper. A setting counts only if both methods have a selected model on every seed. Writes results/fed_acs/pairs5.json.
Usage: python -m src.report.pairs5
"""
import json

import numpy as np
from scipy.stats import wilcoxon

from .fed_report import RES
from .main_table import SETS, setting

OTHERS = {"fedfair": "FedFair", "fedfb": "FedFB", "locreg": "local penalty", "ftloc": "post-hoc local penalty"}
out = {}
for tag, sets, seeds in (("3 seeds", [p for p, _ in SETS], (0, 1, 2)), ("5 seeds", [p for p, _ in SETS if p != "lora_bios"], (0, 1, 2, 3, 4))):
    R = {p: setting(p, seeds) for p in sets}
    out[tag] = {}
    for k, name in OTHERS.items():
        a, b = [], []
        for p in sets:
            r = R[p]
            if "pen" not in r or k not in r: continue
            kk, k2 = k, k + "340"
            if k2 in r and len(r[k2]) == len(seeds) and np.mean([x[0] for x in r[k2]]) < np.mean([x[0] for x in r[k]]): kk = k2
            if len(r["pen"]) != len(seeds) or len(r[kk]) != len(seeds): print("  skip", tag, p, kk, len(r.get("pen", [])), len(r[kk])); continue
            a += [x[0] for x in r["pen"]]; b += [x[0] for x in r[kk]]
            if tag == "5 seeds": print("  ", p, k, "->", kk)
        a, b = np.array(a), np.array(b)
        if len(a) == 0: continue
        res = dict(n=len(a), pen_smaller=int((a < b).sum()), p=float(wilcoxon(a, b).pvalue), mean_pen=float(a.mean()), mean_other=float(b.mean()))
        out[tag][k] = res
        print(f"{tag}: penalty rule vs {name:24s} pairs {res['n']:2d}, penalty smaller in {res['pen_smaller']:2d}, Wilcoxon p={res['p']:.3f}")
    if tag == "5 seeds":
        for p in sets:
            r = R[p]; print("  ", p, {k: [round(x[0], 3) for x in r[k]] for k in ("fedavg", "pen", "fedfb", "locreg", "ftloc") if k in r})
json.dump(out, open(RES / "pairs5.json", "w"), indent=1)
