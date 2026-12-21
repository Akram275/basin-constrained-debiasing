"""Review 11, W4: paired tests of the penalty rule against FedFB, the local penalty and the post-hoc local penalty.
3 seeds (the seven ranked settings: Table 3 of the paper and frozen Bios) and 5 seeds (seeds 3-4 from scripts/run_seeds34.sh, five frozen-encoder settings, no Bios-LoRA).
FedFB and the local penalty are taken at the better of their two training budgets (40 or 340 rounds), chosen by the mean gap on the
selection split (main_table.better_budget), as in the ranking of the paper. A setting counts only if both methods have a selected model on every seed. Writes results/fed_acs/pairs5.json.
Usage: python -m src.report.pairs5
"""
import json

import numpy as np
from scipy.stats import wilcoxon

from .fed_report import RES
from .main_table import RANKED, better_budget, setting

OTHERS = {"fedfair": "FedFair", "fedfb": "FedFB", "locreg": "local penalty", "ftloc": "post-hoc local penalty"}
out = {}
for tag, sets, seeds in (("3 seeds", [p for p, _ in RANKED], (0, 1, 2)), ("5 seeds", [p for p, _ in RANKED if not p.startswith("lora_")], (0, 1, 2, 3, 4))):
    R = {p: setting(p, seeds) for p in sets}
    out[tag] = {}
    for k, name in OTHERS.items():
        a, b = [], []
        for p in sets:
            r = R[p]
            if "pen" not in r or k not in r: continue
            kk = better_budget(r, k, len(seeds))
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
# Holm adjustment over the four tests quoted in the paper (FedFair on 3 seeds, FedFB and both local penalties on 5 seeds)
TESTS = [("3 seeds", "fedfair"), ("5 seeds", "fedfb"), ("5 seeds", "locreg"), ("5 seeds", "ftloc")]
ps = sorted((out[t][k]["p"], t, k) for t, k in TESTS if k in out[t]); run = 0.0
for i, (pv, t, k) in enumerate(ps):
    run = max(run, min(1.0, (len(ps) - i) * pv)); out[t][k]["p_holm"] = run
    print(f"Holm: {t} {OTHERS[k]:24s} raw p={pv:.4f} adjusted p={run:.3f} ({out[t][k]['pen_smaller']}/{out[t][k]['n']})")
json.dump(out, open(RES / "pairs5.json", "w"), indent=1)

# supplement table (out/tab_seeds5.tex): 5-seed mean test |EOD| per setting, baselines at the better budget, seeds where the penalty rule is ahead
from .fed_report import ROOT
NAMES = {"income": "ACSIncome", "pubcov": "ACSPubCov", "adult_a0.5": "Adult", "celeba_attr": "CelebA", "bios_surgeon": "Bios"}
R5 = {p: setting(p, (0, 1, 2, 3, 4)) for p in NAMES}
g = lambda x: f"{x:.3f}".lstrip("0")
L = ["\\begin{tabular}{@{}lcc" + "c" * 4 + "@{}}", "\\toprule",
     "Setting & FedAvg & penalty rule & FedFB & local penalty & post hoc & from FedFB\\\\", "\\midrule"]
CP = json.load(open(RES / "compose5.json")) if (RES / "compose5.json").exists() else {}
for p, nm in NAMES.items():
    r = R5[p]; a = np.array([x[0] for x in r["pen"]]); row = [nm, g(np.mean([x[0] for x in r["fedavg"]])), g(a.mean())]
    for k in ("fedfb", "locreg", "ftloc"):
        kk = better_budget(r, k, 5)
        b = np.array([x[0] for x in r[kk]])
        row.append(f"{g(b.mean())}{'$^{340}$' if kk.endswith('340') else ''} ({int((a < b).sum())}/5)")
    if p in CP:   # Fed-BCD started from the FedFB model of this row (src/report/compose5.py): its gap, and seeds where it is below FedFB's
        rs = CP[p]["rows"]; row.append(f"{g(np.mean([x['comp'] for x in rs]))} ({sum(x['comp'] < x['fedfb'] for x in rs)}/5)")
    else: row.append("--")
    L.append(" & ".join(row) + "\\\\")
L.append("\\midrule")
L.append("Wilcoxon $p$ (25 pairs) & & & " + " & ".join(f"{out['5 seeds'][k]['p']:.3f}".lstrip("0") + f" ({out['5 seeds'][k]['pen_smaller']}/25)"
                                                     for k in ("fedfb", "locreg", "ftloc"))
         + (" & " + f"{CP['p_zsplit']:.3f}".lstrip("0") + f" ({CP['vs FedFB']['smaller']}/25)" if "p_zsplit" in CP else " & --") + "\\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(ROOT / "out" / "tab_seeds5.tex", "w").write("\n".join(L) + "\n")
print("\n".join(L))
