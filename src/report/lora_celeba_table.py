"""CelebA-LoRA (supplement): the methods of Table 3 on the clients of the frozen CelebA setting with a LoRA-fine-tuned CLIP ViT-B/32
(scripts/fedbcd/run_lora_celeba.sh), at the paper's accuracy tolerance (one point of FedAvg's selection accuracy) and at 1.5 and 2 points.
Also prints the in-basin numbers of the switching rule at a fixed slack, without model selection.

    PYTHONPATH=. python -m src.report.lora_celeba_table   -> out/tab_lora_celeba.tex, results/fed_acs/lora_celeba_table.json
"""
import json

import numpy as np

from . import main_table as M
from .fed_report import RES, ROOT

KEYS = ["fedavg", "pen", "sw", "fedfair", "fedfb", "locreg", "fairfed", "fairfedrw", "fade", "fadeorc", "fedhardt"]
TOLS = (0.01, 0.015, 0.02)


def at_tol(p, tol):
    keep = M.pick
    M.pick = lambda base, c: min([r for r in [base] + c if r["sel"]["acc"] >= base["sel"]["acc"] - tol], key=lambda r: abs(r["sel"]["EOD"]))
    try: return M.setting(p)
    finally: M.pick = keep


def fixed_slack(p, meth="fedbcd:0.03", rnd=150):
    out = []
    for s in (0, 1, 2):
        base = None
        for l in open(RES / f"{p}_s{s}" / "log.jsonl"):
            r = json.loads(l)
            if r["method"] == "fedavg": base = r
            if r["method"] == meth and r.get("round") == rnd:
                out.append((abs(r["test"]["EOD"]), r["test"]["acc"], r.get("L_cert", r["L"]) / r["L_star"] - 1,
                            r["test"]["acc"] - base["test"]["acc"], abs(base["test"]["EOD"])))
    return np.array(out)


if __name__ == "__main__":
    res = {tol: at_tol("lora_celeba", tol) for tol in TOLS}
    frozen = M.setting("celeba_attr")
    cell = lambda rows, k: ("-- & --" if len(rows.get(k, [])) != 3 else
                            f"{np.mean([x[0] for x in rows[k]]):.3f}".lstrip("0") + f" & {100 * np.mean([x[1] for x in rows[k]]):.1f}")
    L = ["\\begin{tabular}{@{}l|cc|cc|cc|cc@{}}", "\\toprule",
         " & \\multicolumn{2}{c|}{CelebA (frozen)} & \\multicolumn{6}{c}{CelebA-LoRA, accuracy tolerance}\\\\",
         " & \\multicolumn{2}{c|}{1 point} & \\multicolumn{2}{c|}{1 point} & \\multicolumn{2}{c|}{1.5 points} & \\multicolumn{2}{c}{2 points}\\\\",
         "Method" + " & $|$EOD$|$ & Acc" * 4 + "\\\\", "\\midrule"]
    for k in KEYS:
        lab = "FedAvg" if k == "fedavg" else M.FAMS[k][0]
        L.append(f"{lab} & {cell(frozen, k)} & " + " & ".join(cell(res[t], k) for t in TOLS) + "\\\\")
        if k == "fedavg": L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(ROOT / "out" / "tab_lora_celeba.tex", "w").write("\n".join(L) + "\n")
    fx = fixed_slack("lora_celeba")
    summ = {str(t): {k: [list(map(lambda z: z if isinstance(z, str) else float(z), x)) for x in v] for k, v in r.items()} for t, r in res.items()}
    json.dump({"tol": summ, "fixed_sw003_r150": fx.tolist()}, open(RES / "lora_celeba_table.json", "w"), indent=1)
    print("\n".join(L))
    print("switching rule, eps=.03, round 150 (no selection): test |EOD| %.3f (seeds %s), acc %.1f (change %+.1f), L_cert/L*-1 %s, FedAvg |EOD| %.3f"
          % (fx[:, 0].mean(), np.round(fx[:, 0], 3), 100 * fx[:, 1].mean(), 100 * fx[:, 3].mean(), np.round(fx[:, 2], 3), fx[:, 4].mean()))
    for t in TOLS:
        print(t, "picks sw", [x[2] for x in res[t]["sw"]], "fedfb", [x[2] for x in res[t]["fedfb"]])
