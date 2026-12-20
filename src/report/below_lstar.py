"""Fed-BCD at or below the trained loss (supplement, Sec. 2): at each of the 18 FedAvg models of Figure 3, keep the certified checkpoints
of both rules (any slack or lambda of the grid) whose exact guard loss L_cert does not exceed L*, i.e., zero or negative slack.
Fairness split: best fraction 1 - |U_cert|/|U*| of the soft gap removed (as the achieved fraction of Figure 3).
Test: the checkpoint with the smallest soft selection gap, its removed fraction of the soft and hard test gap, and its accuracy change.

    python -m src.report.below_lstar   -> out/tab_below_lstar.tex, results/fed_acs/below_lstar.json
"""
import json

import numpy as np

from .fed_report import RES, ROOT, load_seed, with_w3

NAME = {"income": "ACSIncome", "pubcov": "ACSPubCov", "adult_a0.5": "Adult", "adult_a5": "Adult, Dir(5)", "celeba_attr": "CelebA",
        "bios_surgeon": "Bios"}


def model(p, s, c):
    R = with_w3(load_seed(p, s), p, s); base = R["fedavg"][0]
    cand = [r for m, rs in R.items() if m.startswith(("fedbcd:", "fedpen:")) for r in rs
            if r.get("round", -1) > 0 and "L_cert" in r and r["L_cert"] <= r["L_star"]]
    if not cand: return None
    q = min(cand, key=lambda r: abs(r["sel"]["EOD_soft"]))
    return {"n": len(cand), "fd": max(1 - abs(r["U_cert"]) / abs(c["U_star"]) for r in cand),
            "test_soft": 1 - abs(q["test"]["EOD_soft"]) / abs(base["test"]["EOD_soft"]),
            "test_hard": 1 - abs(q["test"]["EOD"]) / abs(base["test"]["EOD"]), "dacc": 100 * (q["test"]["acc"] - base["test"]["acc"]),
            "pick": f"{q['method']}@{q['round']}"}


if __name__ == "__main__":
    C = json.load(open(RES / "cap_corr.json"))
    out = {k: model(*k.rsplit("_s", 1)[:1], int(k.rsplit("_s", 1)[1]), c) for k, c in C.items()}
    json.dump(out, open(RES / "below_lstar.json", "w"), indent=1)
    pr = {k: ((c["U_star"] - c["b"]) ** 2 / (2 * c["q"]) - c["a"] / 2) / c["L_star"] for k, c in C.items()}   # Theorem 1, phi = a/2
    L = ["\\begin{tabular}{@{}lcccccc@{}}", "\\toprule",
         "Setting & price & candidates & fairness split & test (soft) & test (hard) & $\\Delta$acc\\\\", "\\midrule"]
    for p, nm in NAME.items():
        v = [out[f"{p}_s{s}"] for s in (0, 1, 2)]
        rng = lambda k, f="{:.0f}": "--".join(dict.fromkeys(f.format(x) for x in (min(r[k] for r in v), max(r[k] for r in v))))
        pct = lambda k: "--".join(dict.fromkeys(f"{100 * x:.0f}" for x in (min(r[k] for r in v), max(r[k] for r in v)))) + "\\%"
        L.append(f"{nm} & " + f"{np.mean([pr[f'{p}_s{s}'] for s in (0, 1, 2)]):+.3f}".replace("-", "$-$") + f" & {rng('n')} & {pct('fd')} & {pct('test_soft')} & {pct('test_hard')} & "
                 + f"{np.mean([r['dacc'] for r in v]) + 0:+.1f}".replace("+0.0", "0.0").replace("-0.0", "0.0").replace("-", "$-$") + "\\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(ROOT / "out" / "tab_below_lstar.tex", "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    fd = [r["fd"] for r in out.values()]; te = [r["test_soft"] for r in out.values()]
    print(f"models {len(fd)}, fd >= .95: {sum(x >= .95 for x in fd)}, test soft median {np.median(te):.2f}, >= .5: {sum(x >= .5 for x in te)}")
