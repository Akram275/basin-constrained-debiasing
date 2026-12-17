"""Several gaps (Corollary 3): table of the equalized-odds prices at the 18 FedAvg and 25 centralized models
(results/cap_multi/*.json, written by src/capacity/cap_multi.py). Prints a LaTeX table and the summary statistics quoted in the paper."""
import glob, json
import numpy as np
from scipy.stats import spearmanr

NAMES = {"income": "ACSIncome", "pubcov": "ACSPubCov", "adult_a0.5": "Adult", "adult_a5": r"Adult, $\alpha{=}5$",
         "celeba_attr": "CelebA", "bios_surgeon": "Bios"}
NONE = 0.3  # stands for "95% not reached within .1 L*" in the rank correlation


def load():
    """Load all joint-capacity results and check that retrained centralized models reproduce results/cap_central."""
    R = [json.load(open(f)) for f in sorted(glob.glob("results/cap_multi/*.json"))]
    for d in R:  # centralized models are retrained, check they reproduce results/cap_central
        r = d.get("reproduce")
        if r:
            assert abs(r["L_star"] - r["L_star_ref"]) <= 1e-4 * r["L_star_ref"] and abs(r["U_eod"] - r["U_eod_ref"]) <= 1e-4, d["setting"]
    return R


def fmt(x):
    """Signed number with three decimals, LaTeX style."""
    s = "%+.3f" % x
    return s.replace("+0.", "+.").replace("-0.", "$-$.")


def med_needed(v):
    """Median needed slack ('>.1' when the probe never reached 95%)."""
    v = sorted(x if x is not None else np.inf for x in v)
    m = v[len(v) // 2]
    return r"$>$.1" if m == np.inf else ("%g" % m).lstrip("0")


def main():
    R = load()
    print(r"\begin{tabular}{@{}llccccc@{}}")
    print(r"\toprule")
    print(r" & & \multicolumn{3}{c}{price$/\Lc^\star$} & 95\% of & true$/\Lc^\star$\\")
    print(r"Models & Setting & EOD & FPD & joint & both & at opt.\\")
    print(r"\midrule")
    for kind, lab in (("fed", "FedAvg"), ("central", "Central")):
        for p in NAMES:
            S = [d for d in R if d["kind"] == kind and d["setting"] == p]
            if not S:
                continue
            m = lambda k: np.mean([d[k] for d in S])
            tr = np.median([d["quad_check"]["true_excess_over_L"] for d in S])
            print(f"{lab} & {NAMES[p]} & {fmt(m('price_eod'))} & {fmt(m('price_fpd'))} & {fmt(m('price_joint'))} & "
                  f"{med_needed([d['needed_joint'] for d in S])} & {('%.3f' % tr).lstrip('0') if tr < 1 else '%.1f' % tr}\\\\")
            lab = ""
        if kind == "fed":
            print(r"\midrule")
    print(r"\bottomrule")
    print(r"\end{tabular}")
    # statistics quoted in the text
    print("% n =", len(R), " joint >= both singles:", sum(d["price_joint"] >= max(d["price_eod"], d["price_fpd"]) - 1e-12 for d in R))
    for key, pk in (("needed_joint", "price_joint"), ("needed_fpd", "price_fpd")):
        und = sum(d[key] is not None and d[key] < d[pk] for d in R)
        nn = sum(d[key] is None for d in R)
        rho, pv = spearmanr([d[pk] for d in R], [d[key] if d[key] is not None else NONE for d in R])
        print(f"% {key}: undercut {und}, not reached {nn}, spearman {rho:.3f} (p={pv:.1g})")
    for kind in ("central", "fed"):
        rat = {p: [d["quad_check"]["true_excess_over_L"] / d["quad_check"]["pred_excess_over_L"] for d in R
                   if d["kind"] == kind and d["setting"] == p and d["quad_check"]["pred_excess_over_L"] > .005] for p in NAMES}
        print(f"% {kind} true/pred at quadratic optimum:", {p: (round(min(v), 2), round(max(v), 2)) for p, v in rat.items() if v})


if __name__ == "__main__":
    main()
