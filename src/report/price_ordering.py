"""Review round 8, W1: does the predicted price of Theorem 1 order the models by the slack they need better than naive proxies?
Same data as scripts/fig_basin_price.py (Figure 4): FedAvg models (results/fed_acs/cap_corr.json, switching rule) and centralized
models (results/cap_central, better of line and probe). Spearman and the tie-aware Kendall tau-b. Predictors: Theorem 1 price, stationary price of Corollary 1 (no free slack,
no b), and the initial gap |U*|. Usage: python -m src.report.price_ordering"""
import glob
import json
from scipy.stats import kendalltau, spearmanr

R = []
for k, v in json.load(open("results/fed_acs/cap_corr.json")).items():
    sg = 1 if v["U_star"] >= 0 else -1; L = v["L_star"]
    thm = ((abs(v["U_star"]) - sg * v["b"]) ** 2 / (2 * v["q"]) - v["a"] / 2) / L
    need = next(float(e) for e in v["ach"] if v["ach"][e] >= .95)
    R.append(("fed", thm, v["U_star"] ** 2 / (2 * v["q"]) / L, abs(v["U_star"]), need))
for f in glob.glob("results/cap_central/*.json"):
    d = json.load(open(f)); E = d["eps"] if isinstance(d["eps"], dict) else eval(d["eps"])
    need = next(float(e) for e in sorted(E, key=float) if max(E[e]["line_G"], E[e]["probe"]) >= .95)
    R.append(("cen", d["eps_fair_pred"], d["U_star"] ** 2 / (2 * d["q_G"]) / d["L_star"], abs(d["U_star"]), need))
for name, i in (("Theorem 1 price", 1), ("stationary price (Cor. 1)", 2), ("initial gap |U*|", 3)):
    row = [name.ljust(27)]
    for sub in ("all", "fed", "cen"):
        S = [r for r in R if sub == "all" or r[0] == sub]
        rho, pv = spearmanr([r[i] for r in S], [r[4] for r in S])
        tau, tp = kendalltau([r[i] for r in S], [r[4] for r in S])   # tau-b, tie-aware (many needed slacks sit at the grid floor)
        row.append(f"{sub} ({len(S)}): rho {rho:+.2f} (p={pv:.1e}) tau-b {tau:+.2f} (p={tp:.1e})")
    print("  ".join(row))
