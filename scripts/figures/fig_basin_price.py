"""Basin restructure: predicted price of exact fairness (Theorem 1, units of L*) vs the smallest tested slack at which 95% of the gap
is removed. Federated: switching rule at the FedAvg models (results/fed_acs/cap_corr.json, 6 settings x 3 seeds, slacks .001-.3).
Centralized: better of line search and probe at the near-stationary models (results/cap_central, 5 settings x 5 seeds, slacks .001-.1).
Points below the diagonal would undercut the prediction. Writes out/fig_price.pdf. Palette: default categorical slots 1 and 3."""
import glob
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

o = json.load(open("results/fed_acs/cap_corr.json"))
fed = []
for v in o.values():
    sg = 1 if v["U_star"] >= 0 else -1
    ef = ((abs(v["U_star"]) - sg * v["b"]) ** 2 / (2 * v["q"]) - v["a"] / 2) / v["L_star"]
    fed.append((ef, next(float(e) for e in v["ach"] if v["ach"][e] >= .95)))
cen = []
for f in glob.glob("results/cap_central/*.json"):
    d = json.load(open(f)); E = d["eps"] if isinstance(d["eps"], dict) else eval(d["eps"])
    cen.append((d["eps_fair_pred"], next(float(e) for e in sorted(E, key=float) if max(E[e]["line_G"], E[e]["probe"]) >= .95)))
BLUE, AQUA, INK, INK2, GRID, SHADE = "#257de0", "#00b894", "#191919", "#666666", "#e5e5e5", "#f2f2f2"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times", "Times New Roman", "DejaVu Serif"], "font.size": 7,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6})
fig, ax = plt.subplots(figsize=(3.3, 1.8), constrained_layout=True)
LT = 1e-3
ax.set_xscale("symlog", linthresh=LT, linscale=0.5); ax.set_yscale("log")
xs = [x for x in (1e-3, 3e-3, 1e-2, 3e-2, 1e-1)]
# (shading removed in review round 8: the price is an estimate, not a bound)
ax.plot([LT, .2], [LT, .2], ls=(0, (3, 2)), lw=0.8, color=INK2, zorder=1)

ax.scatter(*zip(*fed), s=12, marker="o", facecolor=BLUE, edgecolor="white", linewidth=0.5, zorder=3, label="federated (18)")
ax.scatter(*zip(*cen), s=11, marker="s", facecolor=AQUA, edgecolor="white", linewidth=0.5, zorder=2, label="centralized (25)")
ax.set_xlim(-.2, .2); ax.set_ylim(8e-4, .4)
ax.set_xticks([-.1, -.01, 0, .01, .1]); ax.set_xticklabels(["$-.1$", "$-.01$", "0", ".01", ".1"])
ax.set_yticks([1e-3, 1e-2, 1e-1]); ax.set_yticklabels([".001", ".01", ".1"]); ax.minorticks_off()
ax.grid(color=GRID, lw=0.5, zorder=0)
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
ax.set_xlabel(r"predicted price $\varepsilon_{\mathrm{fair}}/\mathcal{L}^\star$ (Theorem 1)")
ax.set_ylabel(r"slack needed for 95%")
fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncol=2, fontsize=6.5, frameon=False, handletextpad=0.2, columnspacing=1.5)
fig.savefig("out/fig_price.pdf", bbox_inches="tight", pad_inches=0.02)
und = sum(n < p for p, n in fed + cen)
print("undercut:", und, "of", len(fed) + len(cen), "| spearman fed", spearmanr(*zip(*fed))[0], "cen", spearmanr(*zip(*cen)), "all", spearmanr(*zip(*(fed + cen))))
