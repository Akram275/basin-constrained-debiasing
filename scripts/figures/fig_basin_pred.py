"""Basin restructure: achieved fraction of the gap removed by the switching rule vs the predicted capacity, at the FedAvg models of the six
frozen-encoder settings x 3 seeds x 6 slacks (results/fed_acs/cap_corr.json): (a) stationary prediction (Corollary 1), (b) prediction for a
trained, unconverged model (Theorem 1). Points above the diagonal by more than .02 exceed the prediction. Writes out/fig_pred.pdf.
Palette: default categorical slots 1-2 (pre-validated), exceedances also use a different marker."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

o = json.load(open("results/fed_acs/cap_corr.json"))
pts = [(v["pred"][e], v["pred_ns"][e], v["ach"][e]) for v in o.values() for e in v["pred"]]
import glob
cen = []   # centralized near-stationary models (results/cap_central): Theorem 1 prediction, better of line search and probe
for f in glob.glob("results/cap_central/*.json"):
    d = json.load(open(f)); E = d["eps"] if isinstance(d["eps"], dict) else eval(d["eps"])
    for v in E.values():
        cen.append((min(1, v["pred"]), min(1, v["pred_ns"]), min(1, max(x for x in (v["line_G"], v["probe"]) if x is not None))))
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times", "Times New Roman", "DejaVu Serif"], "font.size": 7,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6})
fig, axs = plt.subplots(1, 2, figsize=(3.3, 1.95), sharey=True, constrained_layout=True)
for ax, k, title in ((axs[0], 0, "(a) stationary, Cor. 1"), (axs[1], 1, "(b) trained model, Thm. 1")):
    within = [(p[k], p[2]) for p in pts if p[2] <= p[k] + .02]
    over = [(p[k], p[2]) for p in pts if p[2] > p[k] + .02]
    cw = [(c[k], c[2]) for c in cen if c[2] <= c[k] + .02]; over += [(c[k], c[2]) for c in cen if c[2] > c[k] + .02]
    if True:
        ax.scatter(*zip(*cw), s=9, marker="s", facecolor=AQUA, edgecolor="white", linewidth=0.5, zorder=2, label="centralized")
    ax.plot([0, 1.02], [0, 1.02], ls=(0, (3, 2)), lw=0.8, color=INK2, zorder=1)
    if within: ax.scatter(*zip(*within), s=10, marker="o", facecolor=BLUE, edgecolor="white", linewidth=0.5, zorder=2,
                          label="federated")
    if over: ax.scatter(*zip(*over), s=14, marker="^", facecolor=ORANGE, edgecolor="white", linewidth=0.5, zorder=3,
                        label="exceeds prediction")
    ax.set_xlim(0, 1.05); ax.set_ylim(0, 1.05); ax.set_aspect("equal")
    ax.set_xticks([0, .5, 1]); ax.set_yticks([0, .5, 1]); ax.grid(color=GRID, lw=0.5, zorder=0)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.set_title(title, fontsize=7, color=INK); ax.set_xlabel("predicted fraction")
axs[0].set_ylabel("achieved fraction")
fig.legend(*axs[0].get_legend_handles_labels(), loc="outside upper center", ncol=3, fontsize=6.5, frameon=False, handletextpad=0.2, columnspacing=1.2)
fig.savefig("out/fig_pred.pdf", bbox_inches="tight", pad_inches=0.02)
print(len(pts), len(cen), "points; central exceed stat:", sum(c[2] > c[0] + .02 for c in cen), "Thm1:", sum(c[2] > c[1] + .02 for c in cen), "; exceed stationary:", sum(p[2] > p[0] + .02 for p in pts), "exceed Thm 1:", sum(p[2] > p[1] + .02 for p in pts))
