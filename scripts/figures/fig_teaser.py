"""Teaser figure (paper Figure 1). (a) Schematic of Theorem 1 in two dimensions: at a trained model theta* with remaining gradient gamma,
the basin {L <= L* + eps} of the local model is an ellipse centred at -H^-1 gamma, larger than the ellipse {d'Hd/2 <= eps} around theta*
that a stationary analysis assumes, and it can contain an exactly fair model (U = 0) whose loss is below L*.
(b) Real data, FedAvg model of Adult (Dirichlet(0.5), seed 0): every certified Fed-BCD checkpoint (all slacks), excess guard loss vs
remaining |soft EOD| on the pooled fairness split, the FedAvg model, and the end point of 3000 steps of plain full-batch L-BFGS on the
guard loss (results/free_slack). Writes out/fig_teaser.pdf."""
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, ".")
from src.report.fed_report import load_seed, RES

BLUE, AQUA, ORANGE, INK, INK2, GRID, SHADE = "#257de0", "#00b894", "#e8833a", "#191919", "#666666", "#e5e5e5", "#eef4fc"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times", "Times New Roman", "DejaVu Serif"], "font.size": 7,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6,
                     "mathtext.fontset": "stix"})
fig, (a, b) = plt.subplots(1, 2, figsize=(3.35, 1.72), gridspec_kw={"width_ratios": [1, 1.12]}, constrained_layout=True)

# ---------------- (a) geometry ----------------
th = np.deg2rad(25); R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
H = R @ np.diag([1.0, 6.0]) @ R.T
c = np.array([-1.35, 0.25])                 # minimiser of the local model, -H^-1 gamma
phi = 0.5 * c @ H @ c; eps = 0.5
def ell(center, rhs, n=400):               # {x : (x-center)' H (x-center) <= rhs}
    """Points of the ellipse {x : (x - center)' H (x - center) = rhs}."""
    t = np.linspace(0, 2 * np.pi, n); w, V = np.linalg.eigh(H)
    pts = np.stack([np.cos(t), np.sin(t)]) * np.sqrt(rhs / w)[:, None]
    return (V @ pts).T + center
B = ell(c, 2 * (eps + phi)); Lstar = ell(c, 2 * phi); S = ell(np.zeros(2), 2 * eps)
a.fill(*B.T, color=SHADE, zorder=0, lw=0)
a.plot(*B.T, color=BLUE, lw=1.1, zorder=2)
a.plot(*Lstar.T, color=BLUE, lw=0.6, ls=(0, (2, 1.5)), zorder=2)
a.plot(*S.T, color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=2)
g = np.array([0.8, 0.6]); g /= np.linalg.norm(g); U0 = 1.2           # U(d) = U* + g.d, fair line g.d = -U*
xs = np.linspace(-3.2, 1.2, 10); n = np.array([-g[1], g[0]])
line = np.array([-U0 * g + s * n for s in np.linspace(-2.2, 2.2, 10)])
a.plot(*line.T, color=ORANGE, lw=1.1, zorder=3)
# fair point of smallest loss: minimise (x-c)'H(x-c) on g.x = -U0
Hi = np.linalg.inv(H); lam = (-U0 - g @ c) / (g @ Hi @ g); xf = c + lam * Hi @ g
a.scatter(*xf, s=16, color=ORANGE, edgecolor="white", lw=0.5, zorder=5)
a.scatter(0, 0, s=18, color=INK, zorder=5); a.scatter(*c, s=14, marker="x", color=BLUE, lw=1, zorder=5)
a.annotate(r"$\theta^\star$", (0, 0), (0.14, 0.1), fontsize=7)
a.annotate(r"$-H^{-1}\gamma$", c, (c[0] - 0.75, c[1] + 0.3), fontsize=6.5, color=BLUE)
a.annotate("", c, (0, 0), arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.6, shrinkA=2, shrinkB=2))
a.text(-3.65, 1.05, r"$U=0$", color=ORANGE, fontsize=6.5)
a.text(0.35, -0.72, "stationary\nview", color=INK2, fontsize=6, ha="left", va="top", linespacing=0.9)
a.text(-3.55, -1.75, r"basin $\mathcal{L}\leq\mathcal{L}^\star+\varepsilon$", color=BLUE, fontsize=6.2)
a.set_xlim(-3.75, 1.7); a.set_ylim(-1.95, 1.85); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
for sp in a.spines.values(): sp.set_visible(False)
a.set_title("(a) shifted basin", fontsize=7, pad=2)

# ---------------- (b) data ----------------
key, p, s = "adult_a0.5_s0", "adult_a0.5", 0
R_ = load_seed(p, s)
for l in open(RES / f"{key}_smalleps" / "log.jsonl"):
    r = json.loads(l)
    if r["method"].startswith("fedbcd:"): R_[r["method"]].append(r)
U0b = json.load(open(RES / "cap_corr.json"))[key]["U_star"]
P = np.array([(100 * (r["L_cert"] / r["L_star"] - 1), abs(r["U_cert"]) / abs(U0b)) for m in R_ if m.startswith("fedbcd")
              for r in R_[m] if "U_cert" in r])
P = P[(P[:, 0] <= 10.5) & (P[:, 1] <= 1.25)]
fs = json.load(open(f"results/free_slack/fed_{key}.json"))
xd, yd = -100 * fs["lbfgs_drop_over_L"]["3000"], abs(fs["U_after_descent"][0]) / abs(fs["U_star"][0])
b.axvspan(-10, 0, color=SHADE, lw=0, zorder=0)
b.scatter(P[:, 0], P[:, 1], s=5, color=BLUE, alpha=0.55, lw=0, zorder=2, label="Fed-BCD checkpoints")
b.scatter(0, 1, s=18, color=INK, zorder=4); b.annotate(r"FedAvg $\theta^\star$", (0, 1), (1.0, 1.0), fontsize=6.5, va="center")
b.scatter(xd, yd, s=16, marker="D", color=ORANGE, edgecolor="white", lw=0.5, zorder=4)
b.annotate("", (xd, yd), (0, 1), arrowprops=dict(arrowstyle="->", color=ORANGE, lw=0.7, shrinkA=3, shrinkB=3))
b.annotate("plain\ndescent", (xd, yd), (xd + 0.6, yd - 0.3), fontsize=6.2, color=ORANGE, linespacing=0.9)
b.text(-9.6, 1.17, "below $\\mathcal{L}^\\star$", fontsize=6, color=INK2)
b.set_xlim(-10, 10.5); b.set_ylim(-0.03, 1.27)
b.set_xticks([-10, -5, 0, 5, 10]); b.set_xticklabels(["$-10$", "$-5$", "0", "5", "10"])
b.set_yticks([0, .5, 1]); b.set_yticklabels(["0", ".5", "1"])
b.grid(color=GRID, lw=0.5, zorder=0)
for sp in ("top", "right"): b.spines[sp].set_visible(False)
b.set_xlabel(r"training loss vs. $\mathcal{L}^\star$ (%)", labelpad=1)
b.set_ylabel(r"gap left $|U|/|U^\star|$", labelpad=1)
b.set_title("(b) Adult, FedAvg model", fontsize=7, pad=2)
fig.savefig("out/fig_teaser.pdf", bbox_inches="tight", pad_inches=0.02)
print("points", len(P), "below L* & gap<.05:", int(((P[:, 0] < 0) & (P[:, 1] < .05)).sum()), "descent", round(xd, 2), round(yd, 3),
      "| (a) theta* inside basin:", 0.5 * (0 - c) @ H @ (0 - c) <= eps + phi, "fair pt loss below L*:", (xf - c) @ H @ (xf - c) < 2 * phi,
      "stationary ellipse misses U=0:", (U0 / np.sqrt(g @ Hi @ g)) ** 2 / 2 > eps)
