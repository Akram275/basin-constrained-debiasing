"""Paper figure: (a) test |EOD| vs accuracy (ERM basins, mean of seeds), (b) GGN capacity vs damping."""
import json, collections, numpy as np, matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
from pathlib import Path
R = Path(__file__).resolve().parents[2] / "results"
plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.5, "lines.linewidth": 1, "font.family": "serif"})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.4, 1.75))

agg = collections.defaultdict(list)
for r in ["erm_s0", "erm_s1", "erm_s2"]:
    last, p1 = {}, None
    for l in open(R / f"cap_{r}/log.jsonl"):
        d = json.loads(l)
        if "test" not in d: continue
        if d["phase"] == "p1": p1 = d
        else: last[d["variant"]] = d
    last["theta*"] = p1
    for v, d in last.items(): agg[v].append((d["test"]["acc"], abs(d["test"]["EOD"])))
def series(base):
    """Mean curve over seeds for every slack value of one method, sorted by slack."""
    ks = sorted([k for k in agg if k.split(":")[0] == base], key=lambda k: float(k.split(":")[1]))
    return np.array([np.mean(agg[k], 0) for k in ks])
sty = {"ll": ("last-layer FT ($\\lambda$)", "#888888", "s"), "bcd": ("BCD ($\\varepsilon$)", "#1f5fa8", "o"),
       "dbar": ("dyn. barrier", "#d08a1c", "^"), "cap": ("capacity probe", "#5aa55a", "v")}
for b, (lab, c, mk) in sty.items():
    x = series(b); o = np.argsort(x[:, 0])
    a1.plot(100 * x[o, 0], x[o, 1], marker=mk, ms=2.5, color=c, label=lab, lw=0.8)
t = np.mean(agg["theta*"], 0)
a1.plot(100 * t[0], t[1], "k*", ms=5, label="$\\theta^\\star$")
a1.set_xlabel("test accuracy (%)"); a1.set_ylabel("test |EOD|"); a1.set_yticks([0, .05, .1]); a1.set_yticklabels(["0", ".05", ".1"])
a1.legend(fontsize=6, frameon=False, loc="upper left", handlelength=1.5)
a1.set_title("(a) trade-off, Bios nurse/surgeon", fontsize=7)

mus = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
for r, c, ls in [("erm_s0", "#1f5fa8", "-"), ("erm_s1", "#1f5fa8", "--"), ("erm_s2", "#1f5fa8", ":"),
                 ("sam0.2_s0", "#c0392b", "-"), ("sam0.2_s1", "#c0392b", "--"), ("sam0.2_s2", "#c0392b", ":")]:
    f = R / f"cap_{r}/curv.json"
    if not f.exists(): continue
    q = json.load(open(f))["full"]
    lo = np.array([q[f"lo_{m:g}"] for m in mus]); hi = np.array([q[f"hi_{m:g}"] for m in mus])
    a2.fill_between(mus, lo, hi, color=c, alpha=0.25, lw=0)
    a2.plot(mus, lo, color=c, ls=ls, label=("ERM" if r == "erm_s0" else "SAM $\\rho{=}0.2$" if r == "sam0.2_s0" else None))
m = np.array(mus); a2.plot(m, 0.02 / m, color="k", lw=0.5, ls="-.", label="$\\propto1/\\mu$")
a2.set_xscale("log"); a2.set_yscale("log")
a2.set_xlabel("damping $\\mu$"); a2.set_ylabel("$g^\\top(G+\\mu I)^{-1}g$")
a2.legend(fontsize=6, frameon=False); a2.set_title("(b) GGN capacity", fontsize=7)
for a in (a1, a2):
    a.tick_params(width=0.5, length=2, labelsize=6.5)
fig.tight_layout(pad=0.3, w_pad=0.6)
fig.savefig(Path(__file__).resolve().parents[2] / "out/fig_capacity.pdf")
