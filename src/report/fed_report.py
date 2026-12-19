"""Federated results -> out/tab_fed_unrestricted.tex (unrestricted selection, superseded by src.report.main_table for Table 3) and out/fig_fed.pdf.

Model selection is the same for every method family and uses only the selection split: among all candidates of the family
(hyperparameters; for Fed-BCD also eps and every logged checkpoint; FedAvg itself is always a candidate), keep those whose
selection accuracy is within delta of FedAvg's, and pick the one with the smallest selection |EOD|. Test metrics are reported.
Fed-BCD records come from the final configuration (<tag>_final: server Adam 3e-3, 300 rounds) when complete, else <tag>_ee20.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "fed_acs"
DATA = [("income", "ACSIncome"), ("pubcov", "ACSPubCov"), ("adult_a0.5", "Adult"), ("celeba_attr", "CelebA"),
        ("bios_surgeon", "Bios"), ("lora_bios", "Bios-LoRA")]
FAM = [("fedpen", "Fed-BCD, penalty (ours)"), ("fedbcd", "Fed-BCD, switching (ours)"), ("fedbcd10", "\\quad switching, 10 cl./round"), ("fedfb", "FedFB"), ("locreg", "Local penalty"),
       ("fairfed", "FairFed"), ("fairfedrw", "FairFed + reweighing"), ("fade", "FADE (self-reports)"),
       ("fadeorc", "FADE (oracle reports)$^\\dagger$"), ("fedhardt", "Fed.\\ post-processing$^\\ddagger$")]
COL = {"fedpen": "#0b2e6b", "fedbcd": "#2a78d6", "locreg": "#eb6834", "fairfed": "#1baf7a", "fairfedrw": "#eda100", "fade": "#e87ba4",
       "fadeorc": "#6250d6", "fedhardt": "#008300", "fedavg": "#555555"}
MRK = {"fedpen": "P", "fedbcd": "o", "locreg": "s", "fairfed": "^", "fairfedrw": "v", "fade": "D", "fadeorc": "h", "fedhardt": "X"}


def family(meth):
    """Method family of a log entry (Fed-BCD with a third field is the 10-step variant)."""
    b = meth.split(":")[0]
    if b == "fedbcd" and len(meth.split(":")) > 2:
        return "fedbcd10"
    return b


def load_seed(prefix, s):
    """{method: [records]} for one seed (Fed-BCD from the _ee20 rerun if present)."""
    recs = collections.defaultdict(list)
    for l in open(RES / f"{prefix}_s{s}" / "log.jsonl"):
        r = json.loads(l); recs[r["method"]].append(r)
    ee = RES / f"{prefix}_s{s}_cert" / "log.jsonl"           # final config with certified checkpoints (L_cert)
    if not (ee.exists() and '"fedbcd:0.3:10"' in ee.read_text()):
        ee = RES / f"{prefix}_s{s}_final" / "log.jsonl"      # final config: server Adam 3e-3, 300 rounds
    if not (ee.exists() and '"fedbcd:0.3:10"' in ee.read_text()):
        ee = RES / f"{prefix}_s{s}_ee20" / "log.jsonl"
    if ee.exists():
        for k in [k for k in recs if k.startswith("fedbcd")]: del recs[k]
        for l in open(ee):
            r = json.loads(l)
            if r["method"].startswith("fedbcd"): recs[r["method"]].append(r)
    return recs


def seeds(prefix):
    """Seeds of a setting whose runs finished."""
    done = lambda d: (Path(d) / "log.jsonl").exists() and '"locreg:100"' in (Path(d) / "log.jsonl").read_text()
    return sorted(int(p.split("_s")[-1]) for p in glob.glob(str(RES / f"{prefix}_s[0-9]")) if done(p))


def select(recs, fam, delta):
    """Selection rule: smallest selection |EOD| within delta of FedAvg's selection accuracy (Fed-BCD: certified checkpoints only)."""
    base = recs["fedavg"][0]
    def feas(m, r):   # Fed-BCD: certified checkpoints only (switching: its own eps, penalty rule: PEN_EPS, the largest eps of the grid)
        if m.startswith("fedpen:"): return r.get("round", -1) > 0 and r.get("L_cert", r["L"]) <= (1 + PEN_EPS) * r["L_star"]
        return not m.startswith("fedbcd") or "L" not in r or r.get("L_cert", r["L"]) <= (1 + float(m.split(":")[1])) * r["L_star"]
    cand = [base] + [r for m, rs in recs.items() if family(m) == fam for r in rs if feas(m, r)]   # Fed-BCD: in-basin checkpoints only
    ok = [r for r in cand if r["sel"]["acc"] >= base["sel"]["acc"] - delta]
    return min(ok, key=lambda r: abs(r["sel"]["EOD"]))


def with_w3(recs, prefix, s):
    """add the FedFB runs of the W3 baseline sweep (<tag>_w3, final models over the alpha grid)"""
    f = RES / f"{prefix}_s{s}_w3" / "log.jsonl"
    if f.exists():
        for l in open(f):
            r = json.loads(l)
            if r["method"].startswith("fedfb:"): recs[r["method"]].append(r)
    fs = [RES / f"{prefix}_s{s}{suf}" / "log.jsonl" for suf in ("_pen", "_w3")]   # penalty rule (tabular: <tag>_pen, Bios-LoRA: <tag>_w3)
    fs += sorted(RES.glob(f"{prefix}_s{s}_pen_*/log.jsonl"))   # seeds 3-4 (scripts/run_seeds34.sh): one directory per lambda
    for f in fs:
        if f.exists():
            for l in open(f):
                r = json.loads(l)
                if r["method"].startswith("fedpen:"): recs[r["method"]].append(r)
    return recs


PEN_EPS = 0.3
# third column: total communication rounds of the hyperparameter grid on the frozen-encoder settings (Phase 1 = 40 rounds, Fed-BCD Phase 2 =
# 300 rounds + 10% certification per eps or lambda); Bios-LoRA (20 + 150) is given in the caption
PROPS = {"fedpen": ("no", "no", "2020"), "fedfb": ("no", "no", "160--240"), "fedbcd": ("no", "no", "1360"), "fedbcd10": ("no", "no", "1360"),
         "locreg": ("no", "no", "120"), "fairfed": ("no", "yes", "120"), "fairfedrw": ("no", "yes", "80"), "fade": ("no", "yes", "80"),
         "fadeorc": ("no", "oracle", "80"), "fedhardt": ("yes", "no", "41")}
DEPLOY = ("fedbcd", "fedpen", "fedbcd10", "fedfb", "locreg", "fairfed", "fairfedrw", "fade")
MISSING = {"income": "12/50", "pubcov": "11/50", "adult_a0.5": "3--5/10", "celeba_attr": "17--24/100", "bios_surgeon": "33--38/50", "lora_bios": "4--7/10"}


def table(delta, out):
    """Federated results table (test accuracy and |EOD| of the selected model per family)."""
    avail = [(p, n) for p, n in DATA if seeds(p)]
    rows, per_seed = {}, {}
    for p, _ in avail:
        S = [with_w3(load_seed(p, s), p, s) for s in seeds(p)]
        rows[(p, "fedavg")] = np.array([[r["fedavg"][0]["test"]["acc"], abs(r["fedavg"][0]["test"]["EOD"])] for r in S]).mean(0)
        for f, _ in FAM:
            if not any(family(m) == f for m in S[0]): continue
            v = np.array([[x["test"]["acc"], abs(x["test"]["EOD"])] for x in (select(r, f, delta) for r in S)])
            rows[(p, f)] = v.mean(0); per_seed[(p, f)] = v
    g = lambda v: f"{v[1]:.3f}"[1:]
    a = lambda v: f"{v[0]*100:.1f}"
    L = ["\\begin{tabular}{@{}lccc" + "|cc" * len(avail) + "@{}}", "\\toprule",
         " & & & & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{n}}}" for _, n in avail) + "\\\\",
         "Method & \\rotatebox{90}{Attr.\\,at test} & \\rotatebox{90}{Self-reports} & \\rotatebox{90}{Rounds} & "
         + " & ".join("$|$EOD$|$ & Acc" for _ in avail) + "\\\\", "\\midrule",
         "FedAvg & no & no & 40 & " + " & ".join(f"{g(rows[(p, 'fedavg')])} & {a(rows[(p, 'fedavg')])}" for p, _ in avail) + "\\\\"]
    for f, name in FAM:
        cells = []
        for p, _ in avail:
            if (p, f) not in rows: cells.append("-- & --"); continue
            c = g(rows[(p, f)])
            if f in DEPLOY and rows[(p, f)][1] == min(rows[(p, h)][1] for h in DEPLOY if (p, h) in rows):
                c = "\\textbf{" + c + "}"
            cells.append(f"{c} & {a(rows[(p, f)])}")
        if f == "fadeorc": L.append("\\midrule")
        L.append(f"{name} & " + " & ".join(PROPS[f]) + " & " + " & ".join(cells) + "\\\\")
    L += ["\\midrule", "\\multicolumn{4}{@{}l}{clients with $<$5 minority positives (fairness split)} & "
          + " & ".join(f"\\multicolumn{{2}}{{c}}{{{MISSING.get(p, '')}}}" for p, _ in avail) + "\\\\",
          "\\bottomrule", "\\end{tabular}"]
    Path(out).write_text("\n".join(L) + "\n")
    # paired per-seed comparison: Fed-BCD vs the best other deployable family (by mean gap)
    for p, _ in avail:
        others = [h for h in DEPLOY if h not in ("fedbcd", "fedpen", "fedbcd10") and (p, h) in rows]
        best = min(others, key=lambda h: rows[(p, h)][1])
        w = int((per_seed[(p, "fedbcd")][:, 1] < per_seed[(p, best)][:, 1]).sum())
        print(f"PAIRED {p}: Fed-BCD gap < {best} gap in {w}/{len(per_seed[(p, best)])} seeds; "
              f"gap std fedbcd {per_seed[(p, 'fedbcd')][:, 1].std():.3f} {best} {per_seed[(p, best)][:, 1].std():.3f}")
    return rows


def figure(out):
    """Accuracy/fairness scatter of the selected models."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6,
                         "xtick.major.width": .6, "ytick.major.width": .6, "pdf.fonttype": 42})
    avail = [(p, n) for p, n in DATA if seeds(p)]
    fig, axs = plt.subplots(1, len(avail), figsize=(7.0, 1.55))
    axs = np.atleast_1d(axs)
    for ax, (p, name) in zip(axs, avail):
        S = [with_w3(load_seed(p, s), p, s) for s in seeds(p)]
        fa = np.mean([[abs(r["fedavg"][0]["test"]["EOD"]), r["fedavg"][0]["test"]["acc"]] for r in S], 0)
        ax.scatter(*fa, s=55, c="#222222", marker="*", linewidths=0, zorder=7, label="FedAvg")
        for f in ("fedhardt", "fadeorc", "fade", "fairfed", "fairfedrw", "locreg", "fedbcd", "fedpen"):
            meths = [m for m in S[0] if family(m) == f]
            pts = []
            for m in meths:
                if f == "fedbcd":   # per eps: checkpoint with the smallest selection |EOD|
                    e_ = float(m.split(":")[1])
                    v = [min([x for x in r[m] if x.get("L_cert", x["L"]) <= (1 + e_) * x["L_star"]] or r[m][:1], key=lambda x: abs(x["sel"]["EOD"])) for r in S]
                elif f == "fedpen":   # per lambda: certified checkpoint (PEN_EPS) with the smallest selection |EOD|
                    v = [min([x for x in r[m] if x.get("round", -1) > 0 and x.get("L_cert", x["L"]) <= (1 + PEN_EPS) * x["L_star"]] or r[m][:1],
                             key=lambda x: abs(x["sel"]["EOD"])) for r in S]
                else:
                    v = [r[m][-1] for r in S]
                pts.append((np.mean([abs(x["test"]["EOD"]) for x in v]), np.mean([x["test"]["acc"] for x in v]), float(m.split(":")[1])))
            if not pts: continue
            pts = np.array(sorted(pts, key=lambda t: t[2]))
            hollow = f in ("fedhardt", "fadeorc")
            ax.plot(pts[:, 0], pts[:, 1], ls="-" if f in ("fedbcd", "fedpen", "locreg") else "none", lw=2 if f in ("fedbcd", "fedpen") else 1,
                    color=COL[f], marker=MRK[f], ms=4.5 if f in ("fedbcd", "fedpen") else 3.8,
                    mfc="white" if hollow else COL[f], mec=COL[f], mew=.9 if hollow else .6,
                    zorder=6 if f in ("fedbcd", "fedpen") else 4, label=dict(FAM)[f].replace("$^\\dagger$", "").replace("$^\\ddagger$", "").replace("\\ ", " "))
        ax.set_title(name, fontsize=7.5, pad=3)
        ax.set_xlabel("test |EOD|", labelpad=1)
        ax.grid(True, lw=.4, color="#e4e4e4"); ax.set_axisbelow(True)
        ax.tick_params(length=2, pad=1.5)
    axs[0].set_ylabel("test accuracy", labelpad=1)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=9, frameon=False, fontsize=6.3, handlelength=1.6, columnspacing=1.0,
               bbox_to_anchor=(.5, -.04))
    fig.tight_layout(rect=(0, .1, 1, 1), w_pad=.6)
    fig.savefig(out, bbox_inches="tight"); fig.savefig(str(out).replace(".pdf", ".png"), dpi=200, bbox_inches="tight")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delta", type=float, default=0.01)
    o = ap.parse_args()
    rows = table(o.delta, ROOT / "out" / "tab_fed_unrestricted.tex")
    for k, v in rows.items(): print(f"{k[0]:12s} {k[1]:10s} acc {v[0]:.4f} |EOD| {v[1]:.3f}")
    figure(ROOT / "out" / "fig_fed.pdf")


if __name__ == "__main__":
    main()
