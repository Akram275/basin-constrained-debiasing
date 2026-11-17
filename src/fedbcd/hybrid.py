"""Hybrid baseline: federated post-processing (group thresholds, fed-Hardt) applied on top of a Fed-BCD checkpoint.

Candidates per run: every certified Fed-BCD checkpoint (all eps, full participation, from <tag>_hyb with saved parameters) and theta*,
each used as is or with group thresholds fitted on the pooled fairness split at tolerance c in TOLS (as fedhardt). Selection is the
paper's rule (src/report/fed_report.py): selection accuracy within delta of FedAvg's, then the smallest selection |EOD|. Reports test metrics
next to Fed-BCD alone and fed-Hardt on theta* under the same rule. Needs the attribute at decision time, like fed-Hardt.
Usage: .venv/bin/python -m src.fedbcd.hybrid [--delta 0.01]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .acs import MLP, REG
from .acs_baselines import expected_metrics, hardt
from .fed_acs import load_fed

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "fed_acs"
TOLS = [0.005, 0.01, 0.02, 0.05]   # same grid as fedhardt in the paper
DATA = {"income": dict(task="income"), "pubcov": dict(task="pubcov"), "adult_a0.5": dict(task="adult", alpha=0.5),
        "celeba_attr": dict(task="celeba", target="Attractive", K=100), "bios_surgeon": dict(task="bios", target="surgeon", K=50)}
NAMES = {"income": "ACSIncome", "pubcov": "ACSPubCov", "adult_a0.5": "Adult", "celeba_attr": "CelebA", "bios_surgeon": "Bios"}


def run(prefix, s, delta):
    """Selected Fed-BCD + post-processing hybrid for one setting and seed."""
    T = RES / f"{prefix}_s{s}_hyb"
    if not (T / "log.jsonl").exists() or '"fedbcd:0.3"' not in (T / "log.jsonl").read_text():
        return None
    a = json.loads((T / "args.json").read_text()); REG["wd"] = a["wd"]
    kw = DATA[prefix]
    _, _, union = load_fed(kw["task"], s, K=kw.get("K"), alpha=kw.get("alpha", 0.5), target=kw.get("target"))
    net = MLP(union["tr"][0].shape[1], tuple(int(x) for x in a["hidden"].split(",")))
    Y = {k: union[k][1].cpu().numpy() for k in ("fd", "sel", "te")}; S = {k: union[k][2].cpu().numpy() for k in ("fd", "sel", "te")}
    recs = [json.loads(l) for l in open(T / "log.jsonl")]
    base = next(r for r in recs if r["method"] == "fedavg")
    cks = [("theta*", torch.load(T / "theta_fedavg.pt", weights_only=True))]
    for r in recs:
        m = r["method"]
        if m.startswith("fedbcd") and r["L_cert"] <= (1 + float(m.split(":")[1])) * r["L_star"]:   # certified checkpoints only
            cks.append((f"{m}@{r['round']}", torch.load(T / "ckpts" / f"{m}_{r['round']}.pt", weights_only=True)))
    cand = {"fedbcd": [], "fedhardt": [], "hybrid": []}
    for name, th in cks:
        with torch.no_grad():
            P = {k: torch.sigmoid(net.logits(th.to(union[k][0].device), union[k][0])).cpu().numpy() for k in ("fd", "sel", "te")}
        plain = {"name": name, "sel": expected_metrics((P["sel"] >= .5).astype(float), Y["sel"], S["sel"]),
                 "test": expected_metrics((P["te"] >= .5).astype(float), Y["te"], S["te"])}
        post = [{"name": f"{name}+hardt{c:g}", "sel": ms, "test": mt}
                for (c, mt), (_, ms) in zip(hardt(P["fd"], Y["fd"], S["fd"], P["te"], Y["te"], S["te"], TOLS),
                                            hardt(P["fd"], Y["fd"], S["fd"], P["sel"], Y["sel"], S["sel"], TOLS))]
        if name == "theta*":
            cand["fedbcd"].append(plain); cand["hybrid"].append(plain); cand["fedhardt"] += [plain] + post
        else:
            cand["fedbcd"].append(plain); cand["hybrid"] += [plain] + post
    out = {}
    for f, C in cand.items():
        ok = [r for r in C if r["sel"]["acc"] >= base["sel"]["acc"] - delta]
        b = min(ok, key=lambda r: abs(r["sel"]["EOD"]))
        out[f] = (b["test"]["acc"], abs(b["test"]["EOD"]), b["name"])
    out["fedavg"] = (base["test"]["acc"], abs(base["test"]["EOD"]), "theta*")
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--delta", type=float, default=0.01); o = ap.parse_args()
    res = {}
    for p in DATA:
        R = [r for r in (run(p, s, o.delta) for s in range(3)) if r]
        if not R: continue
        res[p] = R
        print(f"\n{NAMES[p]} ({len(R)} seeds)")
        for f in ("fedavg", "fedbcd", "fedhardt", "hybrid"):
            v = np.array([[r[f][0], r[f][1]] for r in R])
            print(f"  {f:9s} acc {v[:, 0].mean():.4f} |EOD| {v[:, 1].mean():.3f} +- {v[:, 1].std():.3f}   picks {[r[f][2] for r in R]}")
    (RES / "hybrid.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
