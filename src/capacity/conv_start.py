"""Review 11, W2: is Fed-BCD finishing an under-trained model? Fed-BCD from a converged start (scripts/fedbcd/run_conv.sh for seed 0,
scripts/fedbcd/run_conv_s12.sh for seeds 1-2).

For each frozen-encoder setting, compares the paper's start (40 FedAvg rounds, results/fed_acs/<p>_s0) with FedAvg trained for 340 rounds
(<p>_s<seed>_cv/theta_start.pt):
  FedAvg gap and accuracy at each start
  Fed-BCD (penalty rule / switching rule) selected with the paper's rule (certified checkpoints at rounds 80,150,230,300, within one
  accuracy point of the START model on the selection split, smallest selection |EOD|)
  capacity at each start (src/cap_corr.capacity): gradient norm, free slack a/2 in units of L*, Corollary 3 and Theorem 1 predictions and
  the achieved fraction of the switching rule at every slack
Writes results/fed_acs/conv_start.json, keyed <p>_s<seed>.  Usage: python -m src.capacity.conv_start [seeds, default 0 1 2]
"""
import collections
import json
import math
import sys

import numpy as np
import torch

from ..fedbcd.acs import MLP
from .cap_corr import EPS, capacity
from ..fedbcd.fed_acs import load_fed
from ..report.main_table import PEN, SW, pick

RES_ = __import__("src.report.fed_report", fromlist=["RES"]).RES
SETS = {"income": dict(task="income"), "pubcov": dict(task="pubcov"), "adult_a0.5": dict(task="adult", alpha=0.5),
        "celeba_attr": dict(task="celeba", K=100, target="Attractive"), "bios_surgeon": dict(task="bios", K=50, target="surgeon")}
ROUNDS = {80, 150, 230, 300}
SWGRID = ("0.01", "0.03", "0.1", "0.3")   # the switching grid of Table 2 (.001/.003 only for the capacity test)
CC = json.load(open(RES_ / "cap_corr.json"))
MT = json.load(open(RES_ / "main_table.json"))


def read(glob):
    """FedAvg record and Fed-BCD records of the run directories matching a glob."""
    base, R = None, collections.defaultdict(list)
    for f in sorted(RES_.glob(glob)):
        for l in open(f):
            r = json.loads(l)
            if r["method"] == "fedavg": base = r
            else: R[r["method"]].append(r)
    return base, R


def sel(base, R, fam, cert):
    """Test |EOD|, accuracy and name of the model the selection rule picks within a family."""
    c = [r for m, rs in R.items() if m.startswith(fam) and (fam == "fedpen:" or m.split(":")[1] in SWGRID) for r in rs
         if r.get("round", -1) in ROUNDS and cert(r["method"], r)]
    q = pick(base, c) if c else base
    return abs(q["test"]["EOD"]), q["test"]["acc"], f"{q.get('method', 'fedavg')}@{q.get('round', -1)}"


def ach(R, U):
    """Fraction of the gap removed by certified Fed-BCD checkpoints at every slack."""
    out = {}
    for e in EPS:
        rs = R.get(f"fedbcd:{e:g}", [])
        if not rs: continue
        cert = [r for r in rs if r.get("L_cert", r["L"]) <= (1 + e) * r["L_star"] and "U_cert" in r]
        out[str(e)] = max(0.0, (abs(U) - min([abs(r["U_cert"]) for r in cert] or [abs(U)])) / abs(U))
    return out


def preds(c):
    """Predicted removable fraction at every slack, with the free slack (Theorem 1) and without it."""
    sg = math.copysign(1.0, c["U_star"])
    ns = {str(e): min(1.0, max(0.0, (math.sqrt(2 * (e * c["L_star"] + c["a"] / 2) * c["q"]) + sg * c["b"]) / abs(c["U_star"]))) for e in EPS}
    t1 = {str(e): min(1.0, math.sqrt(2 * e * c["L_star"] * c["q"]) / abs(c["U_star"])) for e in EPS}
    return ns, t1


SEEDS = [int(x) for x in sys.argv[1:]] or [0, 1, 2]
out = {}
for p, kw in SETS.items():
  for sd in SEEDS:
    k = f"{p}_s{sd}"; th_f = RES_ / f"{k}_cv" / "theta_start.pt"
    if not th_f.exists(): print(k, "no converged model"); continue
    b40, R40 = read(f"{k}/log.jsonl")
    _, Rp40 = read(f"{k}_pen/log.jsonl")
    _, Rs40 = read(f"{k}_smalleps/log.jsonl")
    for m, rs in Rs40.items(): R40[m] += rs
    bcv, Rcv = read(f"{k}_cv[ps]*_*/log.jsonl")
    if bcv is None: print(k, "no converged Fed-BCD runs yet"); continue
    task = kw["task"]; ex = {a: v for a, v in kw.items() if a != "task"}
    states, clients, union = load_fed(task, sd, **ex)
    net = MLP(union["tr"][0].shape[1], (32, 32))
    c = capacity(net, torch.load(th_f, weights_only=True).to(union["tr"][0].device), union)
    c40 = CC[k]
    ns40, t40 = preds(c40); nscv, tcv = preds(c)
    pen40 = MT[p]["pen"][sd]; sw40 = MT[p]["sw"][sd]
    o = {"fedavg40": (abs(b40["test"]["EOD"]), b40["test"]["acc"]), "fedavg340": (abs(bcv["test"]["EOD"]), bcv["test"]["acc"]),
         "pen40": pen40[:2], "sw40": sw40[:2], "pen340": sel(bcv, Rcv, "fedpen:", PEN), "sw340": sel(bcv, Rcv, "fedbcd:", SW),
         "U40": c40["U_star"], "U340": c["U_star"], "grad40": c40["grad_norm"], "grad340": c["grad_norm"],
         "free40": c40["a"] / 2 / c40["L_star"], "free340": c["a"] / 2 / c["L_star"], "L40": c40["L_star"], "L340": c["L_star"],
         "ns40": ns40, "t1_40": t40, "ach40": c40["ach"], "ns340": nscv, "t1_340": tcv, "ach340": ach(Rcv, c["U_star"]), "cap340": c}
    out[k] = o
    f3 = lambda d: {e: round(v, 2) for e, v in d.items()}
    print(f"\n== {k}")
    print(f"  FedAvg   40: |EOD| {o['fedavg40'][0]:.3f} acc {o['fedavg40'][1]:.4f}  L* {o['L40']:.4f} |grad| {o['grad40']:.2e} free {o['free40']:.4f} L*")
    print(f"  FedAvg  340: |EOD| {o['fedavg340'][0]:.3f} acc {o['fedavg340'][1]:.4f}  L* {o['L340']:.4f} |grad| {o['grad340']:.2e} free {o['free340']:.4f} L*")
    print(f"  penalty from 40: {pen40[0]:.3f} acc {pen40[1]:.4f} | from 340: {o['pen340'][0]:.3f} acc {o['pen340'][1]:.4f} ({o['pen340'][2]})")
    print(f"  switch  from 40: {sw40[0]:.3f} acc {sw40[1]:.4f} | from 340: {o['sw340'][0]:.3f} acc {o['sw340'][1]:.4f} ({o['sw340'][2]})")
    print(f"  40 : cor3 {f3(ns40)}  thm1 {f3(t40)}  ach {f3(c40['ach'])}")
    print(f"  340: cor3 {f3(nscv)}  thm1 {f3(tcv)}  ach {f3(o['ach340'])}")
json.dump(out, open(RES_ / "conv_start.json", "w"), indent=1)
