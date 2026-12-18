"""Review round 6, question 2: the achieved fractions of Figure 2 / the 91-100% claim, on the TEST split.
In-sample (cap_corr.py): min |U_cert| over certified checkpoints, U on the pooled fairness splits.
Here: among the certified checkpoints of fedbcd:e, pick the one with the smallest |soft EOD| on the SELECTION split,
and report the reduction of the soft and hard test EOD relative to the FedAvg model."""
import json, collections
import numpy as np
from src.report.fed_report import load_seed, RES

SETS = ["income", "pubcov", "adult_a0.5", "adult_a5", "celeba_attr", "bios_surgeon"]
EPS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]
cc = json.load(open(RES / "cap_corr.json"))
out = {}
for p in SETS:
    for s in (0, 1, 2):
        key = f"{p}_s{s}"; R = load_seed(p, s)
        f_ = RES / f"{key}_smalleps" / "log.jsonl"
        if f_.exists():
            for l in open(f_):
                r = json.loads(l)
                if r["method"].startswith("fedbcd:"): R[r["method"]].append(r)
        fa = R["fedavg"][-1]["test"]
        row = {}
        for e in EPS:
            m = f"fedbcd:{e:g}"
            cert = [r for r in R.get(m, []) if r.get("L_cert", r["L"]) <= (1 + e) * r["L_star"] and "sel" in r]
            if not cert: continue
            b = min(cert, key=lambda r: abs(r["sel"]["EOD_soft"]))
            row[str(e)] = {"soft": 1 - abs(b["test"]["EOD_soft"]) / abs(fa["EOD_soft"]),
                           "hard": 1 - abs(b["test"]["EOD"]) / abs(fa["EOD"]),
                           "insample": cc[key]["ach"].get(str(e)), "pred_ns": cc[key]["pred_ns"].get(str(e)),
                           "acc_drop": fa["acc"] - b["test"]["acc"]}
        out[key] = row
json.dump(out, open(RES / "cap_corr_test.json", "w"), indent=1)
for p in SETS:
    for e in ("0.001", "0.01"):
        v = [out[f"{p}_s{s}"][e] for s in (0, 1, 2) if e in out[f"{p}_s{s}"]]
        print(f"{p:13s} eps {e}: in-sample {[round(x['insample'],2) for x in v]}  test soft {[round(x['soft'],2) for x in v]}  "
              f"test hard {[round(x['hard'],2) for x in v]}  acc drop {[round(100*x['acc_drop'],2) for x in v]}")
pts = [(v["pred_ns"], v["soft"]) for r in out.values() for v in r.values() if v["pred_ns"] is not None]
print("test-soft fraction exceeds Theorem 1 (+.02) at", sum(a > p + .02 for p, a in pts), "/", len(pts),
      "; in-sample exceeds at", sum(v["insample"] > v["pred_ns"] + .02 for r in out.values() for v in r.values()))
print("saturated predictions (pred_ns>=.999):", sum(p >= .999 for p, _ in pts), "/", len(pts))
