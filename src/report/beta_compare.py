"""Compare Fed-BCD server-optimizer variants (Adam beta1 0.9 = _cert, 0.5 = _b10.5, 0 = _b10): overshoot and certified selection."""
import json
import sys

import numpy as np

from .fed_report import RES, select

DATA = ["income", "pubcov", "adult_a0.5", "celeba_attr", "bios_surgeon"]
VAR = [("_cert", "0.9"), ("_b10.5", "0.5"), ("_b10", "0"), ("_cos", "cos")]


def load(prefix, s, suf):
    """Records of one seed with the Fed-BCD runs taken from the run directory with suffix suf."""
    recs = {}
    for l in open(RES / f"{prefix}_s{s}" / "log.jsonl"):
        r = json.loads(l)
        if not r["method"].startswith("fedbcd"): recs.setdefault(r["method"], []).append(r)
    f = RES / f"{prefix}_s{s}{suf}" / "log.jsonl"
    if not f.exists() or '"fedbcd:0.3:10"' not in f.read_text(): return None
    for l in open(f):
        r = json.loads(l)
        if r["method"].startswith("fedbcd"): recs.setdefault(r["method"], []).append(r)
    return recs


def main(seeds):
    for p in DATA:
        for suf, b in VAR:
            rows = []
            for s in seeds:
                R = load(p, s, suf)
                if R is None: continue
                ov = {k: [] for k in ("full", "samp")}
                for m, rs in R.items():
                    if not m.startswith("fedbcd"): continue
                    e = float(m.split(":")[1])
                    ov["samp" if len(m.split(":")) > 2 else "full"] += [r["L_cert"] > (1 + e) * r["L_star"] for r in rs]
                a, c = select(R, "fedbcd", 0.01), select(R, "fedbcd10", 0.01)
                lo = select(R, "locreg", 0.01)
                rows.append([np.mean(ov["full"]), np.mean(ov["samp"]), abs(a["test"]["EOD"]), a["test"]["acc"],
                             abs(c["test"]["EOD"]), c["test"]["acc"], abs(lo["test"]["EOD"])])
            if rows:
                v = np.mean(rows, 0)
                print(f"{p:13s} beta1={b:3s} n={len(rows)} overshoot full {v[0]:.2f} samp {v[1]:.2f} | Fed-BCD {v[2]:.3f} ({v[3]*100:.1f}) "
                      f"| 10/round {v[4]:.3f} ({v[5]*100:.1f}) | locreg {v[6]:.3f}")
        print()


if __name__ == "__main__":
    main([int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "0").split(",")])
