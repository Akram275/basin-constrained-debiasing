"""Flatness vs removable gap (paper, Sec. 6, "Flatness does not predict capacity"): fraction of the fairness-split soft EOD that the
capacity probe removes inside the basin of ERM and SAM (rho = 0.2) basins on Bios-LoRA nurse/surgeon, 3 seeds.

Reads results/cap_{erm,sam0.2}_s{0,1,2}/log.jsonl (scripts/capacity/run_cap.sh). U* is the fairness-split soft EOD of the trained model
(last Phase-1 record), and the probe's gain at slack eps is the largest best_in of its "cap:<eps>" records.
    python -m src.report.sam_probe
"""
import collections
import json
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parents[2] / "results"
EPS = ("0.01", "0.03", "0.1", "0.3", "1")
for v in ("erm", "sam0.2"):
    frac = collections.defaultdict(list)
    for s in (0, 1, 2):
        rs = [json.loads(l) for l in open(RES / f"cap_{v}_s{s}" / "log.jsonl")]
        u = abs([r for r in rs if r["phase"] == "p1"][-1]["fairdev"]["EOD_soft"])
        best = collections.defaultdict(float)
        for r in rs:
            if str(r.get("variant", "")).startswith("cap:") and r.get("best_in") is not None:
                best[r["variant"][4:]] = max(best[r["variant"][4:]], r["best_in"])
        for e in EPS: frac[e].append(best[e] / u)
    print(f"{v:7s} removed fraction at eps/L* = " + "  ".join(f"{e}: {np.mean(frac[e]):.2f}" for e in EPS)
          + f"   (per seed at .01: {np.round(frac['0.01'], 2).tolist()})")
