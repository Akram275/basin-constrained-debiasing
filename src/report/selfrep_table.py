"""Self- vs oracle-report reweighting (FADE) on federated RoBERTa-LoRA, Bios nurse vs surgeon, 10 clients (supplement,
Sec. 6, "Self-reports"; quoted in Q4 of the paper).

Reads the final test metrics of the descent runs (results/desc_<weighting>_a<alpha>_s<seed>/final.json and
results/mirror_<weighting>_s<seed>/final.json, launched by scripts/fedlora/make_jobs_descent.sh + run_queue.sh) and prints the
mean over seeds of the per-seed test |EOD| (not the |mean| of the signed EOD; on the mirrored partition with oracle reports this gives
.029, the value in the supplement) for FedAvg, FADE with self-reports (fade_loc) and FADE with oracle reports (fade_glob).
Usage: python -m src.report.selfrep_table
"""
import json
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parents[2] / "results"
ROWS = [("Dirichlet(0.3)", "desc_{w}_a0.3"), ("Dirichlet(1)", "desc_{w}_a1.0"), ("Dirichlet(10)", "desc_{w}_a10.0"),
        ("Mirrored", "mirror_{w}")]
COLS = [("FedAvg", "fedavg"), ("self-reports", "fade_loc"), ("oracle reports", "fade_glob")]


def eod(prefix):
    """Mean test |EOD| over the seeds of one run prefix, and the number of seeds found."""
    v = [abs(json.loads(f.read_text())["test"]["EOD"]) for f in sorted(RES.glob(f"{prefix}_s[0-9]/final.json"))]
    return (float(np.mean(v)) if v else float("nan")), len(v)


if __name__ == "__main__":
    print(f"{'partition':16s}" + "".join(f"{c:>16s}" for c, _ in COLS))
    for name, pat in ROWS:
        cells = [eod(pat.format(w=w)) for _, w in COLS]
        print(f"{name:16s}" + "".join(f"{m:>12.3f} ({n})" for m, n in cells))
