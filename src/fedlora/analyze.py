"""Summarize go/no-go runs.

For every run / round / probe we compute, per metric M in {EOD, SPD, FPD} (+ _soft):
  err_lin_val  = |sum_i w_i M(client_i, val)  - M(product merge, val)|   (linearity, exact merge)
  err_lin_fac  = |sum_i w_i M(client_i, val)  - M(factor merge, val)|    (linearity, FedIT merge)
  err_loc      = |sum_i w_i M(client_i, own data) - M(product merge, val)| (FADE's local reports)
  cross_effect = |M(factor merge) - M(product merge)|                     (LoRA cross terms)
Results are averaged over rounds >= --burn and over probes, then over seeds.

Usage: python -m src.fedlora.analyze [--task nurse_surgeon] [--burn 2]
Writes results/summary_<task>.csv and prints a table.
"""
from __future__ import annotations

import argparse
import json
import re

import numpy as np
import pandas as pd

from .data import ROOT

METRICS = ["EOD", "SPD", "FPD", "EOD_soft", "SPD_soft", "FPD_soft"]


def load_rows(task):
    """Per-round records of every go/no-go run of a task (aggregation rule, Dirichlet alpha, seed)."""
    pat = re.compile(rf"{task}_(fedit|ffa|exact)_a([\d.]+)_s(\d+)$")
    recs = []
    for d in sorted((ROOT / "results").iterdir()):
        mt = pat.match(d.name)
        if not mt or not (d / "rounds.jsonl").exists():
            continue
        agg, alpha, seed = mt.group(1), float(mt.group(2)), int(mt.group(3))
        final = json.loads((d / "final.json").read_text())["test"] if (d / "final.json").exists() else None
        for line in (d / "rounds.jsonl").read_text().splitlines():
            r = json.loads(line)
            for p in r["probes"]:
                rec = {"agg": agg, "alpha": alpha, "seed": seed, "round": r["round"],
                       "fedavg_probe": p["fedavg"], "cross_rel": p["cross_rel"],
                       "done": final is not None}
                for m in METRICS:
                    rec[f"err_lin_val_{m}"] = abs(p["pred_val"][m] - p["product"][m])
                    rec[f"err_lin_fac_{m}"] = abs(p["pred_val"][m] - p["factor"][m])
                    rec[f"err_loc_{m}"] = abs(p["pred_loc"][m] - p["product"][m])
                    rec[f"cross_effect_{m}"] = abs(p["factor"][m] - p["product"][m])
                    # spread of client fairness: how much cancellation is available
                    rec[f"prod_{m}"] = p["product"][m]
                recs.append(rec)
    return pd.DataFrame(recs)


def final_table(task):
    """Final metrics of every go/no-go run of a task."""
    pat = re.compile(rf"{task}_(fedit|ffa|exact)_a([\d.]+)_s(\d+)$")
    rows = []
    for d in sorted((ROOT / "results").iterdir()):
        mt = pat.match(d.name)
        if mt and (d / "final.json").exists():
            t = json.loads((d / "final.json").read_text())["test"]
            rows.append({"agg": mt.group(1), "alpha": float(mt.group(2)), "seed": int(mt.group(3)), **t})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="nurse_surgeon")
    ap.add_argument("--burn", type=int, default=0, help="ignore rounds < burn")
    ap.add_argument("--metric", default="EOD")
    args = ap.parse_args()
    df = load_rows(args.task)
    if df.empty:
        print("no runs yet")
        return
    df = df[df["round"] >= args.burn]
    m = args.metric
    cols = ["cross_rel", f"cross_effect_{m}", f"err_lin_val_{m}", f"err_lin_fac_{m}", f"err_loc_{m}",
            f"cross_effect_{m}_soft", f"err_lin_val_{m}_soft", f"err_lin_fac_{m}_soft"]
    per_run = df.groupby(["agg", "alpha", "seed"])[cols].mean()
    summ = per_run.groupby(["agg", "alpha"]).agg(["mean", "std"])
    n = per_run.groupby(["agg", "alpha"]).size().rename("n_seeds")
    pd.set_option("display.width", 250)
    print(f"== per-probe errors on {m} (rounds >= {args.burn}), mean(std) over seeds")
    flat = summ.copy()
    flat.columns = [f"{a}|{b}" for a, b in flat.columns]
    flat = flat.join(n)
    print(flat.round(4).to_string())
    flat.to_csv(ROOT / "results" / f"summary_{args.task}_{m}.csv")
    # by round (to see whether cross terms shrink over training)
    byr = df.groupby(["agg", "alpha", "round"])[["cross_rel", f"cross_effect_{m}_soft"]].mean().unstack(0)
    byr.to_csv(ROOT / "results" / f"byround_{args.task}_{m}.csv")
    ft = final_table(args.task)
    if not ft.empty:
        print("\n== final test metrics, mean over seeds")
        print(ft.groupby(["agg", "alpha"])[["acc", "EOD", "SPD", "FPD"]].agg(["mean", "std"]).round(4).to_string())


if __name__ == "__main__":
    main()
