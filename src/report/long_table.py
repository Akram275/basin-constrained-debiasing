"""Review 5: matched-COMMUNICATION control. FedFB, local penalty and FedAvg trained 340 rounds (scripts/run_long.sh), selected with the
paper's rule among checkpoints at total rounds 120,190,270,340 (= Phase 1 40 + Fed-BCD rounds 80,150,230,300), vs Fed-BCD (main_table.json).
Prints per setting the 3-seed mean test |EOD| / acc and per-seed wins of each Fed-BCD rule; writes results/fed_acs/long_table.json.
Usage: python -m src.report.long_table   (settings with unfinished jobs are reported as partial)
"""
import collections, glob, json
import numpy as np
from .fed_report import RES
from .main_table import pick

SETS = ["income", "pubcov", "adult_a0.5", "celeba_attr", "bios_surgeon"]
M = json.load(open(RES / "main_table.json")); out = {}
for p in SETS:
    rows = collections.defaultdict(dict); partial = False
    for s in (0, 1, 2):
        fam = collections.defaultdict(list); base = None
        dirs = glob.glob(str(RES / f"{p}_s{s}_long_*"))
        if any(not (__import__("pathlib").Path(d) / "log.jsonl").exists() for d in dirs): partial = True   # job never started (e.g. OOM)
        for f in glob.glob(str(RES / f"{p}_s{s}_long_*" / "log.jsonl")):
            L = [json.loads(l) for l in open(f)]
            if not L or max(r["round"] for r in L) < 340: partial = True; continue
            base = base or next(r for r in L if r["method"] == "fedavg")
            for r in L:
                if r["method"] != "fedavg" and r["round"] in (120, 190, 270, 340): fam[r["method"].split(":")[0]].append(r)
        n_exp = 13
        if sum(1 for _ in glob.glob(str(RES / f"{p}_s{s}_long_*"))) < n_exp: partial = True
        for k, c in fam.items():
            q = pick(base, c) if k != "fedavg" else max(c, key=lambda r: r["round"])
            rows[k + "340"][s] = (abs(q["test"]["EOD"]), q["test"]["acc"], f"{q['method']}@{q['round']}")
    for k in ("pen", "sw", "fedfb", "locreg"): rows[k] = dict(enumerate(M[p][k]))
    out[p] = {k: {str(s): v for s, v in d.items()} for k, d in rows.items()}
    line = []
    for k in ("pen", "sw", "fedfb", "fedfb340", "locreg", "locreg340", "fedavg340"):
        d = rows.get(k, {})
        if d: line.append(f"{k} {np.mean([v[0] for v in d.values()]):.3f}/{100*np.mean([v[1] for v in d.values()]):.1f}({len(d)})")
    wins = {f"{o}<{b}": sum(rows[o][s][0] < rows[b][s][0] for s in rows[b] if s in rows[o]) for o in ("pen", "sw") for b in ("fedfb340", "locreg340") if b in rows}
    print(p, "PARTIAL" if partial else "", " | ".join(line), wins)
json.dump(out, open(RES / "long_table.json", "w"), indent=1)
