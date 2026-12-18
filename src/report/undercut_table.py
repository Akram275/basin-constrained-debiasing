"""Supplement table for the undercut check (src/capacity/undercut.py): best fraction of the EOD gap removed at 0.9 times the
predicted price, with 3000 / 10000 / 30000 probe steps, per setting (min--max over seeds with a positive price)."""
import glob, json
from collections import defaultdict

NAMES = {"income": "ACSIncome", "pubcov": "ACSPubCov", "adult_a0.5": "Adult", "celeba_attr": "CelebA",
         "bios_surgeon": "Bios"}
rows = defaultdict(list)
for f in sorted(glob.glob("results/undercut/*.json")):
    d = json.load(open(f))
    if "ach" not in d:
        continue
    rows[(d["kind"], d["setting"])].append(d)


def rng(v, fmt="{:.0f}"):
    """Range of values as a compact string."""
    lo, hi = min(v), max(v)
    return fmt.format(lo) if fmt.format(lo) == fmt.format(hi) else fmt.format(lo) + "--" + fmt.format(hi)


lines = []
for kind in ("fed", "central"):
    for s in NAMES:
        r = rows.get((kind, s))
        if not r:
            continue
        cells = [("FedAvg " if kind == "fed" else "Central ") + NAMES[s], str(len(r)),
                 rng([x["price_eod"] for x in r], "{:.4f}").replace("0.", ".")]
        cells += [rng([100 * x["ach"][k] for x in r]) for k in ("3000", "10000", "30000")]
        cells.append(f"{sum(x['undercut'] for x in r)}/{len(r)}")
        lines.append(" & ".join(cells) + r" \\")
tot = sum(len(v) for v in rows.values()); und = sum(x["undercut"] for v in rows.values() for x in v)
print(r"""\begin{table}[t]
\centering\small
\caption{Is the predicted price undercut with a larger budget? Models with a positive predicted price of a zero EOD (Theorem~1), the
capacity probe run at $0.9$ times that price, and the best percentage of the gap removed after 3000 (the paper's budget), 10000 and 30000
steps (range over seeds). \emph{Under}: models reaching 95\%%, i.e., needing less slack than predicted. Total: %d of %d.}
\label{tab:undercut}
\begin{tabular}{lcccccc}
\toprule
Model & seeds & price$/\Lc^\star$ & 3k & 10k & 30k & Under \\
\midrule""" % (und, tot))
print("\n".join(lines))
print(r"""\bottomrule
\end{tabular}
\end{table}""")
