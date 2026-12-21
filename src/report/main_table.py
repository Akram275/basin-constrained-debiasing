"""Main federated table (out/tab_fed.tex) at a MATCHED model-selection budget (review 2, W2-W4 and fix 1).

Every family gets 4 candidates per hyperparameter value (2 on Bios-LoRA) and the paper's selection rule (within one accuracy point of
FedAvg on the selection split, smallest selection |EOD|):
  Fed-BCD (penalty rule, the method)    certified checkpoints (L_cert <= 1.3 L*) at rounds 80,150,230,300 (Bios-LoRA 80,150)
  switching rule (ablation)             certified checkpoints (L_cert <= (1+eps) L*) at the same rounds
  averaged local gaps (ablation)        penalty rule on the mean of the clients' local soft gaps (FedFair's estimator), same certificate
  started from FedFB (not ranked)       penalty rule from this table's FedFB model, read from compose.json (run src.report.compose_table, then rerun)
  FedFair                               Phase-2 runs from theta* (Adam and SGD variants), checkpoints at the same rounds
  local last-layer FT (Zhou & Goel 2025) per-client heads, 6 alphas x steps 25,50,100,200 (src/fedbcd/localft.py)
  FedFB, local penalty, FairFed(+RW)    reruns with checkpoints at rounds 10,20,30,40 (Bios-LoRA 10,20), scripts/run_bck.sh
  local penalty post hoc (review 10)    FedAvg-style fine-tuning from theta*, 10 local Adam steps/round, local gap penalty, same lambda grid,
                                        checkpoints and certificate as the penalty rule (scripts/run_ft.sh); ranked as its own method
  FADE, FADE oracle, post-processing    final models of their grids (fewer candidates, not deployable or ~FedAvg)
Marks our cell with a star when Fed-BCD has a smaller test gap than every deployable baseline on every seed.
Writes out/tab_fed.tex, out/tab_fed_bios.tex (frozen Bios, supplement), out/tab_fed_dir5.tex (Adult Dir(5), supplement) and results/fed_acs/main_table.json.
Usage: python -m src.report.main_table
"""
import collections
import json

import numpy as np

from .fed_report import RES, ROOT, load_seed, with_w3

# The six settings of the federated comparison before CelebA-LoRA (used by pairs5, ft_table, lft_table, single_run, compose5).
SETS = [("income", "ACSIncome"), ("pubcov", "ACSPubCov"), ("adult_a0.5", "Adult"), ("celeba_attr", "CelebA"), ("bios_surgeon", "Bios"),
        ("lora_bios", "Bios-LoRA")]
# Table 3 of the paper: frozen Bios moved to the supplement (tab_fed_bios.tex) to make room for CelebA-LoRA (Brown_Hair, CLIP ViT-B/32 +
# LoRA, 100 clients, scripts/fedbcd/run_lora_celeba_brown.sh). The paper's average ranks count all seven settings (RANKED).
TABLE3 = [("income", "ACSIncome"), ("pubcov", "ACSPubCov"), ("adult_a0.5", "Adult"), ("celeba_attr", "CelebA"), ("lora_bios", "Bios-LoRA"),
          ("lora_celeba_brown", "CelebA-LoRA")]
SUPP = [("bios_surgeon", "Bios")]
RANKED = SETS + [("lora_celeba_brown", "CelebA-LoRA")]
P2, BL = ({80, 150, 230, 300}, {80, 150}), ({10, 20, 30, 40}, {10, 20})
PEN = lambda m, r: r.get("L_cert", r["L"]) <= 1.3 * r["L_star"]
SW = lambda m, r: r.get("L_cert", r["L"]) <= (1 + float(m.split(":")[1])) * r["L_star"]
# key -> (label, attr at test, self-reports, rounds (frozen-encoder grid), source, method predicate, certificate, budget rounds)
FAMS = {
    "pen": ("Fed-BCD, penalty rule", "no", "no", "2020", "R", lambda m: m.startswith("fedpen:"), PEN, P2),
    "ftloc": ("\\quad post hoc from FedAvg", "no", "no", "1864", "ft", lambda m: m.startswith("ftloc:"), PEN, P2),
    "ftglob": ("\\quad pooled gap, local steps", "no", "no", "1864", "ft", lambda m: m.startswith("ftglob:"), PEN, P2),
    "cmp": ("\\quad started from FedFB", "no", "no", "2220", "cmp", None, None, None),
    "sw": ("Fed-BCD, switching rule", "no", "no", "1360", "R", lambda m: m.startswith("fedbcd:") and len(m.split(":")) == 2, SW, P2),
    "loc": ("\\quad averaged local gaps", "no", "no", "2020", "ploc", lambda m: m.startswith("fedpenloc:"), PEN, P2),
    "fedfair": ("FedFair", "no", "no", "4000", "w3", lambda m: m.startswith("fedfair"), None, P2),
    "fedfb": ("FedFB", "no", "no", "240", "bck", lambda m: m.startswith("fedfb:"), None, BL),
    "locreg": ("Local penalty", "no", "no", "240", "bck", lambda m: m.startswith("locreg:"), None, BL),
    "lft": ("Local last-layer FT$^\\S$", "no", "no", "40", "lft", lambda m: m.startswith("localft:"), None, None),
    "fedfb340": ("\\quad 340 rounds", "no", "no", "2040", "long", lambda m: m.startswith("fedfb:"), None, ({120, 190, 270, 340}, set())),
    "locreg340": ("\\quad 340 rounds ", "no", "no", "2040", "long", lambda m: m.startswith("locreg:"), None, ({120, 190, 270, 340}, set())),
    "fairfed": ("FairFed", "no", "yes", "120", "bck", lambda m: m.startswith("fairfed:"), None, BL),
    "fairfedrw": ("FairFed + reweighing", "no", "yes", "80", "bck", lambda m: m.startswith("fairfedrw:"), None, BL),
    "fade": ("FADE (self-reports)", "no", "yes", "80", "R", lambda m: m.startswith("fade:"), None, None),
    "fadeorc": ("FADE (oracle reports)$^\\dagger$", "no", "oracle", "80", "R", lambda m: m.startswith("fadeorc:"), None, None),
    "fedhardt": ("Fed.\\ post-processing$^\\ddagger$", "yes", "no", "41", "R", lambda m: m.startswith("fedhardt:"), None, None),
}
ABL, NODEP, OURS = ("loc", "cmp"), ("fadeorc", "fedhardt"), ("pen", "sw")
HIDE = ("lft", "ftglob")   # lft: one model per client, supplement (src/report/lft_table.py). ftglob: our estimator with local steps, supplement (src/report/ft_table.py)
BASE = [k for k in FAMS if k not in OURS + ABL + NODEP + HIDE]
MISSING = {"income": "12/50", "pubcov": "11/50", "adult_a0.5": "3--5/10", "adult_a5": "0/10", "celeba_attr": "17--24/100",
           "bios_surgeon": "33--38/50", "lora_bios": "4--7/10",
           "lora_celeba_brown": "39--51/100"}


def logs(p, s, sufs):
    """Records of the run directories with the given suffixes, grouped by method."""
    out = collections.defaultdict(list)
    for suf in sufs:
        f = RES / f"{p}_s{s}{suf}" / "log.jsonl"
        if f.exists():
            for l in open(f):
                r = json.loads(l)
                if r["method"] != "fedavg": out[r["method"]].append(r)
    return out


def logs_glob(p, s, kind="long"):
    """340-round baselines (scripts/run_long.sh, kind "long") and post-hoc local-step fine-tuning (scripts/run_ft.sh, kind "ft"):
    one directory per method, <p>_s<s>_<kind>_<method>."""
    out = collections.defaultdict(list)
    for f in sorted(RES.glob(f"{p}_s{s}_{kind}_*/log.jsonl")):
        for l in open(f):
            r = json.loads(l)
            if r["method"] not in ("fedavg", "fedavg:0"): out[r["method"]].append(r)
    return out


def pick(base, cands):
    """Selection rule: smallest selection |EOD| among candidates within one accuracy point of the start."""
    ok = [r for r in [base] + cands if r["sel"]["acc"] >= base["sel"]["acc"] - 0.01]
    return min(ok, key=lambda r: abs(r["sel"]["EOD"]))


def setting(p, seeds=(0, 1, 2)):
    """Selected test metrics of every family for one setting, per seed."""
    lora = p.startswith("lora_"); rows = collections.defaultdict(list)
    for s in seeds:
        try: R = with_w3(load_seed(p, s), p, s)
        except (FileNotFoundError, IndexError): print(f"  {p} seed {s}: incomplete logs, skipped"); continue
        src = {"R": R, "ploc": logs(p, s, ("_ploc",)), "w3": logs(p, s, ("_w3",)), "bck": logs(p, s, ("_bckA", "_bckB", "_bck")), "lft": logs(p, s, ("_lft",)), "long": logs_glob(p, s), "ft": logs_glob(p, s, "ft")}
        base = R["fedavg"][0]; rows["fedavg"].append((abs(base["test"]["EOD"]), base["test"]["acc"], "fedavg", abs(base["sel"]["EOD"])))
        for k, (_, _, _, _, so, mp, cert, rounds) in FAMS.items():
            if so == "cmp":   # penalty rule started from the FedFB model of this table (src/report/compose_table.py, run after this script)
                cf = RES / "compose.json"
                cm = json.load(open(cf)).get(f"{p}/fb40") if cf.exists() else None
                if cm and s < len(cm): rows[k].append((cm[s]["comp"], cm[s]["comp_acc"], cm[s]["pick"], None))
                continue
            c = [r for m, rs in src[so].items() if mp(m) for r in rs]
            if rounds is not None:
                rs_ = rounds[1] if lora else rounds[0]
                c = [r for r in c if r.get("round", -1) in rs_]
            if cert is not None:
                c = [r for r in c if r.get("round", -1) > 0 and cert(r["method"], r)]
            if not c: continue
            q = pick(base, c)
            rows[k].append((abs(q["test"]["EOD"]), q["test"]["acc"], f"{q.get('method', 'fedavg')}@{q.get('round', -1)}", abs(q["sel"]["EOD"])))
    return rows


def better_budget(r, k, n):
    """Key of the better training budget of baseline k (k or k+"340") by mean SELECTION-split |EOD| over n seeds, never by test.
    rows[k][i] = (test |EOD|, test acc, pick, selection |EOD|) as built by setting()."""
    k2 = k + "340"
    if k2 not in r or len(r[k2]) != n or len(r.get(k, [])) != n: return k
    return k2 if np.mean([x[3] for x in r[k2]]) < np.mean([x[3] for x in r[k]]) else k


def cells(rows, keys):
    """Formatted table cells (best mean in bold, star when ahead on every seed)."""
    full = {k: v for k, v in rows.items() if len(v) == 3}
    best = min((np.mean([x[0] for x in full[k]]) for k in list(OURS) + BASE if k in full), default=None)
    star = {o: o in full and all(k in full for k in BASE) and all(full[o][i][0] < full[k][i][0] for k in BASE for i in range(3)) for o in OURS}
    out = {}
    for k in keys:
        if k not in full: out[k] = "-- & --"; continue
        g = np.mean([x[0] for x in full[k]]); a = 100 * np.mean([x[1] for x in full[k]])
        gs = f"{g:.3f}".lstrip("0")
        if k in list(OURS) + BASE and best is not None and abs(g - best) < 5e-4: gs = f"\\textbf{{{gs}}}"
        if k in OURS and star[k]: gs += "$^\\star$"
        out[k] = f"{gs} & {a:.1f}"
    return out


def write(sets, path):
    """Write the LaTeX table for a list of settings and return the per-setting results."""
    res = {p: setting(p) for p, _ in sets}
    keys = ["fedavg"] + list(FAMS)
    C = {p: cells(res[p], keys) for p, _ in sets}
    n = len(sets)
    L = ["\\begin{tabular}{@{}lccc" + "|cc" * n + "@{}}", "\\toprule",
         " & & & & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{name}}}" for _, name in sets) + "\\\\",
         "Method & \\rotatebox{90}{Attr.\\,at test} & \\rotatebox{90}{Self-reports} & \\rotatebox{90}{Rounds} & "
         + " & ".join(["$|$EOD$|$ & Acc"] * n) + "\\\\", "\\midrule"]
    L.append("FedAvg & no & no & 40 & " + " & ".join(C[p]["fedavg"] for p, _ in sets) + "\\\\")
    ORDER = ["pen", "loc", "cmp", "sw", "fedfair", "fedfb", "fedfb340", "locreg", "locreg340", "ftloc", "fairfed", "fairfedrw", "fade", "fadeorc", "fedhardt"]
    for k in ORDER:
        lab, at, sr, rd, *_ = FAMS[k]
        if k == "fedfair" or k == "fadeorc": L.append("\\midrule")
        L.append(f"{lab} & {at} & {sr} & {rd} & " + " & ".join(C[p][k] for p, _ in sets) + "\\\\")
    L += ["\\midrule", "\\multicolumn{4}{@{}l}{clients with $<$5 minority positives (fairness split)} & "
          + " & ".join(f"\\multicolumn{{2}}{{c}}{{{MISSING[p]}}}" for p, _ in sets) + "\\\\", "\\bottomrule", "\\end{tabular}"]
    open(path, "w").write("\n".join(L) + "\n")
    return res


if __name__ == "__main__":
    res = write(TABLE3, ROOT / "out" / "tab_fed.tex")
    res.update(write(SUPP, ROOT / "out" / "tab_fed_bios.tex"))
    res.update(write([("adult_a5", "Adult, Dir(5)")], ROOT / "out" / "tab_fed_dir5.tex"))
    json.dump({p: dict(v) for p, v in res.items()}, open(RES / "main_table.json", "w"), indent=1)
    for p, rows in res.items():
        print(p, {k: (round(float(np.mean([x[0] for x in v])), 3), len(v)) for k, v in rows.items()})
        if "pen" in rows: print("   pen picks", [x[2] for x in rows["pen"]])
