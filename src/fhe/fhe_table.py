"""results/fhe/{bench.json, exact_*.json} -> out/tab_fhe.tex (costs: single-threaded bench; exactness: encrypted vs plaintext runs)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results" / "fhe"
ROWS = [("income", "Income", "income_s0"), ("pubcov", "PubCov", "pubcov_s0"), ("adult", "Adult", "adult_a0.5_s0"),
        ("celeba", "CelebA", "celeba_attr_s0"), ("bios", "Bios", "bios_surgeon_s0")]


def main():
    bench = {r["name"]: r for r in json.loads((R / "bench.json").read_text())}
    L = [r"\begin{tabular}{@{}lrrrrlc@{}}", r"\toprule",
         r" & & & \multicolumn{2}{c}{per round} & \multicolumn{2}{c}{vs.\ plaintext} \\ \cmidrule(lr){4-5}\cmidrule(l){6-7}",
         r"Data & $n$ & $d$ & client & upload & $\max|\Delta|$ & final \\", r"\midrule"]
    for key, name, src in ROWS:
        b = bench[key]
        up = b["n_ct"] * b["ct_bytes"] / 1e6
        ratio = b["n_ct"] * b["ct_bytes"] / b["plain_bytes"]
        cl = (b["client_enc_s"] + b["client_partial_s"]) * 1e3
        sv = (b["server_add_s"] + b["server_fuse_s"]) * 1e3
        f = R / f"exact_{src}.json"
        if f.exists():
            ex = json.loads(f.read_text())
            md = max(e["max_metric_diff"] for e in ex)
            rounds = ex[0]["rounds"]
            same = all(abs(e["plain_final"]["test"][m] - e["fhe_final"]["test"][m]) < 5e-5 for e in ex for m in ("acc", "EOD"))
            man, ex_ = f"{md:.0e}".split("e")
            val = "0" if md == 0 else f"${man}\\cdot10^{{{int(ex_)}}}$"
            exs = val
            fin = r"\checkmark" if same else r"$\times$"
        else:
            exs, fin = "--", "--"
        L.append(f"{name} & {b['n']} & {b['d']/1e3:.1f}k & {cl:.0f}\\,ms & {up:.1f}\\,MB ({ratio:.0f}$\\times$) & {exs} & {fin} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (ROOT / "out" / "tab_fhe.tex").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
