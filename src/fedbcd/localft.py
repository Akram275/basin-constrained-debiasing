"""Review 6, baseline: Zhou & Goel (2025, arXiv:2501.15318), "A Post-Processing-Based Fair Federated Learning Framework", FT variant.

Stage 1 is the FedAvg model theta* (shared with every method). Stage 2 is fully local: each client freezes all layers but the last and
fine-tunes it on its own training data with  alpha * BCE + l',  l' = |local soft EOD gap| (equal-opportunity version of their EO loss, the
metric we report, as for FedFB), when the client holds positives of both groups (else alpha * BCE only). Adam, lr 5e-3 (their Table 6),
full batch. The debiased heads are NOT aggregated: every client keeps its own model, applied to its own selection / test points, and we
report the metrics on the union. Matched budget: 6 alpha values x 4 checkpoints (steps 25, 50, 100, 200), no communication after Phase 1.
Writes results/fed_acs/<tag>_lft/log.jsonl in the format of fed_acs (method localft:<alpha>, round = local steps).
Usage: python -m src.fedbcd.localft --task income --seed 0     (same data flags as src.fedbcd.fed_acs)
"""
import argparse, json
import torch, torch.nn.functional as F
from .acs import DEV, MLP
from .fed_acs import load_fed
from ..report.fed_report import RES

ALPHAS, STEPS = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0), (25, 50, 100, 200)


def union_metrics(P, Y, S):
    """Metrics over the concatenation of the clients' predictions."""
    p, y, s = torch.cat(P), torch.cat(Y).float(), torch.cat(S)
    yh = (p >= .5).float(); f, m = (s == 1) & (y == 1), (s == 0) & (y == 1)
    return {"acc": float((yh == y).float().mean()), "EOD": float(yh[f].mean() - yh[m].mean()), "EOD_soft": float(p[f].mean() - p[m].mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="income"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--clients", type=int, default=None)
    ap.add_argument("--alpha", type=float, default=0.5); ap.add_argument("--target", default=None); ap.add_argument("--src", required=True)
    ap.add_argument("--ce-only", action="store_true", help="diagnostic: no fairness term (pure local fine-tuning) -> <src>_lce")
    a = ap.parse_args()
    states, clients, union = load_fed(a.task, a.seed, K=a.clients, alpha=a.alpha, target=a.target)
    net = MLP(union["tr"][0].shape[1], (32, 32))
    th = torch.load(RES / a.src / "theta_fedavg.pt", weights_only=True).to(DEV)
    W, b = th[net.head][:-1].clone(), th[net.head][-1:].clone()
    body = th.clone()

    def feats(X):   # penultimate tanh features of theta* (all layers but the last)
        ws = torch.split(body, net.sizes); h = X
        for i in range(0, len(ws) - 2, 2): h = torch.tanh(h @ ws[i].view(net.shapes[i]).T + ws[i + 1])
        return h
    H = [{k: (feats(c[k][0]), c[k][1], c[k][2]) for k in ("tr", "sel", "te")} for c in clients]
    out = RES / f"{a.src}_{'lce' if a.ce_only else 'lft'}"; out.mkdir(exist_ok=True); log = open(out / "log.jsonl", "w")
    ev = lambda heads, k: union_metrics([torch.sigmoid(h[k][0] @ w + bb) for h, (w, bb) in zip(H, heads)], [h[k][1] for h in H], [h[k][2] for h in H])
    base = [(W, b)] * len(H)
    log.write(json.dumps({"method": "fedavg", "round": -1, "sel": ev(base, "sel"), "test": ev(base, "te")}) + "\n")
    nfair = sum(1 for h in H if ((h["tr"][2] == 1) & (h["tr"][1] == 1)).any() and ((h["tr"][2] == 0) & (h["tr"][1] == 1)).any())
    for al in ((1.0,) if a.ce_only else ALPHAS):
        heads = {t: [] for t in STEPS}
        for h in H:
            X, y, s = h["tr"]; f, m = (s == 1) & (y == 1), (s == 0) & (y == 1); both = bool(f.any() and m.any())
            w, bb = W.clone().requires_grad_(True), b.clone().requires_grad_(True); opt = torch.optim.Adam([w, bb], lr=5e-3)
            for t in range(1, max(STEPS) + 1):
                z = X @ w + bb; p = torch.sigmoid(z)
                loss = al * F.binary_cross_entropy_with_logits(z, y.float()) + ((p[f].mean() - p[m].mean()).abs() if both and not a.ce_only else 0.0)
                opt.zero_grad(); loss.backward(); opt.step()
                if t in heads: heads[t].append((w.detach().clone(), bb.detach().clone()))
        for t in STEPS:
            log.write(json.dumps({"method": ("localce:1" if a.ce_only else f"localft:{al:g}"), "round": t, "sel": ev(heads[t], "sel"), "test": ev(heads[t], "te")}) + "\n")
        r = ev(heads[200], "te"); print(f"[{a.src}] localft:{al:g} step 200 test acc {r['acc']:.4f} EOD {r['EOD']:+.3f}", flush=True)
    print(f"[{a.src}] {len(H)} clients, {nfair} with positives of both groups in their training data", flush=True)


if __name__ == "__main__":
    main()
