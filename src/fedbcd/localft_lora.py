"""Review 6: Zhou & Goel (2025) FT baseline on Bios-LoRA (see src/fedbcd/localft.py for the method). Stage 1 = the FedIT adapter theta*.
Each client freezes the backbone and adapter and fine-tunes the classifier head (Linear 768 -> 2) on its own training data with
alpha * CE + |local soft EOD| (when it holds positives of both groups), Adam lr 5e-3, full batch on the cached CLS features.
The HF test split has no clients, so each test point of cell (s, y) is served by client i with probability proportional to client i's
training count in that cell (the test data follows the clients' distribution). Same alphas / steps as src/fedbcd/localft.py.
Writes results/fed_acs/lora_bios_s<seed>_lft/log.jsonl.  Usage: python -m src.fedbcd.localft_lora --seed 0
"""
import argparse, json
import numpy as np
import torch, torch.nn.functional as F
from .fed_lora import make_clients, DEV
from ..report.fed_report import RES
from ..fedlora.fl import batches
from ..fedlora.model import Classifier
from .localft import ALPHAS, STEPS, union_metrics


@torch.no_grad()
def cls_feats(model, data, idx=None, bs=256):
    """Penultimate (CLS) features of the trained RoBERTa-LoRA model."""
    model.eval(); ids, am = data["input_ids"], data["attention_mask"]
    if idx is not None: ids, am = ids[idx], am[idx]
    out = []
    for b in batches(len(ids), bs):
        x = ids[b].to(DEV); m = am[b].to(DEV).long(); L = int(m.sum(1).max())
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model.backbone(input_ids=x[:, :L], attention_mask=m[:, :L]).last_hidden_state[:, 0]
        out.append(h.float())
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--alpha", type=float, default=0.3)
    ap.add_argument("--clients", type=int, default=10); ap.add_argument("--ce-only", action="store_true"); a = ap.parse_args()
    data, clients = make_clients(a.seed, a.alpha, a.clients); tr, test = data["train"], data["test"]
    model = Classifier(r=8, alpha=16.0).to(DEV)
    model.load_adapter_state(torch.load(RES / f"lora_bios_s{a.seed}" / "adapter_fedavg.pt", weights_only=True))
    W0, b0 = model.head.weight.detach().clone().float(), model.head.bias.detach().clone().float()
    ys, ss = test["y"].numpy(), test["s"].numpy(); rng = np.random.default_rng(7000 + a.seed)
    cnt = np.array([[[((tr["s"][c["tr"]] == s_) & (tr["y"][c["tr"]] == y_)).sum().item() for y_ in (0, 1)] for s_ in (0, 1)] for c in clients], float)
    owner = np.empty(len(ys), int)
    for s_ in (0, 1):
        for y_ in (0, 1):
            idx = np.flatnonzero((ss == s_) & (ys == y_)); pr = cnt[:, s_, y_] / cnt[:, s_, y_].sum()
            owner[idx] = rng.choice(len(clients), size=len(idx), p=pr)
    Fte = cls_feats(model, test)
    T = lambda v: torch.as_tensor(np.asarray(v), device=DEV)
    H = []
    for i, c in enumerate(clients):
        ti = np.flatnonzero(owner == i)
        H.append({"tr": (cls_feats(model, tr, c["tr"]), T(tr["y"][c["tr"]].numpy()), T(tr["s"][c["tr"]].numpy())),
                  "sel": (cls_feats(model, tr, c["sel"]), T(tr["y"][c["sel"]].numpy()), T(tr["s"][c["sel"]].numpy())),
                  "te": (Fte[ti], T(ys[ti]), T(ss[ti]))})
    prob = lambda X, W, b: torch.softmax(X @ W.T + b, -1)[:, 1]
    ev = lambda heads, k: union_metrics([prob(h[k][0], W, b) for h, (W, b) in zip(H, heads)], [h[k][1] for h in H], [h[k][2] for h in H])
    out = RES / f"lora_bios_s{a.seed}_{'lce' if a.ce_only else 'lft'}"; out.mkdir(exist_ok=True); log = open(out / "log.jsonl", "w")
    base = [(W0, b0)] * len(H)
    log.write(json.dumps({"method": "fedavg", "round": -1, "sel": ev(base, "sel"), "test": ev(base, "te")}) + "\n")
    for al in ((1.0,) if a.ce_only else ALPHAS):
        heads = {t: [] for t in STEPS}
        for h in H:
            X, y, s = h["tr"]; f, m = (s == 1) & (y == 1), (s == 0) & (y == 1); both = bool(f.any() and m.any())
            W, b = W0.clone().requires_grad_(True), b0.clone().requires_grad_(True); opt = torch.optim.Adam([W, b], lr=5e-3)
            for t in range(1, max(STEPS) + 1):
                z = X @ W.T + b; p = torch.softmax(z, -1)[:, 1]
                loss = al * F.cross_entropy(z, y.long()) + ((p[f].mean() - p[m].mean()).abs() if both and not a.ce_only else 0.0)
                opt.zero_grad(); loss.backward(); opt.step()
                if t in heads: heads[t].append((W.detach().clone(), b.detach().clone()))
        for t in STEPS:
            log.write(json.dumps({"method": ("localce:1" if a.ce_only else f"localft:{al:g}"), "round": t, "sel": ev(heads[t], "sel"), "test": ev(heads[t], "te")}) + "\n")
        r = ev(heads[200], "te"); print(f"[lora_bios_s{a.seed}] localft:{al:g} step 200 test acc {r['acc']:.4f} EOD {r['EOD']:+.3f}", flush=True)
    r = ev(base, "te"); print(f"[lora_bios_s{a.seed}] reassigned test, FedAvg: acc {r['acc']:.4f} EOD {r['EOD']:+.3f}", flush=True)


if __name__ == "__main__":
    main()
