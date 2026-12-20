"""Federated RoBERTa-LoRA: Phase 1 FedIT (factor averaging), then Fed-BCD on the global adapter, vs. fair-FL baselines.
--task celeba: CelebA-LoRA instead (CLIP ViT-B/32 + LoRA on q/v, Attractive, s = female), on the 100 clients and the
train / fairness / selection / test splits of the frozen-CLIP CelebA setting (make_clients_celeba).

Task: Bias in Bios nurse (Y=1) vs surgeon, S = gender (1 = female); HF train split partitioned over K clients with a Dirichlet(alpha)
per (s, y) cell (as in the self-report ablation); per client 80/10/10 train / fairness / selection, stratified by cell; test = HF test.
Methods (same names and log format as src/fedbcd/fed_acs.py, so src/report/fed_report.py can read results/fed_acs/<tag>/log.jsonl):
  fedavg            Phase 1 (FedIT, 20 rounds, 1 local epoch, AdamW 5e-4)
  fedbcd:eps        Fed-BCD from the FedAvg adapter, full participation; every quantity is a sum of per-client terms
                    (U_i with global-count coefficients on the fairness split, guard loss on a fixed per-client guard subset);
                    server Adam; checkpoints every --eval-every rounds certified by the full guard loss at the checkpoint (L_cert)
  fedhardt:c        group thresholds from the union fairness split (attribute at decision time)
  fairfed:beta      FairFed weights from |EOD_global - EOD_i| of the global model on the clients' fairness splits
  fairfedrw:beta    + Kamiran-Calders local reweighing
  fade:lam          FADE-OptW with self-reports (client model, own fairness split, soft EOD)
  fadeorc:lam       FADE-OptW with oracle reports (client model on the union fairness split)
  locreg:lam        FedIT where each client adds lam * U_i^2 (soft EOD on a minibatch of its own fairness split, if both cells exist)
  Review W2/W3 (as in src/fedbcd/fed_acs.py):
  fedpen:lam        global-penalty fine-tuning from the FedAvg adapter, d = grad(L + lam U^2) from the same sums, no basin
  fedfb:alpha       FedFB (Zeng et al., EO, Alg. 3) from scratch: per-sample weights lam n/n11 (y=1,s=1), (n1/n - lam) n/n10 (y=1,s=0), 1 (y=0),
                    lam <- clip(lam + alpha sign(L11 - L10), 0, n1/n) every round, L1a = pooled mean CE of positives of group a (estimated on
                    a fixed subsample of <= 300 training positives per client and group)
  fedfair:eps:beta  FedFair (Chu et al. 2021) AGP Lagrangian from the FedAvg adapter, D_i = client i's local CE gap on the positives of its guard
                    subset (clients missing a group left out of the mean), server Adam; fedfairsgd:eps = plain step .05 (paper), beta .05
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..fedlora.aggregate import factor_avg
from ..fedlora.data import ROOT, dirichlet_cell_partition, load_task
from ..fedlora.fairness import metrics as fmetrics
from ..fedlora.fl import batches, fade_weights
from ..fedlora.model import Classifier, VitClassifier

DEV = "cuda"


def slim(m):
    """Keep the reported metrics only."""
    return {k: m[k] for k in ("acc", "EOD", "EOD_soft", "SPD", "FPD")}


# ---------------------------------------------------------------- data
def fetch(data, bi):
    """Model inputs of rows bi of a data dict, on the GPU: (token ids, attention mask) trimmed to the longest sequence
    for text, (uint8 pixels, None) for images. Image dicts hold a shared memmap "px" and optional "rows" (global row ids)."""
    if "px" in data:
        rows = bi if data.get("rows") is None else data["rows"][bi]
        return torch.from_numpy(np.asarray(data["px"][rows])).to(DEV, non_blocking=True), None
    x = data["input_ids"][bi].to(DEV); m = data["attention_mask"][bi].to(DEV).long(); L = int(m.sum(1).max())
    return x[:, :L], m[:, :L]


@torch.no_grad()
def predict(model, data, idx=None, bs=256, device=DEV):
    """P(y=1) for rows idx (all rows if None), as src.fl.predict but through fetch (text or images)."""
    model.eval()
    n = len(data["y"]) if idx is None else len(idx)
    probs = []
    for b in batches(n, bs):
        x, m = fetch(data, b if idx is None else idx[b])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x, m)
        probs.append(torch.softmax(logits.float(), -1)[:, 1].cpu())
    return torch.cat(probs).numpy()


def make_clients_celeba(seed, K=100, alpha=0.5, target="Attractive"):
    """CelebA-LoRA: the clients and splits of the frozen-CLIP CelebA setting (src.fed_acs.load_celeba + _split, same seed),
    on CLIP-preprocessed images (src/features/celeba_pixels.py). 60/10/10/20 train / fairness / selection / test per client."""
    from .fed_acs import load_celeba
    states, _, _, y, s, cid = load_celeba(seed, K=K, alpha=alpha, target=target)
    part = np.empty(len(y), dtype=np.int8)        # as fed_acs._split: 0 tr, 1 fd, 2 sel, 3 te
    for c in range(len(states)):
        rng = np.random.default_rng(1000 + 97 * seed + c)
        for a_ in (0, 1):
            for b_ in (0, 1):
                idx = rng.permutation(np.flatnonzero((cid == c) & (s == a_) & (y == b_)))
                n = len(idx); k = np.cumsum([0, int(round(.6 * n)), int(round(.1 * n)), int(round(.1 * n))])
                part[idx[k[0]:k[1]]] = 0; part[idx[k[1]:k[2]]] = 1; part[idx[k[2]:k[3]]] = 2; part[idx[k[3]:]] = 3
    px = np.memmap(ROOT / "data" / "celeba_px224.u8", dtype=np.uint8, mode="r", shape=(len(y), 3, 224, 224))
    te = np.flatnonzero(part == 3)
    d = {"train": {"px": px, "rows": None, "y": torch.tensor(y), "s": torch.tensor(s)},
         "test": {"px": px, "rows": te, "y": torch.tensor(y[te]), "s": torch.tensor(s[te])}}
    clients = [{nm: np.flatnonzero((cid == c) & (part == k_)) for k_, nm in enumerate(("tr", "fd", "sel"))} for c in range(len(states))]
    return d, clients


def make_clients(seed, alpha, K):
    """Dirichlet partition of Bios nurse/surgeon into K clients, each with train and fairness parts."""
    d = load_task("nurse_surgeon")
    tr = d["train"]
    y, s = tr["y"].numpy(), tr["s"].numpy()
    parts = dirichlet_cell_partition(y, s, K, alpha, seed=seed, min_size=200)
    rng = np.random.default_rng(1000 + seed)
    clients = []
    for p in parts:
        sp = {"tr": [], "fd": [], "sel": []}
        for a in (0, 1):
            for b in (0, 1):
                idx = rng.permutation(p[(s[p] == a) & (y[p] == b)])
                n = len(idx); k1, k2 = int(round(.1 * n)), int(round(.1 * n))
                sp["fd"] += idx[:k1].tolist(); sp["sel"] += idx[k1:k1 + k2].tolist(); sp["tr"] += idx[k1 + k2:].tolist()
        clients.append({k: np.array(sorted(v), dtype=np.int64) for k, v in sp.items()})
    return d, clients


def ev(model, data, idx=None):
    """Metrics and probabilities of the model on a (subset of a) split."""
    p = predict(model, data, idx, device=DEV)
    yy = data["y"].numpy() if idx is None else data["y"][idx].numpy()
    ss = data["s"].numpy() if idx is None else data["s"][idx].numpy()
    return fmetrics(p, yy, ss), p


def local_eod(model, data, idx, soft=True):
    """Soft (or hard) EOD of the model on a client's split, None if undefined."""
    if idx is not None and len(idx) == 0: return None   # client without a fairness split (possible on CelebA-LoRA, 100 clients)
    m, _ = ev(model, data, idx)
    v = m["EOD_soft" if soft else "EOD"]
    return None if (v is None or (isinstance(v, float) and math.isnan(v))) else v


# ---------------------------------------------------------------- phase 1 / baselines
def reweigh(y, s):
    """Kamiran-Calders reweighing weights for (s, y) cells."""
    w = np.ones(len(y))
    for a in (0, 1):
        for b in (0, 1):
            c = (s == a) & (y == b)
            if c.any():
                w[c] = (s == a).mean() * (y == b).mean() / c.mean()
    return torch.tensor(w, dtype=torch.float32)


def local_train(model, data, c, a, rng, sw=None, lam=0.0):
    """One client's local epochs (optionally reweighed or with a local fairness penalty)."""
    model.set_trainable(True); model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    idx = c["tr"]; y = data["y"]
    fy, fs = data["y"][c["fd"]].numpy(), data["s"][c["fd"]].numpy()
    f11, f01 = c["fd"][(fs == 1) & (fy == 1)], c["fd"][(fs == 0) & (fy == 1)]
    pen = lam > 0 and len(f11) > 0 and len(f01) > 0
    for _ in range(a.local_epochs):
        for b in batches(len(idx), a.bs, rng):
            bi = idx[b]
            x, m = fetch(data, bi)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x, m)
            ce = F.cross_entropy(logits.float(), y[bi].to(DEV), reduction="none")
            loss = (sw[b].to(DEV) * ce).mean() if sw is not None else ce.mean()
            if pen:   # local soft EOD on a minibatch of the client's own fairness split
                g1 = rng.choice(f11, min(16, len(f11)), replace=False); g0 = rng.choice(f01, min(16, len(f01)), replace=False)
                gi = np.concatenate([g1, g0]); xg, mg = fetch(data, gi)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pg = torch.softmax(model(xg, mg).float(), -1)[:, 1]
                loss = loss + lam * (pg[:len(g1)].mean() - pg[len(g1):].mean()) ** 2
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()


def fl_train(model, data, clients, union_fd, a, mode="fedavg", par=0.0, tag="", cb=None):
    """Federated LoRA training with a given aggregation mode (FedAvg, FairFed, FADE, ...)."""
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    gen = torch.Generator().manual_seed(10_000 + a.seed)
    for m in model.loras.values():
        m.reset(gen)
    with torch.no_grad():   # deterministic head init per seed
        torch.manual_seed(a.seed); model.head.reset_parameters()
    gstate = model.adapter_state()
    nk = np.array([len(c["tr"]) for c in clients], dtype=np.float64); w0 = nk / nk.sum(); omega = w0.copy()
    sws = [reweigh(data["y"][c["tr"]].numpy(), data["s"][c["tr"]].numpy()) for c in clients] if mode == "fairfedrw" else None
    if mode == "fedfb":
        Yn, Sn = data["y"].numpy(), data["s"].numpy()
        n_ = float(sum(len(c["tr"]) for c in clients))
        n11 = float(sum(int(((Yn[c["tr"]] == 1) & (Sn[c["tr"]] == 1)).sum()) for c in clients))
        n10 = float(sum(int(((Yn[c["tr"]] == 1) & (Sn[c["tr"]] == 0)).sum()) for c in clients))
        n1 = n11 + n10; lam_fb = n11 / n_
        rs = np.random.default_rng(500 + a.seed)
        sub = {g: np.concatenate([rs.permutation(c["tr"][(Yn[c["tr"]] == 1) & (Sn[c["tr"]] == g)])[:300] for c in clients]) for g in (0, 1)}
    for r in range(a.rounds):
        t0 = time.time(); w = w0
        if mode == "fedfb":
            model.load_adapter_state(gstate)
            Lg = {g: float(-np.log(np.clip(predict(model, data, sub[g], device=DEV), 1e-7, 1)).mean()) for g in (0, 1)}
            mu = Lg[1] - Lg[0]
            if r > 0 and mu != 0:
                lam_fb = float(np.clip(lam_fb + par * np.sign(mu), 0.0, n1 / n_))
            sws = []
            for c in clients:
                yc, sc = Yn[c["tr"]], Sn[c["tr"]]; sw_ = np.ones(len(yc), dtype=np.float32)
                sw_[(yc == 1) & (sc == 1)] = lam_fb * n_ / max(n11, 1); sw_[(yc == 1) & (sc == 0)] = (n1 / n_ - lam_fb) * n_ / max(n10, 1)
                sws.append(torch.tensor(sw_))
        if mode in ("fairfed", "fairfedrw"):
            model.load_adapter_state(gstate)
            Fg = local_eod(model, data, union_fd, soft=False)
            Fl = [local_eod(model, data, c["fd"], soft=False) for c in clients]
            Dl = np.array([abs(Fg - v) if v is not None else np.nan for v in Fl])
            Dl = np.where(np.isnan(Dl), np.nanmean(Dl), Dl)
            omega = np.clip(omega - par * (Dl - Dl.mean()), 0, None); omega = omega / omega.sum(); w = omega
        states, reports = [], []
        for k, c in enumerate(clients):
            model.load_adapter_state(gstate)
            local_train(model, data, c, a, rng, sw=sws[k] if sws else None, lam=par if mode == "locreg" else 0.0)
            states.append({k_: v.clone() for k_, v in model.adapter_state().items()})
            if mode in ("fade", "fadeorc"):
                reports.append(local_eod(model, data, c["fd"] if mode == "fade" else union_fd, soft=True))
        if mode in ("fade", "fadeorc"):
            w = fade_weights([np.nan if v is None else v for v in reports], w0, par)
        gstate = factor_avg(states, w)
        if cb is not None: model.load_adapter_state(gstate); cb(r + 1)
        print(f"[{tag}] {mode}:{par:g} round {r} ({time.time()-t0:.0f}s)" + (f" lam {lam_fb:.4f} mu {mu:+.4f}" if mode == "fedfb" else ""), flush=True)
    model.load_adapter_state(gstate)
    return gstate


# ---------------------------------------------------------------- Fed-BCD
def fedbcd(model, data, clients, gstate, eps, a, union_sel, test, log, variant, pen=None, mode="switch", beta=0.05):
    """Fed-BCD on Bios-LoRA: debias the trained adapters inside the certified basin (switching or penalty rule)."""
    model.load_adapter_state(gstate); model.set_trainable(True); model.eval()
    params = [p for p in model.parameters() if p.requires_grad]
    Y, S = data["y"], data["s"]
    rng = np.random.default_rng(77 + a.seed)
    guards = [np.sort(rng.choice(c["tr"], min(a.n_guard, len(c["tr"])), replace=False)) for c in clients]
    N11 = sum(int(((S[c["fd"]] == 1) & (Y[c["fd"]] == 1)).sum()) for c in clients)
    N01 = sum(int(((S[c["fd"]] == 0) & (Y[c["fd"]] == 1)).sum()) for c in clients)
    NG = sum(len(g) for g in guards)
    dcells = []   # FedFair: positives of each group in the client's guard subset; clients missing a group are left out
    for g in guards:
        p1, p0 = g[((Y[g] == 1) & (S[g] == 1)).numpy()], g[((Y[g] == 1) & (S[g] == 0)).numpy()]
        dcells.append((p1, p0) if len(p1) and len(p0) else None)
    NDEF = max(1, sum(x is not None for x in dcells))
    fcells = []   # review 2 (penloc): positives of each group in the client's FAIRNESS split, for the averaged local soft gap
    for c in clients:
        f = c["fd"]; p1, p0 = f[((Y[f] == 1) & (S[f] == 1)).numpy()], f[((Y[f] == 1) & (S[f] == 0)).numpy()]
        fcells.append((p1, p0) if len(p1) and len(p0) else None)
    NF = max(1, sum(x is not None for x in fcells))

    def accum(kind, need_grad=True):
        """Sum over clients of the client terms (U_i or guard-loss share); grads accumulated in p.grad."""
        for p in params: p.grad = None
        tot = 0.0
        for k, c in enumerate(clients):
            if kind == "U":
                yi, si = Y[c["fd"]], S[c["fd"]]
                keep = c["fd"][(yi == 1).numpy()]; coef = torch.where(S[keep] == 1, 1.0 / N11, -1.0 / N01)
                idx = keep
            elif kind == "Uloc":
                if fcells[k] is None: continue
                p1, p0 = fcells[k]; idx = np.concatenate([p1, p0])
                coef = torch.cat([torch.full((len(p1),), 1.0 / (NF * len(p1))), torch.full((len(p0),), -1.0 / (NF * len(p0)))])
            elif kind == "D":
                if dcells[k] is None: continue
                p1, p0 = dcells[k]; idx = np.concatenate([p1, p0])
                coef = torch.cat([torch.full((len(p1),), 1.0 / (NDEF * len(p1))), torch.full((len(p0),), -1.0 / (NDEF * len(p0)))])
            else:
                idx = guards[k]; coef = None
            for b in batches(len(idx), a.bs2):
                bi = idx[b]; x, m = fetch(data, bi)
                with torch.set_grad_enabled(need_grad), torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(x, m).float()
                if kind in ("U", "Uloc"):
                    v = (torch.softmax(logits, -1)[:, 1] * coef[b].to(DEV)).sum()
                elif kind == "D":
                    v = (F.cross_entropy(logits, Y[bi].to(DEV), reduction="none") * coef[b].to(DEV)).sum()
                else:
                    v = F.cross_entropy(logits, Y[bi].to(DEV), reduction="sum") / NG
                if need_grad: v.backward()
                tot += float(v)
        return tot, ([p.grad.detach().clone() for p in params] if need_grad else None)

    U_prev, _ = accum("U", need_grad=False)
    L_star, _ = accum("L", need_grad=False)
    opt = torch.optim.Adam(params, lr=a.lr2) if mode != "fedfairsgd" else torch.optim.SGD(params, lr=0.05)
    recs, n_restore = [], 0; la = lb = 0.0
    for t in range(1, a.rounds2 + 1):
        U, gU = accum("U")
        L, gL = accum("L")
        if mode in ("fedfair", "fedfairsgd"):
            D, gD = accum("D"); g_ = 0.001
            d = [gl + (la - lb) * gd for gl, gd in zip(gL, gD)]
            la, lb = max((1 - g_ * beta) * la + beta * D - beta * eps, 0.0), max((1 - g_ * beta) * lb - beta * D - beta * eps, 0.0)
        elif pen is not None and mode == "penloc":
            Ul, gUl = accum("Uloc"); d = [gl + 2 * pen * Ul * gu for gl, gu in zip(gL, gUl)]
        elif pen is not None:
            d = [gl + 2 * pen * U * gu for gl, gu in zip(gL, gU)]
        elif L > (1 + eps) * L_star:
            d = gL; n_restore += 1
        else:
            d = [2 * U_prev * g for g in gU]
        U_prev = U
        for p, g in zip(params, d): p.grad = g
        opt.step(); opt.zero_grad(set_to_none=True)
        if t % a.eval_every == 0 or t == a.rounds2:
            with torch.no_grad():
                L_cert, _ = accum("L", need_grad=False); U_cert, _ = accum("U", need_grad=False)
            msel, _ = ev(model, data, union_sel); mte, _ = ev(model, test)
            recs.append({"method": variant, "round": t, "n_restore": n_restore, "U_fd": U, "L": L, "L_cert": L_cert,
                         "U_cert": U_cert, "L_star": L_star, "lam": la - lb, "sel": slim(msel), "test": slim(mte)})
            print(f"[{a.tag}] {variant} r{t} L/L*={L_cert/L_star-1:+.3f} U={U_cert:+.3f} sel EOD {msel['EOD']:+.3f} "
                  f"test acc {mte['acc']:.4f} EOD {mte['EOD']:+.3f}", flush=True)
    with open(log, "a") as fh:
        for r_ in recs: fh.write(json.dumps(r_) + "\n")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="bios", choices=["bios", "celeba"], help="celeba = CelebA-LoRA (CLIP ViT-B/32, clients of the frozen setting)")
    ap.add_argument("--target", default="Attractive", help="celeba only: CelebA attribute to predict (s = female)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--alpha", type=float, default=0.3)
    ap.add_argument("--clients", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--local-epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--rounds2", type=int, default=150)
    ap.add_argument("--lr2", type=float, default=3e-4)
    ap.add_argument("--bs2", type=int, default=128)
    ap.add_argument("--n-guard", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--methods", default="fedbcd:0.03,fedbcd:0.1,fedbcd:0.3,fedhardt:0.005,fedhardt:0.01,fedhardt:0.02,fedhardt:0.05,"
                                         "fairfed:0.1,fairfed:1,fairfedrw:1,fade:0.1,fadeorc:0.1,locreg:1,locreg:10,locreg:100")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--save-theta-at", type=int, default=0, help="review 7: baselines save the adapter at this round -> adapter_start.pt")
    ap.add_argument("--ckpt-every", type=int, default=0, help="baselines: also log sel/test metrics every k rounds (review 2, W4)")
    a = ap.parse_args()
    a.tag = a.tag or f"lora_{a.task}_s{a.seed}"
    out = ROOT / "results" / "fed_acs" / a.tag; out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))
    log = out / "log.jsonl"
    done = {json.loads(l)["method"] for l in open(log)} if log.exists() else set()
    t0 = time.time()
    data, clients = make_clients(a.seed, a.alpha, a.clients) if a.task == "bios" else make_clients_celeba(a.seed, target=a.target)
    tr, test = data["train"], data["test"]
    union_fd = np.sort(np.concatenate([c["fd"] for c in clients])); union_sel = np.sort(np.concatenate([c["sel"] for c in clients]))
    miss = sum(int(((tr["s"][c["fd"]] == 0) & (tr["y"][c["fd"]] == 1)).sum()) < 5 for c in clients)
    print(f"[{a.tag}] {len(clients)} clients, train {sum(len(c['tr']) for c in clients)}; clients with <5 s=0 positives in fd: {miss}", flush=True)
    model = (Classifier(r=8, alpha=16.0) if a.task == "bios" else VitClassifier(r=8, alpha=16.0)).to(DEV)

    def write(method, extra=None):
        msel, _ = ev(model, tr, union_sel); mte, _ = ev(model, test)
        with open(log, "a") as fh:
            fh.write(json.dumps({"method": method, "round": -1, "sel": slim(msel), "test": slim(mte), **(extra or {})}) + "\n")
        print(f"[{a.tag}] {method}: test acc {mte['acc']:.4f} EOD {mte['EOD']:+.3f}  ({(time.time()-t0)/60:.1f} min)", flush=True)

    ck = out / "adapter_fedavg.pt"
    if ck.exists():
        gstate = torch.load(ck, weights_only=True)
    else:
        gstate = fl_train(model, tr, clients, union_fd, a, "fedavg", 0.0, a.tag); torch.save(gstate, ck)
    model.load_adapter_state(gstate)
    if "fedavg" not in done:
        write("fedavg")
    _, p_fd = ev(model, tr, union_fd); _, p_sel = ev(model, tr, union_sel); _, p_te = ev(model, test)
    for meth in a.methods.split(","):
        if meth in done: continue
        base, par = meth.split(":")[0], float(meth.split(":")[1])
        t1 = time.time()
        if base in ("fedbcd", "fedpen", "fedpenloc", "fedfair", "fedfairsgd"):
            parts = meth.split(":")
            kw = {"fedbcd": {}, "fedpen": {"pen": par}, "fedpenloc": {"pen": par, "mode": "penloc"}, "fedfair": {"mode": "fedfair", "beta": float(parts[2]) if len(parts) > 2 else 0.05},
                  "fedfairsgd": {"mode": "fedfairsgd"}}[base]
            fedbcd(model, tr, clients, gstate, 0.0 if base in ("fedpen", "fedpenloc") else par, a, union_sel, test, log, meth, **kw)
            print(f"[{a.tag}] {meth} done ({(time.time()-t1)/60:.1f} min)", flush=True)
        elif base == "fedhardt":
            from .acs_baselines import hardt
            g = lambda d_, i: (d_["y"][i].numpy() if i is not None else d_["y"].numpy(), d_["s"][i].numpy() if i is not None else d_["s"].numpy())
            yf, sf = g(tr, union_fd); ys, ss = g(tr, union_sel); yt, st = g(test, None)
            (_, mte), = hardt(p_fd, yf, sf, p_te, yt, st, [par]); (_, msel), = hardt(p_fd, yf, sf, p_sel, ys, ss, [par])
            with open(log, "a") as fh:
                fh.write(json.dumps({"method": meth, "round": -1, "sel": msel, "test": mte}) + "\n")
        else:
            def cb(r_, meth=meth):
                if a.save_theta_at and r_ == a.save_theta_at: torch.save(model.adapter_state(), out / "adapter_start.pt")
                if a.ckpt_every and r_ % a.ckpt_every == 0:
                    msel, _ = ev(model, tr, union_sel); mte, _ = ev(model, test)
                    with open(log, "a") as fh:
                        fh.write(json.dumps({"method": meth, "round": r_, "sel": slim(msel), "test": slim(mte)}) + "\n")
            fl_train(model, tr, clients, union_fd, a, base, par, a.tag, cb=cb)
            write(meth)
            model.load_adapter_state(gstate)
    print(f"[{a.tag}] done ({(time.time()-t0)/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
