"""Centralised pilot: fairness from flat minima.

Phase 1: train the task loss (ERM or SAM) to near convergence -> theta*, L*.
Phase 2 (from the same theta*, paired comparison), K steps each:
  erm_cont        : keep training the task loss (control for extra steps)
  fair_free       : minimise EOD_soft^2 only, no loss constraint (expect loss spikes)
  fair_proj       : minimise EOD_soft^2 inside the basin: drop the component of the fairness
                    gradient that would raise the task loss (PCGrad-style projection) and take a
                    pure task step whenever the running train loss exceeds (1 + eps) * L*
  fair_proj_train : same, but fairness batches drawn from the TRAINING set (no extra holdout)
Joint baseline (--joint LAM): task loss + LAM * EOD_soft^2 from step 0, same total steps.

Fairness batches: 32 female nurses + 32 male nurses (EOD only involves Y=1), from a
cell-stratified 15% 'fair-dev' split of the training pool. Gradient of EOD^2 is estimated as
2 * ema(EOD) * grad EOD_batch (ema initialised with the exact fair-dev value).
Sharpness of theta*: top Hessian eigenvalue of the train loss (power iteration, trainable params).

Output: results/basin_<tag>/log.jsonl (one line per evaluation) + summary.json.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from ..fedlora.data import ROOT, load_task
from ..fedlora.fairness import metrics
from ..fedlora.fl import predict
from ..fedlora.model import Classifier

KEYS = ["acc", "EOD", "EOD_soft", "FPD", "FPD_soft", "SPD"]


def strat_split(y, s, frac, seed):
    """Split indices stratified on (s, y) into a training part and a held-out part of fraction frac."""
    rng = np.random.default_rng(seed + 4242)
    tr, ho = [], []
    for a in (0, 1):
        for b in (0, 1):
            idx = rng.permutation(np.flatnonzero((s == a) & (y == b)))
            n = int(round(frac * len(idx)))
            ho.append(idx[:n]); tr.append(idx[n:])
    return np.sort(np.concatenate(tr)), np.sort(np.concatenate(ho))


class Runner:
    """Pilot experiment: Phase-1 LoRA fine-tuning on Bios nurse/surgeon, then Phase-2 debiasing inside the loss basin."""
    def __init__(self, args):
        self.a = args
        self.dev = "cuda"
        d = load_task()
        self.tr_data, self.val, self.test = d["train"], d["val"], d["test"]
        y, s = self.tr_data["y"].numpy(), self.tr_data["s"].numpy()
        self.tr_idx, self.fd_idx = strat_split(y, s, args.fair_frac, args.seed)
        self.rng = np.random.default_rng(args.seed)
        mon = self.rng.choice(self.tr_idx, 2048, replace=False)
        self.mon_idx = np.sort(mon)
        self.y, self.s = y, s

    # ---------------- model -----------------
    def fresh_model(self):
        """RoBERTa-LoRA classifier with seed-determined LoRA and head initialization."""
        torch.manual_seed(self.a.seed)
        m = Classifier(r=self.a.r).to(self.dev)
        gen = torch.Generator().manual_seed(10_000 + self.a.seed)
        for l in m.loras.values():
            l.reset(gen)
        m.set_trainable(True)
        return m

    def params(self, m):
        """Trainable parameters of the model."""
        return [p for p in m.parameters() if p.requires_grad]

    def fwd(self, m, data, idx):
        """Logits on a subset of a tokenized split (bf16 autocast, sequence trimmed to the longest example)."""
        x = data["input_ids"][idx].to(self.dev)
        am = data["attention_mask"][idx].to(self.dev).long()
        L = int(am.sum(1).max())
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return m(x[:, :L], am[:, :L]).float()

    def task_loss(self, m, idx):
        """Cross-entropy on a training minibatch."""
        return F.cross_entropy(self.fwd(m, self.tr_data, idx), self.tr_data["y"][idx].to(self.dev))

    def fair_batch(self, pool):
        """Sample k female and k male positives from a pool (the cells of the EOD gap)."""
        f1 = pool[(self.s[pool] == 1) & (self.y[pool] == 1)]
        m1 = pool[(self.s[pool] == 0) & (self.y[pool] == 1)]
        k = self.a.fair_bs
        return (self.rng.choice(f1, k, replace=len(f1) < k), self.rng.choice(m1, k, replace=len(m1) < k))

    def eod_batch(self, m, fb):
        """Soft EOD estimated on one fairness minibatch."""
        i1, i0 = fb
        p = torch.softmax(self.fwd(m, self.tr_data, np.concatenate([i1, i0])), -1)[:, 1]
        return p[:len(i1)].mean() - p[len(i1):].mean()

    # ---------------- eval -----------------
    @torch.no_grad()
    def evaluate(self, m):
        """Accuracy and gaps on validation, test and the fairness development split."""
        out = {}
        for name, data, idx in [("val", self.val, None), ("test", self.test, None),
                                ("fairdev", self.tr_data, self.fd_idx)]:
            p = predict(m, data, idx)
            yy = data["y"].numpy() if idx is None else self.y[idx]
            ss = data["s"].numpy() if idx is None else self.s[idx]
            mt = metrics(p, yy, ss)
            out[name] = {k: mt[k] for k in KEYS}
        p = predict(m, self.tr_data, self.mon_idx)
        yy = self.y[self.mon_idx]
        out["train_loss"] = float(-np.mean(np.log(np.clip(np.where(yy == 1, p, 1 - p), 1e-12, 1))))
        mt = metrics(p, yy, self.s[self.mon_idx])
        out["train"] = {k: mt[k] for k in KEYS}
        m.train()
        return out

    def log(self, rec):
        """Append a record to the run log."""
        with open(self.out / "log.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")

    # ---------------- sharpness -----------------
    def top_eig(self, m, n=1024, bs=32, iters=None):
        """Largest Hessian eigenvalue of the training loss by power iteration on a subsample."""
        iters = iters or self.a.eig_iters
        m.eval()
        ps = self.params(m)
        idx = np.sort(self.rng.choice(self.tr_idx, n, replace=False))
        v = [torch.randn_like(p) for p in ps]
        nrm = torch.sqrt(sum((x * x).sum() for x in v)); v = [x / nrm for x in v]
        lam = 0.0
        for _ in range(iters):
            hv = [torch.zeros_like(p) for p in ps]
            for i in range(0, n, bs):
                b = idx[i:i + bs]
                x = self.tr_data["input_ids"][b].to(self.dev)
                am = self.tr_data["attention_mask"][b].to(self.dev).long()
                L = int(am.sum(1).max())
                with sdpa_kernel(SDPBackend.MATH):  # efficient kernel has no double backward
                    loss = F.cross_entropy(m(x[:, :L], am[:, :L]).float(), self.tr_data["y"][b].to(self.dev))
                    g = torch.autograd.grad(loss, ps, create_graph=True)
                    h = torch.autograd.grad(sum((gi * vi).sum() for gi, vi in zip(g, v)), ps)
                for a_, h_ in zip(hv, h):
                    a_.add_(h_, alpha=len(b) / n)
            lam = float(sum((a_ * b_).sum() for a_, b_ in zip(hv, v)))
            nrm = torch.sqrt(sum((x * x).sum() for x in hv))
            v = [x / nrm for x in hv]
        m.train()
        return lam

    # ---------------- training loops -----------------
    def phase1(self, m, opt_name):
        """Phase 1: plain fine-tuning (AdamW or SAM) to a trained model theta*."""
        a = self.a
        ps = self.params(m)
        opt = torch.optim.AdamW(ps, lr=a.lr, weight_decay=0.0)
        m.train()
        losses, step = [], 0
        for ep in range(a.epochs):
            for b in np.array_split(self.rng.permutation(self.tr_idx), len(self.tr_idx) // a.bs):
                if opt_name == "sam":
                    loss = self.task_loss(m, b)
                    g = torch.autograd.grad(loss, ps)
                    gn = torch.sqrt(sum((x * x).sum() for x in g)) + 1e-12
                    eps = [a.rho * x / gn for x in g]
                    with torch.no_grad():
                        for p, e in zip(ps, eps): p.add_(e)
                    loss2 = self.task_loss(m, b)
                    g2 = torch.autograd.grad(loss2, ps)
                    with torch.no_grad():
                        for p, e in zip(ps, eps): p.sub_(e)
                    for p, gg in zip(ps, g2): p.grad = gg
                else:
                    loss = self.task_loss(m, b)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                opt.step(); opt.zero_grad(set_to_none=True)
                losses.append(float(loss)); step += 1
            ev = self.evaluate(m)
            self.log({"phase": "p1", "variant": opt_name, "step": step, "epoch": ep, **ev})
            print(f"[p1 {opt_name}] ep {ep} loss {np.mean(losses[-200:]):.4f} val acc {ev['val']['acc']:.4f} "
                  f"EOD {ev['val']['EOD']:+.3f} test EOD {ev['test']['EOD']:+.3f}", flush=True)
        return float(np.mean(losses[-200:])), step

    def phase2(self, m, variant, L_star, step0):
        """Phase 2: one debiasing variant constrained to the basin L <= (1 + eps) L*."""
        a = self.a
        # variant may carry its own slack, e.g. "fair_proj:0.25"
        eps = float(variant.split(":")[1]) if ":" in variant else a.eps
        base = variant.split(":")[0]
        ps = self.params(m)
        opt = torch.optim.AdamW(ps, lr=a.lr2, weight_decay=0.0)
        m.train()
        pool = self.tr_idx if base == "fair_proj_train" else self.fd_idx
        # exact EOD_soft on the fairness pool to initialise the running estimate
        with torch.no_grad():
            p = predict(m, self.tr_data, pool)
        mt = metrics(p, self.y[pool], self.s[pool]); ema = mt["EOD_soft"]; m.train()
        L_ema = L_star
        n_restore = n_proj = 0
        ev = self.evaluate(m)
        self.log({"phase": "p2", "variant": variant, "step": 0, **ev})
        perm = iter(())
        for k in range(1, a.k2 + 1):
            try:
                b = next(perm)
            except StopIteration:
                perm = iter(np.array_split(self.rng.permutation(self.tr_idx), len(self.tr_idx) // a.bs))
                b = next(perm)
            if base == "erm_cont":
                loss = self.task_loss(m, b)
                opt.zero_grad(set_to_none=True); loss.backward(); L_ema = 0.9 * L_ema + 0.1 * float(loss)
            else:
                e = self.eod_batch(m, self.fair_batch(pool))
                ema = 0.9 * ema + 0.1 * float(e)
                gU = torch.autograd.grad(2 * ema * e, ps)
                if base == "fair_free":
                    d = gU
                    with torch.no_grad():
                        L_ema = 0.9 * L_ema + 0.1 * float(self.task_loss(m, b))
                else:
                    loss = self.task_loss(m, b)
                    gL = torch.autograd.grad(loss, ps)
                    L_ema = 0.9 * L_ema + 0.1 * float(loss)
                    if L_ema > (1 + eps) * L_star:
                        d = gL; n_restore += 1
                    else:
                        dot = sum((u * l).sum() for u, l in zip(gU, gL))
                        if dot < 0:
                            c = dot / (sum((l * l).sum() for l in gL) + 1e-20)
                            d = [u - c * l for u, l in zip(gU, gL)]; n_proj += 1
                        else:
                            d = gU
                for p, g in zip(ps, d): p.grad = g.detach().clone()
            opt.step(); opt.zero_grad(set_to_none=True)
            if k % a.eval_every == 0:
                ev = self.evaluate(m)
                rec = {"phase": "p2", "variant": variant, "step": k, "ema_eod": ema, "L_ema": L_ema,
                       "L_star": L_star, "eps": eps, "n_restore": n_restore, "n_proj": n_proj, **ev}
                self.log(rec)
                print(f"[p2 {variant}] {k} trainL {ev['train_loss']:.4f} (L*={L_star:.4f}) "
                      f"val acc {ev['val']['acc']:.4f} EODs {ev['val']['EOD_soft']:+.3f} "
                      f"test EOD {ev['test']['EOD']:+.3f} restore {n_restore} proj {n_proj}", flush=True)

    def joint(self, m, lam, total_steps):
        """Baseline: joint training of loss + lam * EOD^2 from scratch."""
        a = self.a
        ps = self.params(m)
        opt = torch.optim.AdamW(ps, lr=a.lr, weight_decay=0.0)
        m.train()
        with torch.no_grad():
            p = predict(m, self.tr_data, self.fd_idx)
        ema = metrics(p, self.y[self.fd_idx], self.s[self.fd_idx])["EOD_soft"]; m.train()
        step = 0
        while step < total_steps:
            for b in np.array_split(self.rng.permutation(self.tr_idx), len(self.tr_idx) // a.bs):
                e = self.eod_batch(m, self.fair_batch(self.fd_idx))
                ema = 0.9 * ema + 0.1 * float(e)
                loss = self.task_loss(m, b) + lam * 2 * ema * e
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
                step += 1
                if step % a.joint_eval == 0 or step == total_steps:
                    ev = self.evaluate(m)
                    self.log({"phase": "joint", "variant": f"joint_{lam:g}", "step": step, **ev})
                    print(f"[joint {lam:g}] {step} val acc {ev['val']['acc']:.4f} EODs {ev['val']['EOD_soft']:+.3f} "
                          f"test EOD {ev['test']['EOD']:+.3f}", flush=True)
                if step >= total_steps:
                    break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--p1", choices=["erm", "sam"], default="erm")
    ap.add_argument("--joint", type=float, default=None, help="run joint baseline with this lambda instead")
    ap.add_argument("--variants", default="erm_cont,fair_free,fair_proj:0.1,fair_proj:0.25,fair_proj:0.5,fair_proj_train:0.25")
    ap.add_argument("--r", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--lr2", type=float, default=1e-4)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--fair-bs", type=int, default=32)
    ap.add_argument("--fair-frac", type=float, default=0.15)
    ap.add_argument("--rho", type=float, default=0.05)
    ap.add_argument("--k2", type=int, default=600)
    ap.add_argument("--eps", type=float, default=0.25, help="relative loss slack: stay below (1+eps) L*")
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--joint-eval", type=int, default=400)
    ap.add_argument("--no-sharpness", action="store_true")
    ap.add_argument("--eig-iters", type=int, default=12)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()

    tag = a.tag or (f"joint{a.joint:g}_s{a.seed}" if a.joint is not None else f"{a.p1}_s{a.seed}")
    R = Runner(a)
    R.out = ROOT / "results" / f"basin_{tag}"
    R.out.mkdir(parents=True, exist_ok=True)
    (R.out / "log.jsonl").unlink(missing_ok=True)
    (R.out / "args.json").write_text(json.dumps(vars(a), indent=1))
    t0 = time.time()
    summary = {"args": vars(a)}
    m = R.fresh_model()
    if a.joint is not None:
        steps = a.epochs * (len(R.tr_idx) // a.bs) + a.k2
        R.joint(m, a.joint, steps)
    else:
        L_star, step0 = R.phase1(m, a.p1)
        summary["L_star"] = L_star
        if not a.no_sharpness:
            summary["top_eig"] = R.top_eig(m)
            print(f"top Hessian eigenvalue {summary['top_eig']:.3f}", flush=True)
        ckpt = m.adapter_state()
        for v in a.variants.split(","):
            m.load_adapter_state(ckpt)
            R.phase2(m, v, L_star, step0)
    summary["minutes"] = (time.time() - t0) / 60
    (R.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("done", summary, flush=True)


if __name__ == "__main__":
    main()
