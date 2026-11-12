"""Multi-class Bias in Bios (28 professions) for the capacity experiment.

Fairness functional (soft, count-normalised, as in the binary case):
    gap_c = mean_{y=c, S=1} p_c(x) - mean_{y=c, S=0} p_c(x)        (per-profession soft TPR gap)
    U     = sqrt( mean_c gap_c^2 )                                 (soft GAP^RMS, De-Arteaga et al. 2019)
Reported hard metric "EOD" = GAP^RMS of hard TPR gaps (argmax), "maxgap" = max_c |hard gap_c|.
U >= 0, so the capacity probe sign is +1 and BCD minimises U^2.

Fairness split: per (class, gender) cell, min(fd_cap, 15%) of the training points; the rest trains.
Fairness batch: fair_k points per cell (with replacement); the per-class gap estimate is debiased
against the EMA of the exact gaps, so grad U^2 ~= sum_c (2/C) ema_c grad gap_c.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .capacity import Cap, flat
from ..fedlora.data import load_task
from ..fedlora.model import Classifier

C = 28


@torch.no_grad()
def predict_all(model, data, idx=None, bs=512, device="cuda"):
    """Class probabilities on a (subset of a) tokenized split."""
    model.eval()
    ids, am = data["input_ids"], data["attention_mask"]
    if idx is not None:
        ids, am = ids[idx], am[idx]
    out = []
    for i in range(0, len(ids), bs):
        x = ids[i:i + bs].to(device, non_blocking=True).long()
        m = am[i:i + bs].to(device, non_blocking=True).long()
        L = int(m.sum(1).max())
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(torch.softmax(model(x[:, :L], m[:, :L]).float(), -1).cpu())
    return torch.cat(out).numpy()


def gaps(P, y, s):
    """Per-class soft and hard TPR gaps (female - male); nan where a cell is empty."""
    yhat = P.argmax(1)
    soft, hard = np.full(C, np.nan), np.full(C, np.nan)
    for c in range(C):
        f, m = (y == c) & (s == 1), (y == c) & (s == 0)
        if f.any() and m.any():
            soft[c] = P[f, c].mean() - P[m, c].mean()
            hard[c] = (yhat[f] == c).mean() - (yhat[m] == c).mean()
    return soft, hard


def rms(v):
    """Root mean square, ignoring NaNs."""
    return float(np.sqrt(np.nanmean(v ** 2)))


class McCap(Cap):
    """Capacity experiment on 28-class Bios (root-mean-square of the per-profession gaps)."""
    def __init__(self, a):  # replaces Runner/Cap __init__ (different task + split)
        self.a = a
        self.dev = "cuda"
        d = load_task("bios28")
        self.tr_data, self.val, self.test = d["train"], d["val"], d["test"]
        y, s = self.tr_data["y"].numpy(), self.tr_data["s"].numpy()
        self.y, self.s = y, s
        rng = np.random.default_rng(a.seed + 4242)
        tr, fd = [], []
        for c in range(C):
            for g in (0, 1):
                idx = rng.permutation(np.flatnonzero((y == c) & (s == g)))
                n = min(a.fd_cap, int(round(a.fair_frac * len(idx))))
                fd.append(idx[:n]); tr.append(idx[n:])
        self.tr_idx, self.fd_idx = np.sort(np.concatenate(tr)), np.sort(np.concatenate(fd))
        self.cells = {(c, g): self.fd_idx[(y[self.fd_idx] == c) & (s[self.fd_idx] == g)]
                      for c in range(C) for g in (0, 1)}
        self.valid = np.array([len(self.cells[(c, 0)]) > 0 and len(self.cells[(c, 1)]) > 0 for c in range(C)])
        if getattr(a, "fd_source", "train") == "dev":
            self._fair_from_dev(a)
        self.rng = np.random.default_rng(a.seed)
        self.mon_idx = np.sort(self.rng.choice(self.tr_idx, 2048, replace=False))
        self.G = np.sort(np.random.default_rng(a.seed + 99).choice(self.tr_idx, a.n_guard, replace=False))

    def _fair_from_dev(self, a):
        """Fairness set = stratified half of the HF dev split (never seen by theta*); the other half becomes 'val'
        (used for selection). The dev points are appended to tr_data so that all fairness code paths are unchanged;
        tr_idx (hence G, mon_idx and L*) is identical to the run that produced theta*."""
        dv = self.val
        yv, sv = dv["y"].numpy(), dv["s"].numpy()
        rng = np.random.default_rng(a.seed + 777)
        fd, sel = [], []
        for c in range(C):
            for g in (0, 1):
                idx = rng.permutation(np.flatnonzero((yv == c) & (sv == g)))
                h = len(idx) // 2
                fd.append(idx[:h]); sel.append(idx[h:])
        fd, sel = np.sort(np.concatenate(fd)), np.sort(np.concatenate(sel))
        n0 = len(self.tr_data["y"])
        self.tr_data = {k: torch.cat([v, dv[k][fd]]) for k, v in self.tr_data.items()}
        self.val = {k: v[sel] for k, v in dv.items()}
        self.y, self.s = self.tr_data["y"].numpy(), self.tr_data["s"].numpy()
        self.fd_idx = np.arange(n0, n0 + len(fd))
        self.cells = {(c, g): self.fd_idx[(self.y[self.fd_idx] == c) & (self.s[self.fd_idx] == g)]
                      for c in range(C) for g in (0, 1)}
        self.valid = np.array([len(self.cells[(c, 0)]) > 0 and len(self.cells[(c, 1)]) > 0 for c in range(C)])

    def fresh_model(self):
        """28-class RoBERTa-LoRA classifier with seed-determined initialization."""
        torch.manual_seed(self.a.seed)
        m = Classifier(r=self.a.r, n_cls=C).to(self.dev)
        gen = torch.Generator().manual_seed(10_000 + self.a.seed)
        for l in m.loras.values():
            l.reset(gen)
        m.set_trainable(True)
        return m

    def fwd(self, m, data, idx):
        """Logits on a subset of a tokenized split (bf16 autocast)."""
        x = data["input_ids"][idx].to(self.dev).long()
        am = data["attention_mask"][idx].to(self.dev).long()
        L = int(am.sum(1).max())
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return m(x[:, :L], am[:, :L]).float()

    def _fwd32(self, m, idx):
        """Logits in float32 (needed for exact Hessian-vector products)."""
        x = self.tr_data["input_ids"][idx].to(self.dev).long()
        am = self.tr_data["attention_mask"][idx].to(self.dev).long()
        L = int(am.sum(1).max())
        return m(x[:, :L], am[:, :L]).float()

    @torch.no_grad()
    def loss_G(self, m):
        """Mean training loss on the guard set."""
        m.eval()
        tot = 0.0
        for b in self._batches(self.G, 256):
            tot += float(F.cross_entropy(self.fwd(m, self.tr_data, b), self.tr_data["y"][b].to(self.dev), reduction="sum"))
        return tot / len(self.G)

    # ---------- fairness functional ----------
    def fd_gaps(self, m):
        """Per-profession soft gaps on the fairness development split."""
        P = predict_all(m, self.tr_data, self.fd_idx)
        return gaps(P, self.y[self.fd_idx], self.s[self.fd_idx])[0]

    @torch.no_grad()
    def U_fd(self, m):
        """RMS of the per-profession gaps."""
        return rms(self.fd_gaps(m))

    def grad_U(self, m, ps):
        """Exact grad of U = sqrt(mean_c gap_c^2) on the fairness split (fp32, eval mode)."""
        gp = self.fd_gaps(m); U = rms(gp); nc = int(self.valid.sum())
        idx = self.fd_idx
        w = np.zeros(len(idx))
        for c in np.flatnonzero(self.valid):
            for g, sg in ((1, 1.0), (0, -1.0)):
                sel = (self.y[idx] == c) & (self.s[idx] == g)
                w[sel] = sg * gp[c] / (nc * U * sel.sum())
        m.eval()
        grads = [torch.zeros_like(p) for p in ps]
        for i in range(0, len(idx), 64):
            b, wb = idx[i:i + 64], torch.tensor(w[i:i + 64], device=self.dev, dtype=torch.float32)
            with sdpa_kernel(SDPBackend.MATH):
                pr = torch.softmax(self._fwd32(m, b), -1)
                pc = pr.gather(1, self.tr_data["y"][b].to(self.dev)[:, None])[:, 0]
                gg = torch.autograd.grad((wb * pc).sum(), ps)
            for a_, b_ in zip(grads, gg): a_.add_(b_)
        return flat(grads).detach()

    def fair_batch(self, pool=None):
        """k examples from every (profession, gender) cell with a defined gap."""
        k = self.a.fair_k
        return np.concatenate([self.rng.choice(self.cells[(c, g)], k, replace=True)
                               for c in np.flatnonzero(self.valid) for g in (1, 0)])

    def eod_batch(self, m, fb):
        """Vector of per-class soft-gap estimates (valid classes), differentiable."""
        p = torch.softmax(self.fwd(m, self.tr_data, fb), -1)
        pc = p.gather(1, self.tr_data["y"][fb].to(self.dev)[:, None])[:, 0]
        k = self.a.fair_k
        pc = pc.view(-1, 2, k).mean(2)            # (nc, [female, male])
        return pc[:, 0] - pc[:, 1]

    def fair_init(self, U_star):
        """Initial running estimate of the per-profession gaps."""
        m_ = self._cur_model
        return {"ema": torch.tensor(self.fd_gaps(m_)[self.valid], device=self.dev, dtype=torch.float32), "sgn": 1.0}

    def fair_obj(self, m, base, st):
        """Surrogate whose gradient is that of the mean squared gap (or of the RMS gap for 'cap')."""
        e = self.eod_batch(m, self.fair_batch())
        st["ema"] = 0.9 * st["ema"] + 0.1 * e.detach()
        nc = len(e)
        obj = (2.0 / nc) * (st["ema"] * e).sum()           # ~ grad of U^2 = mean gap^2
        if base == "cap":                                  # ~ grad of U = grad U^2 / (2U)
            obj = obj / (2 * torch.sqrt((st["ema"] ** 2).mean()) + 1e-8)
        return obj

    def run_variant(self, m, variant, L_star, U_star):
        """Run one Phase-2 variant (keeps a handle on the current model for fair_init)."""
        self._cur_model = m
        return super().run_variant(m, variant, L_star, U_star)

    # ---------- eval ----------
    @torch.no_grad()
    def evaluate(self, m):
        """Accuracy and per-profession gaps on validation, test and fairness splits."""
        out = {}
        for name, data, idx in [("val", self.val, None), ("test", self.test, None), ("fairdev", self.tr_data, self.fd_idx)]:
            P = predict_all(m, data, idx)
            yy = data["y"].numpy() if idx is None else self.y[idx]
            ss = data["s"].numpy() if idx is None else self.s[idx]
            soft, hard = gaps(P, yy, ss)
            out[name] = {"acc": float((P.argmax(1) == yy).mean()), "EOD": rms(hard), "EOD_soft": rms(soft),
                         "maxgap": float(np.nanmax(np.abs(hard)))}
            if name == "test":
                out[name]["gaps"] = np.round(hard, 4).tolist()
        P = predict_all(m, self.tr_data, self.mon_idx)
        yy = self.y[self.mon_idx]
        out["train_loss"] = float(-np.mean(np.log(np.clip(P[np.arange(len(yy)), yy], 1e-12, 1))))
        out["train"] = {"acc": float((P.argmax(1) == yy).mean())}
        m.train()
        return out
