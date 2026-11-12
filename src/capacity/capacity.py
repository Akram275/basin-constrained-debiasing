"""Experiment v2: fairness capacity of a basin + baselines (centralised).

Differences from src/capacity/basin.py (pilot):
  * Phase 1 ends with a linear LR decay to 0 over the last epoch (so theta* is close to a minimum).
  * Phase 2 runs in eval mode (no dropout) and the basin constraint is checked EXACTLY every
    `guard_every` steps on a fixed 'guard set' G of training points (the same set on which the
    Hessian is measured), so theory and constraint refer to the same function L_G. Slack is relative:
    L_G(theta) <= (1 + eps) * L_G(theta*).
  * Spectral measurements at theta* via Lanczos (full reorthogonalisation) with fp32 HVPs on G:
      - from a random start: extreme Ritz values (lambda_max, lambda_min)
      - from g = grad U (exact soft EOD on the fairness split): Gauss quadrature of g's spectral
        measure -> g^T (H + mu I)^{-1} g for any mu, g^T H g, mass of g on near-zero curvature.
  * Phase-2 variants (from the same theta*):
      erm_cont        task steps (control)
      bcd:eps         basin-constrained debiasing, objective U^2, restore steps when outside the basin
      cap:eps         capacity probe: objective sign(U*) * U (linear, may overshoot 0), same guard;
                      the achieved |Delta U| on the fairness split measures C_eps
      ll:lam          last-layer fairness fine-tuning (Mao et al. 2023): only the head, CE + lam * U^2
      dbar:eps        dynamic barrier (Gong et al. 2021), constrained form f = CE <= (1+eps) L*:
                      v = grad U^2 + l grad f, l = max(0, (alpha (f - c) - <grad U^2, grad f>) / |grad f|^2)
Output: results/cap_<tag>/log.jsonl, spectrum.json, summary.json
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .basin import Runner, KEYS
from ..fedlora.data import ROOT
from ..fedlora.fairness import metrics
from ..fedlora.fl import predict


def flat(ts):
    """Concatenate tensors into one flat vector."""
    return torch.cat([t.reshape(-1) for t in ts])


def unflat(v, like):
    """Split a flat vector into tensors shaped like `like`."""
    out, i = [], 0
    for p in like:
        n = p.numel(); out.append(v[i:i + n].view_as(p)); i += n
    return out


class Cap(Runner):
    """Capacity experiment on Bios-LoRA: guard set, gap gradient, Lanczos spectrum and Phase-2 variants."""
    def __init__(self, a):
        super().__init__(a)
        g = np.random.default_rng(a.seed + 99)
        self.G = np.sort(g.choice(self.tr_idx, a.n_guard, replace=False))

    # ---------- deterministic quantities in eval mode ----------
    def _batches(self, idx, bs):
        """Consecutive minibatches of an index array."""
        for i in range(0, len(idx), bs):
            yield idx[i:i + bs]

    def _fwd32(self, m, idx):
        """Logits in float32 (needed for exact Hessian-vector products)."""
        x = self.tr_data["input_ids"][idx].to(self.dev)
        am = self.tr_data["attention_mask"][idx].to(self.dev).long()
        L = int(am.sum(1).max())
        return m(x[:, :L], am[:, :L]).float()

    @torch.no_grad()
    def loss_G(self, m):
        """Mean training loss on the guard set."""
        m.eval()
        tot = 0.0
        for b in self._batches(self.G, 256):
            x = self.tr_data["input_ids"][b].to(self.dev); am = self.tr_data["attention_mask"][b].to(self.dev).long()
            L = int(am.sum(1).max())
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lo = m(x[:, :L], am[:, :L]).float()
            tot += float(F.cross_entropy(lo, self.tr_data["y"][b].to(self.dev), reduction="sum"))
        return tot / len(self.G)

    @torch.no_grad()
    def U_fd(self, m):
        # soft EOD only needs the nurses (Y=1) of the fairness split
        """Soft EOD on the fairness development split."""
        m.eval()
        idx = self.fd_idx[self.y[self.fd_idx] == 1]
        p = predict(m, self.tr_data, idx)
        s = self.s[idx]
        return float(p[s == 1].mean() - p[s == 0].mean())

    def grad_U(self, m, ps):
        """Exact gradient of soft EOD on the fairness split (fp32, eval mode)."""
        m.eval()
        f1 = self.fd_idx[(self.s[self.fd_idx] == 1) & (self.y[self.fd_idx] == 1)]
        m1 = self.fd_idx[(self.s[self.fd_idx] == 0) & (self.y[self.fd_idx] == 1)]
        g = [torch.zeros_like(p) for p in ps]
        for grp, c in ((f1, 1.0 / len(f1)), (m1, -1.0 / len(m1))):
            for b in self._batches(grp, 64):
                with sdpa_kernel(SDPBackend.MATH):
                    pr = torch.softmax(self._fwd32(m, b), -1)[:, 1]
                    gg = torch.autograd.grad(c * pr.sum(), ps)
                for a_, b_ in zip(g, gg): a_.add_(b_)
        return flat(g).detach()

    def hvp(self, m, ps, v):
        """Hessian-vector product of the guard loss."""
        m.eval()
        vs = unflat(v, ps)
        out = torch.zeros_like(v)
        for b in self._batches(self.G, self.a.hvp_bs):
            with sdpa_kernel(SDPBackend.MATH):
                loss = F.cross_entropy(self._fwd32(m, b), self.tr_data["y"][b].to(self.dev), reduction="sum") / len(self.G)
                gr = torch.autograd.grad(loss, ps, create_graph=True)
                h = torch.autograd.grad(sum((gi * vi).sum() for gi, vi in zip(gr, vs)), ps)
            out += flat(h)
        return out

    def lanczos(self, m, ps, v0, k):
        """k-step Lanczos tridiagonalization of the guard Hessian started at v0."""
        Q = [v0 / v0.norm()]
        al, be = [], []
        for j in range(k):
            w = self.hvp(m, ps, Q[-1])
            a_ = float(w @ Q[-1]); al.append(a_)
            w = w - a_ * Q[-1] - (be[-1] * Q[-2] if j > 0 else 0)
            for q in Q:  # full reorthogonalisation
                w = w - (w @ q) * q
            b_ = float(w.norm())
            if b_ < 1e-10 or j == k - 1:
                break
            be.append(b_); Q.append(w / b_)
        T = np.diag(al) + np.diag(be[:len(al) - 1], 1) + np.diag(be[:len(al) - 1], -1)
        th, S = np.linalg.eigh(T)
        return th, S

    def spectrum(self, m):
        """Spectral measure of the gap gradient under the guard Hessian (the curvature that sets capacity)."""
        ps = self.params(m)
        t0 = time.time()
        g = self.grad_U(m, ps)
        th_g, S_g = self.lanczos(m, ps, g.clone(), self.a.lanczos_k)
        w_g = float(g @ g) * S_g[0, :] ** 2          # spectral measure of g (Gauss quadrature weights)
        gen = torch.Generator(device=self.dev).manual_seed(self.a.seed)
        r = torch.randn(g.shape, device=self.dev, generator=gen)
        th_r, _ = self.lanczos(m, ps, r, self.a.lanczos_k)
        mus = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
        quad = {f"{mu:g}": float(np.sum(w_g / np.maximum(th_g + mu, 1e-12) * (th_g + mu > 0))) for mu in mus}
        out = {
            "g_norm2": float(g @ g), "gHg": float(np.sum(w_g * th_g)),
            "ritz_g": th_g.tolist(), "w_g": w_g.tolist(), "ritz_rand": th_r.tolist(),
            "lam_max": float(th_r.max()), "lam_min": float(th_r.min()),
            "gHinvg_mu": quad,
            "neg_mass": float(w_g[th_g < 0].sum() / w_g.sum()),
            "minutes": (time.time() - t0) / 60,
        }
        for tau in (1e-3, 1e-2, 1e-1):
            out[f"mass_below_{tau:g}"] = float(w_g[np.abs(th_g) < tau].sum() / w_g.sum())
        print(f"[spectrum] |g|^2 {out['g_norm2']:.3e} gHg {out['gHg']:.3e} lam_max {out['lam_max']:.3f} "
              f"lam_min {out['lam_min']:.3f} gH^-1g(mu=1e-3) {quad['0.001']:.3e} mass<0.01 {out['mass_below_0.01']:.2f} "
              f"neg {out['neg_mass']:.2f} ({out['minutes']:.1f} min)", flush=True)
        m.train()
        return out

    # ---------- phase 1 with LR decay ----------
    def phase1d(self, m, opt_name):
        """Phase 1 with periodic diagnostics (loss, gap, curvature)."""
        a = self.a
        ps = self.params(m)
        opt = torch.optim.AdamW(ps, lr=a.lr, weight_decay=0.0)
        spe = len(self.tr_idx) // a.bs
        total = a.epochs * spe
        decay_start = (a.epochs - 1) * spe
        m.train(); step = 0; losses = []
        for ep in range(a.epochs):
            for b in np.array_split(self.rng.permutation(self.tr_idx), spe):
                lr = a.lr if step < decay_start else a.lr * (1 - (step - decay_start) / (total - decay_start))
                for gq in opt.param_groups: gq["lr"] = lr
                if opt_name == "sam":
                    loss = self.task_loss(m, b)
                    g = torch.autograd.grad(loss, ps)
                    gn = torch.sqrt(sum((x * x).sum() for x in g)) + 1e-12
                    e = [a.rho * x / gn for x in g]
                    with torch.no_grad():
                        for p, ee in zip(ps, e): p.add_(ee)
                    g2 = torch.autograd.grad(self.task_loss(m, b), ps)
                    with torch.no_grad():
                        for p, ee in zip(ps, e): p.sub_(ee)
                    for p, gg in zip(ps, g2): p.grad = gg
                else:
                    loss = self.task_loss(m, b)
                    opt.zero_grad(set_to_none=True); loss.backward()
                opt.step(); opt.zero_grad(set_to_none=True)
                losses.append(float(loss)); step += 1
            ev = self.evaluate(m)
            self.log({"phase": "p1", "variant": opt_name, "step": step, "epoch": ep, **ev})
            print(f"[p1 {opt_name}] ep {ep} loss {np.mean(losses[-200:]):.4f} val acc {ev['val']['acc']:.4f} "
                  f"test EOD {ev['test']['EOD']:+.3f}", flush=True)

    # ---------- phase 2 ----------
    def fair_init(self, U_star):
        """Initial state of the fairness objective (running gap estimate and its sign)."""
        return {"ema": U_star, "sgn": 1.0 if U_star >= 0 else -1.0}

    def fair_obj(self, m, base, st):
        """Surrogate whose gradient is grad U (cap probe, signed) or an EMA estimate of grad U^2."""
        e = self.eod_batch(m, self.fair_batch(self.fd_idx))
        st["ema"] = 0.9 * st["ema"] + 0.1 * float(e)
        return st["sgn"] * e if base == "cap" else 2 * st["ema"] * e

    def run_variant(self, m, variant, L_star, U_star):
        """Run one Phase-2 variant ('ll', 'cap', 'pen', ...) and log it."""
        a = self.a
        parts = variant.split(":")
        base, par = parts[0], (float(parts[1]) if len(parts) > 1 else None)
        extra = float(parts[2]) if len(parts) > 2 else None
        if base == "ll":
            for n_, p in m.named_parameters():
                p.requires_grad_(n_.startswith("head."))
        if base in ("kbcd", "kbcdg"):   # BCD on the top-K blocks by blockwise capacity q_b (kbcd) or by |g_b|^2 (kbcdg)
            keep = self.top_blocks(int(extra), "lo_0.001" if base == "kbcd" else "g_norm2")
            print(f"[{variant}] blocks {keep}", flush=True)
            for n_, p in m.named_parameters():
                p.requires_grad_(p.requires_grad and block_of(n_) in keep)
        ps = self.params(m)
        opt = torch.optim.AdamW(ps, lr=a.lr_cap if base == "cap" else a.lr2, weight_decay=0.0)
        manual = base in ("pbcd", "nbcd")   # fixed-length normalised steps (Adam would undo the preconditioner)
        if base == "pbcd":
            V, lam = self.prec
            w_prec = lam / (lam + (extra if extra is not None else 1e-2) * float(lam.max()))
        m.eval()
        sgn = 1.0 if U_star >= 0 else -1.0
        fst = self.fair_init(U_star)
        c_abs = (1 + par) * L_star if base in ("bcd", "cap", "dbar", "kbcd", "kbcdg", "pbcd", "nbcd") else None
        restoring = False; n_restore = 0; LG = L_star
        best_in = 0.0  # capacity probe: max sgn*(U* - U_fd) with L_G inside the basin
        perm = iter(())
        rec0 = {"phase": "p2", "variant": variant, "step": 0, "L_G": L_star, "U_fd": U_star, **self.evaluate(m)}
        m.eval(); self.log(rec0)
        for k in range(1, a.k2 + 1):
            try:
                b = next(perm)
            except StopIteration:
                perm = iter(np.array_split(self.rng.permutation(self.tr_idx), len(self.tr_idx) // a.bs)); b = next(perm)
            if c_abs is not None and (k - 1) % a.guard_every == 0:
                LG = self.loss_G(m); restoring = LG > c_abs
            if base == "erm_cont" or (base in ("bcd", "cap", "kbcd", "kbcdg", "pbcd", "nbcd") and restoring):
                loss = self.task_loss(m, b); d = torch.autograd.grad(loss, ps)
                if base != "erm_cont": n_restore += 1
            else:
                obj = self.fair_obj(m, base, fst)
                if base == "ll":
                    obj = obj * par + self.task_loss(m, b)
                    d = torch.autograd.grad(obj, ps)
                elif base == "dbar":
                    gU = flat(torch.autograd.grad(obj, ps))
                    f = self.task_loss(m, b); gf = flat(torch.autograd.grad(f, ps))
                    phi = a.dbar_alpha * (float(f) - c_abs)
                    lam = max(0.0, (phi - float(gU @ gf)) / (float(gf @ gf) + 1e-20))
                    d = unflat(gU + lam * gf, ps)
                else:
                    d = torch.autograd.grad(obj, ps)
            if manual:
                dv = flat([g.detach() for g in d])
                if base == "pbcd" and not restoring:      # mu (G + mu I)^-1 g with G ~ V diag(lam) V^T
                    dv = dv - V @ (w_prec * (V.T @ dv))
                dv = dv * (a.step_len / (dv.norm() + 1e-20))
                with torch.no_grad():
                    for p, g in zip(ps, unflat(dv, ps)): p.sub_(g)
            else:
                for p, g in zip(ps, d): p.grad = g.detach().clone()
                opt.step(); opt.zero_grad(set_to_none=True)
            if base == "cap" and k % a.cap_every == 0:
                LGc = self.loss_G(m); Uc = self.U_fd(m)
                if LGc <= c_abs:
                    best_in = max(best_in, sgn * (U_star - Uc))
                self.log({"phase": "cap", "variant": variant, "step": k, "L_G": LGc, "U_fd": Uc, "best_in": best_in})
            if k % a.eval_every == 0:
                ev = self.evaluate(m); m.eval()
                LGe = self.loss_G(m); Ue = self.U_fd(m)
                self.log({"phase": "p2", "variant": variant, "step": k, "L_G": LGe, "U_fd": Ue, "n_restore": n_restore,
                          "best_in": best_in, **ev})
                print(f"[p2 {variant}] {k} L_G {LGe:.4f} (L*={L_star:.4f}) U_fd {Ue:+.3f} (U*={U_star:+.3f}) "
                      f"val acc {ev['val']['acc']:.4f} test EOD {ev['test']['EOD']:+.3f} restore {n_restore}", flush=True)
        if base in ("ll", "kbcd", "kbcdg"):
            for n_, p in m.named_parameters():
                p.requires_grad_(False)
            m.set_trainable(True)
        return best_in

    def top_blocks(self, K, key="lo_0.001"):
        """The K parameter blocks with the largest low-curvature mass of the gap gradient."""
        cj = json.loads(self.curv_path.read_text())["blocks"]
        return sorted(cj, key=lambda b: -cj[b][key])[:K]


def block_of(name):
    """Name of the parameter block (encoder layer or head) a parameter belongs to."""
    return "head" if name.startswith("head") else "L" + name.split(".layer.")[1].split(".")[0]


def make_runner(a):
    """Capacity runner for the task (binary nurse/surgeon or 28-class Bios)."""
    if getattr(a, "task", "nurse_surgeon") == "bios28":
        from .mc import McCap
        return McCap(a)
    return Cap(a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--p1", choices=["erm", "sam"], default="erm")
    ap.add_argument("--rho", type=float, default=0.05)
    ap.add_argument("--variants", default="erm_cont,bcd:0.05,bcd:0.1,bcd:0.25,cap:0.01,cap:0.03,cap:0.1,cap:0.3,cap:1,"
                                          "ll:1,ll:10,dbar:0.1,dbar:0.25")
    ap.add_argument("--r", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--lr2", type=float, default=1e-4)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--fair-bs", type=int, default=32)
    ap.add_argument("--fair-frac", type=float, default=0.15)
    ap.add_argument("--k2", type=int, default=600)
    ap.add_argument("--n-guard", type=int, default=1024)
    ap.add_argument("--guard-every", type=int, default=1)
    ap.add_argument("--cap-every", type=int, default=5)
    ap.add_argument("--lr-cap", type=float, default=3e-5)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--hvp-bs", type=int, default=32)
    ap.add_argument("--lanczos-k", type=int, default=30)
    ap.add_argument("--dbar-alpha", type=float, default=1.0)
    ap.add_argument("--no-spectrum", action="store_true")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--task", default="nurse_surgeon", help="nurse_surgeon | bios28")
    ap.add_argument("--fd-cap", type=int, default=150, help="bios28: max fairness-split points per (class, gender) cell")
    ap.add_argument("--fair-k", type=int, default=4, help="bios28: fairness-batch points per (class, gender) cell")
    a = ap.parse_args()
    a.eps, a.eig_iters, a.joint_eval, a.eval_every = 0.25, 0, 400, a.eval_every  # fields used by the base Runner
    tag = a.tag or (f"{a.p1}{'' if a.p1 == 'erm' else a.rho}_s{a.seed}")
    if a.task != "nurse_surgeon":
        tag = f"{a.task}_{tag}"
    R = make_runner(a)
    R.out = ROOT / "results" / f"cap_{tag}"
    R.out.mkdir(parents=True, exist_ok=True)
    (R.out / "log.jsonl").unlink(missing_ok=True)
    (R.out / "args.json").write_text(json.dumps(vars(a), indent=1))
    t0 = time.time()
    m = R.fresh_model()
    R.phase1d(m, a.p1)
    L_star, U_star = R.loss_G(m), R.U_fd(m)
    summary = {"L_star": L_star, "U_star": U_star}
    print(f"theta*: L_G {L_star:.4f} U_fd {U_star:+.4f}", flush=True)
    if not a.no_spectrum:
        sp = R.spectrum(m)
        (R.out / "spectrum.json").write_text(json.dumps(sp))
        summary.update({k: v for k, v in sp.items() if not isinstance(v, list)})
    ckpt = m.adapter_state()
    torch.save(ckpt, R.out / "theta_star.pt")
    caps = {}
    for v in a.variants.split(","):
        m.load_adapter_state(ckpt)
        caps[v] = R.run_variant(m, v, L_star, U_star)
    summary["cap_best_in"] = {k: v for k, v in caps.items() if k.startswith("cap")}
    summary["minutes"] = (time.time() - t0) / 60
    (R.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("done", json.dumps(summary)[:400], flush=True)


if __name__ == "__main__":
    main()
