"""Curvature-based capacity with a PSD matrix + Pareto sweeps, from saved Phase-1 checkpoints.

Reuses results/cap_<run>/theta_star.pt and the run's args (same seed -> same splits and guard set G).

--mode spectrum : Gauss-Newton (GGN) matrix of the guard-set loss, G = J^T H_z J (PSD), via GGN-vector products.
                  Lanczos from g = grad soft-EOD (fairness split) gives two-sided bounds on g^T (G + mu I)^-1 g:
                  Gauss quadrature (lower) and Gauss-Radau with prescribed node 0 (upper) [Golub & Meurant].
                  Also lambda_max(G) from a random start, and the same bounds per block (12 LoRA layers + head,
                  block-diagonal G_bb, g_b).
--mode pareto   : extra Phase-2 variants from theta* (default: last-layer lambda sweep, larger BCD slacks).
Output: results/cap_<run>/curv.json or appended to results/cap_<run>/log.jsonl (+ pareto.json)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from .capacity import flat, make_runner, unflat
from ..fedlora.data import ROOT


def ggnvp(R, m, ps, v):
    """Generalized Gauss-Newton vector product on the guard set."""
    m.eval()
    vs = unflat(v, ps)
    out = torch.zeros_like(v)
    nG = len(R.G)
    for b in R._batches(R.G, R.a.hvp_bs):
        with sdpa_kernel(SDPBackend.MATH):
            z = R._fwd32(m, b)
            u = torch.zeros_like(z, requires_grad=True)
            gz = torch.autograd.grad(z, ps, grad_outputs=u, create_graph=True)
            Jv = torch.autograd.grad(gz, u, grad_outputs=vs, retain_graph=True)[0]          # (B, 2)
            p = torch.softmax(z.detach(), -1)
            w = (p * Jv - p * (p * Jv).sum(1, keepdim=True)) / nG                           # H_z J v
            jt = torch.autograd.grad(z, ps, grad_outputs=w)
        out += flat(jt)
    return out


def lanczos(matvec, v0, k):
    """k-step Lanczos tridiagonalization of a symmetric operator given by matvec."""
    Q = [v0 / v0.norm()]
    al, be = [], []
    last = 0.0
    for j in range(k):
        w = matvec(Q[-1])
        a_ = float(w @ Q[-1]); al.append(a_)
        w = w - a_ * Q[-1] - (be[-1] * Q[-2] if j > 0 else 0)
        for q in Q:
            w = w - (w @ q) * q
        b_ = float(w.norm())
        if b_ < 1e-12:
            last = 0.0; break
        if j == k - 1:
            last = b_; break
        be.append(b_); Q.append(w / b_)
    return np.array(al), np.array(be[:len(al) - 1]), last


def top_eigvecs(matvec, n, k, seed=0):
    """Ritz pairs of G from a random-start Lanczos (full reorth.); returns V (n x k) and eigenvalues (k)."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(n, device="cuda", generator=gen); Q = [q / q.norm()]
    al, be = [], []
    for j in range(k):
        w = matvec(Q[-1]); a_ = float(w @ Q[-1]); al.append(a_)
        w = w - a_ * Q[-1] - (be[-1] * Q[-2] if j > 0 else 0)
        for qq in Q:
            w = w - (w @ qq) * qq
        b_ = float(w.norm())
        if j == k - 1 or b_ < 1e-12:
            break
        be.append(b_); Q.append(w / b_)
    T = np.diag(al) + np.diag(be[:len(al) - 1], 1) + np.diag(be[:len(al) - 1], -1)
    th, S = np.linalg.eigh(T)
    Qm = torch.stack(Q[:len(al)], 1)
    V = Qm @ torch.tensor(S, device="cuda", dtype=Qm.dtype)
    return V, torch.tensor(np.maximum(th, 0), device="cuda", dtype=Qm.dtype)


def quad_bounds(al, be, last, norm2, mus):
    """Gauss (lower) and Gauss-Radau with node at 0 (upper) for f(x) = 1/(x + mu), x in spec(G) subset [0, inf)."""
    k = len(al)
    T = np.diag(al) + np.diag(be, 1) + np.diag(be, -1)
    th, S = np.linalg.eigh(T)
    w = norm2 * S[0, :] ** 2
    out = {"ritz": th.tolist(), "w": w.tolist()}
    # Radau: extend T so that 0 is an eigenvalue of the (k+1)x(k+1) matrix
    if last > 0:
        ek = np.zeros(k); ek[-1] = 1.0
        try:
            delta = np.linalg.solve(T, last ** 2 * ek)
            Te = np.zeros((k + 1, k + 1)); Te[:k, :k] = T
            Te[k - 1, k] = Te[k, k - 1] = last; Te[k, k] = delta[-1]
            the, Se = np.linalg.eigh(Te); we = norm2 * Se[0, :] ** 2
        except np.linalg.LinAlgError:
            the, we = None, None
    else:
        the, we = th, w
    for mu in mus:
        lo = float(np.sum(w / (np.maximum(th, 0) + mu)))
        hi = float(np.sum(we / (np.maximum(the, 0) + mu))) if the is not None else float("nan")
        out[f"lo_{mu:g}"], out[f"hi_{mu:g}"] = lo, hi
    return out


def blocks(R, m):
    """Index ranges in the flat trainable vector: one block per transformer layer (q+v LoRA), plus the head."""
    names = [n for n, p in m.named_parameters() if p.requires_grad]
    sizes = [p.numel() for n, p in m.named_parameters() if p.requires_grad]
    starts = np.cumsum([0] + sizes[:-1])
    groups = {}
    for n, s0, sz in zip(names, starts, sizes):
        key = "head" if n.startswith("head") else "L" + n.split(".layer.")[1].split(".")[0]
        groups.setdefault(key, []).append((int(s0), int(sz)))
    return groups


def load_runner(run_dir: Path, **over):
    """Rebuild the capacity runner of a finished run from its args.json (with overrides)."""
    a = SimpleNamespace(**json.loads((run_dir / "args.json").read_text()))
    for k, v in over.items():
        setattr(a, k, v)
    R = make_runner(a)
    R.out = run_dir
    m = R.fresh_model()
    m.load_adapter_state(torch.load(run_dir / "theta_star.pt", weights_only=True))
    return R, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="e.g. erm_s0 (reads results/cap_<run>/)")
    ap.add_argument("--mode", choices=["spectrum", "pareto"], required=True)
    ap.add_argument("--k", type=int, default=40)
    ap.add_argument("--k-block", type=int, default=15)
    ap.add_argument("--no-blocks", action="store_true")
    ap.add_argument("--variants", default="ll:0.3,ll:3,ll:30,ll:100,bcd:0.5,bcd:1")
    ap.add_argument("--fd-source", default=None, help="bios28: 'dev' = fairness set from half of the dev split")
    ap.add_argument("--eval-every", type=int, default=None)
    ap.add_argument("--prec-k", type=int, default=60)
    ap.add_argument("--step-len", type=float, default=0.02, help="pbcd/nbcd: parameter-space step length")
    ap.add_argument("--out-sub", default=None, help="write pareto logs to results/cap_<run>/<out-sub>/")
    o = ap.parse_args()
    run_dir = ROOT / "results" / f"cap_{o.run}"
    over = {k: v for k, v in (("fd_source", o.fd_source), ("eval_every", o.eval_every)) if v is not None}
    R, m = load_runner(run_dir, **over)
    if o.out_sub:
        R.out = run_dir / o.out_sub
        R.out.mkdir(exist_ok=True)
    L_star, U_star = R.loss_G(m), R.U_fd(m)
    print(f"[{o.run}] theta*: L_G {L_star:.4f} U_fd {U_star:+.4f}", flush=True)
    t0 = time.time()
    if o.mode == "spectrum":
        ps = R.params(m)
        g = R.grad_U(m, ps)
        mv = lambda v: ggnvp(R, m, ps, v)
        mus = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
        al, be, last = lanczos(mv, g.clone(), o.k)
        full = quad_bounds(al, be, last, float(g @ g), mus)
        gen = torch.Generator(device="cuda").manual_seed(0)
        ar, br, lr_ = lanczos(mv, torch.randn(g.shape, device="cuda", generator=gen), 25)
        Tr = np.diag(ar) + np.diag(br, 1) + np.diag(br, -1)
        res = {"L_star": L_star, "U_star": U_star, "g_norm2": float(g @ g), "full": full,
               "lam_max": float(np.linalg.eigvalsh(Tr).max()), "ritz_rand": np.linalg.eigvalsh(Tr).tolist()}
        print(f"[{o.run}] GGN lam_max {res['lam_max']:.3f}  g^T(G+mu)^-1 g  " + "  ".join(
            f"mu={mu:g}: [{full[f'lo_{mu:g}']:.3g}, {full[f'hi_{mu:g}']:.3g}]" for mu in mus) +
            f"  ({(time.time()-t0)/60:.1f} min)", flush=True)
        if not o.no_blocks:
            res["blocks"] = {}
            for name, segs in blocks(R, m).items():
                idx = torch.cat([torch.arange(s, s + n, device="cuda") for s, n in segs])
                def mvb(vb, idx=idx):
                    v = torch.zeros_like(g); v[idx] = vb
                    return mv(v)[idx]
                gb = g[idx]
                ab, bb, lb = lanczos(mvb, gb.clone(), o.k_block)
                qb = quad_bounds(ab, bb, lb, float(gb @ gb), mus)
                qb.pop("ritz"); qb.pop("w")
                res["blocks"][name] = {"g_norm2": float(gb @ gb), "dim": int(len(idx)), **qb}
                print(f"[{o.run}] block {name:4s} |g_b|^2 {float(gb @ gb):.3e} "
                      f"lo/hi(mu=1e-3) {qb['lo_0.001']:.3g}/{qb['hi_0.001']:.3g}", flush=True)
        res["minutes"] = (time.time() - t0) / 60
        (run_dir / "curv.json").write_text(json.dumps(res))
    else:
        R.curv_path = run_dir / "curv.json"
        if "pbcd" in o.variants:
            pf = run_dir / f"prec_k{o.prec_k}.pt"
            if pf.exists():
                V, lam = torch.load(pf, weights_only=True); V, lam = V.cuda(), lam.cuda()
            else:
                ps = R.params(m)
                V, lam = top_eigvecs(lambda v: ggnvp(R, m, ps, v), sum(p.numel() for p in ps), o.prec_k)
                torch.save((V.cpu(), lam.cpu()), pf)
            R.prec = (V, lam)
            print(f"[{o.run}] preconditioner: top-{o.prec_k} GGN eigs {lam.max():.2f} .. {lam.min():.2e} "
                  f"({(time.time()-t0)/60:.1f} min)", flush=True)
        R.a.step_len = o.step_len
        ckpt = m.adapter_state()
        R.a.lr_cap = getattr(R.a, "lr_cap", 3e-5)
        for v in o.variants.split(","):
            m.load_adapter_state(ckpt)
            R.run_variant(m, v, L_star, U_star)
        (R.out / "pareto.done").write_text(o.variants)
    print("done", (time.time() - t0) / 60, "min", flush=True)


if __name__ == "__main__":
    main()
