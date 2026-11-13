"""Go/no-go on ACSIncome (folktables, CA 2018): exact-curvature test of the capacity theory and of BCD.

Small MLP (~6k params) so that the Hessian H and the GGN G of the full training loss are computed EXACTLY,
and every quantity is full-batch (no estimation noise in L, U, grad U).
  task: income > 50k ; sensitive attribute: SEX (female = 1), removed from the inputs
  U   : soft EOD = mean p(x) over (s=1, y=1) - same over (s=0, y=1), on the fairness split
Splits (stratified on (s, y)): train 60% / fairness 10% / selection 10% / test 20%.

Phase 1: Adam (cosine) then full-batch L-BFGS -> theta* with |grad L| ~ 0.
Theory check at theta*: eigen-decomposition of H and G; for slacks eps (relative to L*):
  pred     sqrt(2 eps g^T M^+ g)            (M = H or G, range part)
  line_Mg  gain along -sgn M^+ g to the TRUE basin boundary (Theorem 1 direction)
  line_g   gain along -sgn g to the true boundary            (Corollary 2: plain gradient)
  probe    best in-basin gain of a long full-batch BCD probe  (empirical capacity lower bound)
Methods (Pareto on test): bcd (Adam), nbcd (normalised steps), pbcd ((H+mu)^-1 preconditioned, exact),
  ll (last layer, L + lam U^2), joint (penalty from scratch). All full-batch, from the same theta*.
Output: results/acs/<tag>/{theory.json, methods.jsonl}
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

ROOT = Path(__file__).resolve().parents[2]
DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------- data
def load_acs(states=("CA",), year="2018", seed=0, attr="race_bw", task="income"):
    """task = 'income' (ACSIncome, PINCP > 50k) or 'employment' (ACSEmployment, ESR employed).
       attr = 'race_bw': rows with RAC1P in {white, Black}, s = Black, RAC1P removed from the inputs (SEX kept);
       attr = 'sex'    : all rows, s = female, SEX removed from the inputs (RAC1P kept)."""
    from folktables import ACSDataSource, ACSEmployment, ACSIncome
    T_ = {"income": ACSIncome, "employment": ACSEmployment}[task]
    ds = ACSDataSource(survey_year=year, horizon="1-Year", survey="person", root_dir=str(ROOT / "data/acs"))
    df = ds.get_data(states=list(states), download=True)
    X, y, _ = T_.df_to_numpy(df)
    f = T_.features
    if attr == "race_bw":
        keep = np.isin(X[:, f.index("RAC1P")], (1, 2)); X, y = X[keep], y[keep]
    col = lambda n: X[:, f.index(n)]
    if attr == "race_bw":
        s = (col("RAC1P") == 2).astype(np.int64)
        other = [(col("SEX") == 2).astype(int)]
    else:
        s = (col("SEX") == 2).astype(np.int64)
        other = [col("RAC1P").astype(int)]
    if task == "income":
        num = np.stack([col("AGEP"), col("WKHP"), col("SCHL")], 1).astype(np.float64)
        occ = (col("OCCP") // 100).astype(int)
        pob = col("POBP").astype(int); pob = np.where(pob < 100, 0, pob // 100)
        cats = [col("COW").astype(int), col("MAR").astype(int), col("RELP").astype(int), occ, pob] + other
    else:
        num = np.stack([col("AGEP"), col("SCHL")], 1).astype(np.float64)
        cats = [col(c).astype(int) for c in ("MAR", "RELP", "DIS", "ESP", "CIT", "MIG", "MIL", "ANC", "NATIVITY",
                                             "DEAR", "DEYE", "DREM")] + other
    oh = [np.eye(len(np.unique(c)), dtype=np.float32)[np.searchsorted(np.unique(c), c)] for c in cats]
    y = y.astype(np.int64)
    # stratified split on (s, y)
    rng = np.random.default_rng(1000 + seed)
    parts = {k: [] for k in ("tr", "fd", "sel", "te")}
    for a in (0, 1):
        for b in (0, 1):
            idx = rng.permutation(np.flatnonzero((s == a) & (y == b)))
            n = len(idx); c = np.cumsum([0, int(.6 * n), int(.1 * n), int(.1 * n)])
            parts["tr"].append(idx[c[0]:c[1]]); parts["fd"].append(idx[c[1]:c[2]])
            parts["sel"].append(idx[c[2]:c[3]]); parts["te"].append(idx[c[3]:])
    parts = {k: np.sort(np.concatenate(v)) for k, v in parts.items()}
    mu, sd = num[parts["tr"]].mean(0), num[parts["tr"]].std(0)
    Xf = np.concatenate([(num - mu) / sd] + oh, 1).astype(np.float32)
    T = lambda a: torch.tensor(a, device=DEV)
    return {k: (T(Xf[v]), T(y[v]), T(s[v])) for k, v in parts.items()}


# ---------------------------------------------------------------- functional MLP
class MLP:
    """Small tanh MLP whose parameters live in one flat vector (so Hessians and HVPs are taken w.r.t. that vector)."""
    def __init__(self, d, h=(32, 32)):
        self.shapes = []
        dims = (d,) + h + (1,)
        for i in range(len(dims) - 1):
            self.shapes += [(dims[i + 1], dims[i]), (dims[i + 1],)]
        self.sizes = [math.prod(s) for s in self.shapes]
        self.P = sum(self.sizes)
        self.head = slice(self.P - self.sizes[-2] - self.sizes[-1], self.P)   # last linear layer

    def init(self, seed):
        """Flat parameter vector, 1/sqrt(fan-in) Gaussian weights and zero biases, from a fixed seed."""
        g = torch.Generator().manual_seed(seed)
        out = []
        for s in self.shapes:
            out.append((torch.randn(s, generator=g) * (1 / math.sqrt(s[1])) if len(s) == 2 else torch.zeros(s)).reshape(-1))
        return torch.cat(out).to(DEV)

    def logits(self, th, X):
        """Logits of the MLP with flat parameters th on inputs X."""
        ws = torch.split(th, self.sizes)
        h = X
        for i in range(0, len(ws), 2):
            h = h @ ws[i].view(self.shapes[i]).T + ws[i + 1]
            if i < len(ws) - 2:
                h = torch.tanh(h)       # smooth activation: Hessian well defined everywhere
        return h[:, 0]


def task_loss(net, th, D):
    """Binary cross-entropy of the model on a (X, y, s) split."""
    X, y, _ = D
    return F.binary_cross_entropy_with_logits(net.logits(th, X), y.float())


REG = {"wd": 0.0}


def obj_tr(net, th, D):
    """Training objective that theta* minimises (and whose sublevel set is the basin): BCE + wd/2 |theta|^2."""
    return task_loss(net, th, D) + 0.5 * REG["wd"] * (th @ th)


def soft_eod(net, th, D):
    """Soft equal-opportunity gap: mean p(Y=1|x) over positives of group s=1 minus group s=0."""
    X, y, s = D
    p = torch.sigmoid(net.logits(th, X))
    f, m = (s == 1) & (y == 1), (s == 0) & (y == 1)
    return p[f].mean() - p[m].mean()


@torch.no_grad()
def metrics(net, th, D):
    """Accuracy and hard/soft group gaps (EOD, SPD, FPD) of the model on a (X, y, s) split."""
    X, y, s = D
    p = torch.sigmoid(net.logits(th, X)); yh = (p >= .5).float(); y = y.float()
    gap = lambda v, a, b: float(v[a].mean() - v[b].mean())
    f, m = s == 1, s == 0
    return {"acc": float((yh == y).float().mean()), "EOD": gap(yh, f & (y == 1), m & (y == 1)),
            "EOD_soft": gap(p, f & (y == 1), m & (y == 1)), "FPD": gap(yh, f & (y == 0), m & (y == 0)),
            "SPD": gap(yh, f, m), "loss": float(F.binary_cross_entropy_with_logits(net.logits(th, X), y))}


# ---------------------------------------------------------------- curvature (exact)
def hessian(net, th, D, chunk=128, bs=16384):
    """Exact Hessian of the task loss w.r.t. the flat parameters, accumulated over data chunks."""
    X, y, s = D
    H = torch.zeros(net.P, net.P, device=DEV)
    for i in range(0, len(y), bs):
        Db = (X[i:i + bs], y[i:i + bs], s[i:i + bs])
        g = lambda t: torch.func.grad(lambda u: task_loss(net, u, Db))(t)
        H += torch.func.jacrev(g, chunk_size=chunk)(th) * (len(Db[1]) / len(y))
    return H + REG["wd"] * torch.eye(net.P, device=DEV)


def ggn(net, th, D, bs=4096):
    """Generalized Gauss-Newton matrix J' diag(p(1-p)) J / n of the task loss."""
    X, y, _ = D
    G = torch.zeros(net.P, net.P, device=DEV)
    for i in range(0, len(y), bs):
        Xb = X[i:i + bs]
        J = torch.func.jacrev(lambda t: net.logits(t, Xb))(th)          # (B, P)
        p = torch.sigmoid(net.logits(th, Xb)).detach()
        G += (J * (p * (1 - p))[:, None]).T @ J
    return G / len(y) + REG["wd"] * torch.eye(net.P, device=DEV)


def pinv_quad(lam, V, g, rel_tol):
    """g^T M^+ g using eigenvalues > rel_tol * lam_max; also the mass of g on the discarded part."""
    c = V.T @ g
    keep = lam > rel_tol * lam.max()
    return float((c[keep] ** 2 / lam[keep]).sum()), float((c[~keep] ** 2).sum() / (g @ g))


# ---------------------------------------------------------------- phase 1
def phase1(net, D, seed, epochs, lr, bs=1024, wd=0.0, lbfgs_iters=300):
    """Phase 1: train the model with Adam, then polish to a minimum with L-BFGS; returns the trained parameters."""
    th = net.init(seed).requires_grad_(True)
    opt = torch.optim.Adam([th], lr=lr, weight_decay=wd)
    X, y, s = D["tr"]; n = len(y)
    steps = epochs * (n // bs); k = 0
    gen = torch.Generator(device=DEV).manual_seed(seed)
    for ep in range(epochs):
        perm = torch.randperm(n, device=DEV, generator=gen)
        for i in range(n // bs):
            b = perm[i * bs:(i + 1) * bs]
            for gq in opt.param_groups: gq["lr"] = lr * 0.5 * (1 + math.cos(math.pi * k / steps))
            loss = task_loss(net, th, (X[b], y[b], s[b]))
            opt.zero_grad(); loss.backward(); opt.step(); k += 1
    lb = torch.optim.LBFGS([th], lr=1, max_iter=lbfgs_iters, tolerance_grad=1e-9, tolerance_change=1e-12,
                           history_size=50, line_search_fn="strong_wolfe")
    def closure():
        lb.zero_grad(); l = obj_tr(net, th, D["tr"]); l.backward(); return l
    lb.step(closure)
    th = th.detach()
    gn = float(torch.func.grad(lambda t: obj_tr(net, t, D["tr"]))(th).norm())
    return th, gn


# ---------------------------------------------------------------- basin-boundary line search
def boundary_gain(net, th, d, L_star, eps_abs, D, sgn, U_star, tmax=1e3):
    """Largest t with L(th + t d) <= L* + eps along a fixed direction (bisection on the first exit); gain there."""
    Lf = lambda t: float(obj_tr(net, th + t * d, D["tr"]))
    lo, hi = 0.0, 1e-6
    while Lf(hi) <= L_star + eps_abs and hi < tmax:
        lo, hi = hi, hi * 2
    for _ in range(50):
        mid = (lo + hi) / 2
        if Lf(mid) <= L_star + eps_abs: lo = mid
        else: hi = mid
    return sgn * (U_star - float(soft_eod(net, th + lo * d, D["fd"]))), lo


# ---------------------------------------------------------------- phase 2 methods (full batch)
def run_method(net, th0, D, L_star, U_star, variant, steps, lr, step_len, prec=None, log=None, every=50, tr_frac=0.01):
    """Phase 2: run one debiasing variant (e.g. 'bcd:eps', 'pen:lam') from theta* and log its trajectory."""
    parts = variant.split(":")
    base, par = parts[0], float(parts[1]) if len(parts) > 1 else None
    extra = float(parts[2]) if len(parts) > 2 else None
    th = th0.clone()
    mask = torch.zeros_like(th); mask[net.head] = 1.0
    if base != "ll": mask[:] = 1.0
    opt = torch.optim.Adam([th.requires_grad_(True)], lr=lr)
    c_abs = (1 + par) * L_star if base in ("bcd", "nbcd", "pbcd", "probe") else None
    sgn = 1.0 if U_star >= 0 else -1.0
    best = (0.0, th0.clone())
    n_restore = 0
    lam, V = prec
    lamp = lam.clamp(min=0)
    if base == "pbcd":
        mu = (extra if extra is not None else 1e-3) * float(lam.max())
        Pm = (V / (lamp + mu)) @ V.T                              # (H_+ + mu I)^-1, H clipped PSD
    budget = 2 * tr_frac * (par if par is not None else 0) * L_star   # each fairness step costs ~tr_frac of the slack
    recs = []
    for k in range(1, steps + 1):
        Lt = obj_tr(net, th, D["tr"])
        restoring = c_abs is not None and float(Lt) > c_abs
        if restoring:
            d = torch.autograd.grad(Lt, th)[0]; n_restore += 1
        else:
            U = soft_eod(net, th, D["fd"])
            obj = sgn * U if base == "probe" else U ** 2
            if base == "ll":
                obj = Lt + par * U ** 2
            d = torch.autograd.grad(obj, th)[0]
            if base == "pbcd":
                d = Pm @ d
        d = d * mask
        if base in ("nbcd", "pbcd") and not restoring:
            c = V.T @ d
            with torch.no_grad():
                th -= math.sqrt(budget / (float((lamp * c ** 2).sum()) + 1e-30)) * d
        elif base in ("nbcd", "pbcd", "probe"):
            with torch.no_grad():
                th -= step_len * d / (d.norm() + 1e-20)
        else:
            th.grad = d; opt.step(); opt.zero_grad()
        with torch.no_grad():
            if base == "probe":
                Lc = float(obj_tr(net, th, D["tr"]))
                if Lc <= c_abs:
                    gain = sgn * (U_star - float(soft_eod(net, th, D["fd"])))
                    if gain > best[0]: best = (gain, th.detach().clone())
            if log is not None and (k % every == 0 or k == steps):
                rec = {"variant": variant, "step": k, "n_restore": n_restore,
                       "L_tr": float(obj_tr(net, th, D["tr"])), "U_fd": float(soft_eod(net, th, D["fd"])),
                       "sel": metrics(net, th, D["sel"]), "test": metrics(net, th, D["te"])}
                recs.append(rec)
    if log is not None:
        with open(log, "a") as f:
            for r in recs: f.write(json.dumps(r) + "\n")
    return best[0] if base == "probe" else th.detach()


def joint(net, D, seed, epochs, lr, lam, bs=1024, wd=0.0, lbfgs_iters=300):
    """In-training penalty baseline: minibatch task loss + lam * U^2 (U exact on the fairness split) from scratch."""
    th = net.init(seed).requires_grad_(True)
    opt = torch.optim.Adam([th], lr=lr, weight_decay=wd)
    X, y, s = D["tr"]; n = len(y); steps = epochs * (n // bs); k = 0
    gen = torch.Generator(device=DEV).manual_seed(seed)
    for ep in range(epochs):
        perm = torch.randperm(n, device=DEV, generator=gen)
        for i in range(n // bs):
            b = perm[i * bs:(i + 1) * bs]
            for gq in opt.param_groups: gq["lr"] = lr * 0.5 * (1 + math.cos(math.pi * k / steps))
            loss = task_loss(net, th, (X[b], y[b], s[b])) + lam * soft_eod(net, th, D["fd"]) ** 2
            opt.zero_grad(); loss.backward(); opt.step(); k += 1
    if lbfgs_iters:
        lb = torch.optim.LBFGS([th], lr=1, max_iter=lbfgs_iters, tolerance_grad=1e-9, tolerance_change=1e-12,
                               history_size=50, line_search_fn="strong_wolfe")
        def closure():
            lb.zero_grad(); l = obj_tr(net, th, D["tr"]) + lam * soft_eod(net, th, D["fd"]) ** 2; l.backward(); return l
        lb.step(closure)
    return th.detach()


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hidden", default="32,32")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--steps2", type=int, default=1000)
    ap.add_argument("--lr2", type=float, default=1e-3)
    ap.add_argument("--step-len", type=float, default=3e-3)
    ap.add_argument("--probe-steps", type=int, default=3000)
    ap.add_argument("--methods", default="bcd:0.01,bcd:0.03,bcd:0.1,bcd:0.3,nbcd:0.03,nbcd:0.1,pbcd:0.03:0.001,pbcd:0.1:0.001,"
                                         "pbcd:0.03:0.01,pbcd:0.1:0.01,ll:1,ll:3,ll:10,ll:30,ll:100")
    ap.add_argument("--joint", default="0.3,1,3,10,30,100,300")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--attr", default="race_bw", choices=["race_bw", "sex"])
    ap.add_argument("--states", default="CA,TX,NY,FL,GA")
    ap.add_argument("--task", default="income", choices=["income", "employment"])
    ap.add_argument("--lbfgs", type=int, default=300)
    ap.add_argument("--only-phase1", action="store_true")
    a = ap.parse_args()
    h = tuple(int(x) for x in a.hidden.split(","))
    tag = a.tag or f"{'' if a.task == 'income' else 'emp_'}{a.attr}_h{'x'.join(map(str, h))}_wd{a.wd:g}_s{a.seed}"
    out = ROOT / "results" / "acs" / tag; out.mkdir(parents=True, exist_ok=True)
    (out / "methods.jsonl").unlink(missing_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))
    t0 = time.time()
    REG["wd"] = a.wd
    D = load_acs(states=a.states.split(","), seed=a.seed, attr=a.attr, task=a.task)
    net = MLP(D["tr"][0].shape[1], h)
    th, gn = phase1(net, D, a.seed, a.epochs, a.lr, wd=a.wd, lbfgs_iters=a.lbfgs)
    L_star = float(obj_tr(net, th, D["tr"])); U_star = float(soft_eod(net, th, D["fd"]))
    sgn = 1.0 if U_star >= 0 else -1.0
    print(f"[{tag}] P={net.P} d={D['tr'][0].shape[1]} theta*: L {L_star:.4f} |grad| {gn:.2e} U_fd {U_star:+.4f} "
          f"test {metrics(net, th, D['te'])}  ({time.time()-t0:.0f}s)", flush=True)
    torch.save(th.cpu(), out / "theta_star.pt")
    if a.only_phase1:
        return

    # ---- exact curvature + theory check
    g = torch.func.grad(lambda t: soft_eod(net, t, D["fd"]))(th)
    H = hessian(net, th, D["tr"]); H = (H + H.T) / 2
    G = ggn(net, th, D["tr"]); G = (G + G.T) / 2
    lamH, VH = torch.linalg.eigh(H.double()); lamG, VG = torch.linalg.eigh(G.double())
    lamH, VH, lamG, VG = lamH.float(), VH.float(), lamG.float(), VG.float()
    th_res = {"L_star": L_star, "U_star": U_star, "grad_norm": gn, "P": net.P, "g_norm2": float(g @ g),
              "H": {"lam_max": float(lamH.max()), "lam_min": float(lamH.min()),
                    "neg_mass": float(((VH.T @ g)[lamH < 0] ** 2).sum() / (g @ g))},
              "G": {"lam_max": float(lamG.max())}, "eps": {}}
    for nm, lam, V in (("H", lamH, VH), ("G", lamG, VG)):
        for tol in (1e-8, 1e-6, 1e-4, 1e-2):
            q, m0 = pinv_quad(lam.clamp(min=0), V, g, tol)
            th_res[nm][f"gMg_tol{tol:g}"] = q; th_res[nm][f"null_mass_tol{tol:g}"] = m0
        c = V.T @ g
        th_res[nm]["spectral_measure"] = {"lam": lam.cpu().tolist()[-50:], "w": (c ** 2).cpu().tolist()[-50:]}
        th_res[nm]["kappa"] = float((g @ g) / math.sqrt(float(g @ (V * lam) @ (V.T @ g)) * pinv_quad(lam.clamp(min=0), V, g, 1e-6)[0]))
    # directions
    keep = lamG > 1e-6 * lamG.max()
    dG = -sgn * (VG[:, keep] / lamG[keep]) @ (VG[:, keep].T @ g)
    keepH = lamH > 1e-6 * lamH.max()
    dH = -sgn * (VH[:, keepH] / lamH[keepH]) @ (VH[:, keepH].T @ g)
    dg = -sgn * g
    for e in (1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0):
        ea = e * L_star
        r = {"pred_H": math.sqrt(2 * ea * th_res["H"]["gMg_tol1e-06"]), "pred_G": math.sqrt(2 * ea * th_res["G"]["gMg_tol1e-06"])}
        r["line_Hg"], _ = boundary_gain(net, th, dH, L_star, ea, D, sgn, U_star)
        r["line_Gg"], _ = boundary_gain(net, th, dG, L_star, ea, D, sgn, U_star)
        r["line_g"], _ = boundary_gain(net, th, dg, L_star, ea, D, sgn, U_star)
        r["probe"] = run_method(net, th, D, L_star, U_star, f"probe:{e}", a.probe_steps, a.lr2, a.step_len / 3, prec=(lamH, VH))
        th_res["eps"][f"{e:g}"] = r
        print(f"[{tag}] eps {e:g}L*: pred_H {r['pred_H']:.4f} pred_G {r['pred_G']:.4f} | line H+g {r['line_Hg']:.4f} "
              f"G+g {r['line_Gg']:.4f} g {r['line_g']:.4f} | probe {r['probe']:.4f}  (U*={abs(U_star):.4f})", flush=True)
    (out / "theory.json").write_text(json.dumps(th_res))
    print(f"[{tag}] H lam [{th_res['H']['lam_min']:.2e}, {th_res['H']['lam_max']:.2e}] neg-mass {th_res['H']['neg_mass']:.3f} "
          f"G lam_max {th_res['G']['lam_max']:.3e} g^TG+g {th_res['G']['gMg_tol1e-06']:.3e} null-mass(G,1e-6) "
          f"{th_res['G']['null_mass_tol1e-06']:.3f} kappa_G {th_res['G']['kappa']:.3f}  ({time.time()-t0:.0f}s)", flush=True)

    # ---- methods
    log = out / "methods.jsonl"
    rec0 = {"variant": "theta*", "step": 0, "sel": metrics(net, th, D["sel"]), "test": metrics(net, th, D["te"])}
    with open(log, "a") as f: f.write(json.dumps(rec0) + "\n")
    for v in a.methods.split(","):
        run_method(net, th, D, L_star, U_star, v, a.steps2, a.lr2, a.step_len, prec=(lamH, VH), log=log)
    for lam in a.joint.split(","):
        thj = joint(net, D, a.seed, a.epochs, a.lr, float(lam), wd=a.wd, lbfgs_iters=a.lbfgs)
        with open(log, "a") as f:
            f.write(json.dumps({"variant": f"joint:{lam}", "step": 0, "sel": metrics(net, thj, D["sel"]),
                                "test": metrics(net, thj, D["te"])}) + "\n")
    print(f"[{tag}] done ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
