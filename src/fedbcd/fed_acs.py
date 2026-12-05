"""Federated ACS experiment: US states as clients (folktables 2018, white/Black, race removed from the inputs, EOD).

Phase 1 (shared by the post-hoc methods): FedAvg, local Adam, cosine LR over rounds, objective BCE + wd/2|th|^2.
Methods (test metrics on the union of the clients' test splits = the global population):
  fedbcd:eps[:m]   Fed-BCD (Algorithm 2) from the FedAvg model: every quantity is a secure sum of client terms;
                   m = number of clients sampled per round (Horvitz-Thompson weights n/m), default all.
  fedhardt:c       federated post-processing: group thresholds from summed score histograms (attribute at decision time).
  fairfed:beta     FairFed (Ezzeldin et al. 2023) from scratch: omega_i <- omega_i - beta (Delta_i - mean Delta),
                   Delta_i = |EOD_global - EOD_i(local data)| of the global model; undefined local EOD -> Delta_i = mean.
  fairfedrw:beta   FairFed + local reweighing (Kamiran & Calders) at each client, as recommended by its authors.
  fade:lam         FADE-OptW (Bendoukha et al. 2025) from scratch with SELF-reports (client model on its own fairness split).
  fadeorc:lam      same with ORACLE reports (client model on the union of the fairness splits; not deployable).
  locreg:lam       FedAvg from scratch, each client adds lam * U_i^2 (its local soft EOD, if both groups present).
Output: results/fed_acs/<tag>/log.jsonl (one record per method checkpoint).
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

from .acs import DEV, MLP, REG, metrics, soft_eod, task_loss
from .acs_baselines import hardt

ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------- data
def dirichlet_clients(s, K, alpha, seed, units=None):
    """FairFed-style heterogeneity: each sensitive group is spread over K clients with proportions ~ Dir(alpha).
    units (optional): assign whole units (e.g. celebrity ids) instead of rows; a unit's group = its majority s."""
    rng = np.random.default_rng(500 + seed)
    if units is None:
        units = np.arange(len(s))
    uid, inv = np.unique(units, return_inverse=True)
    us = (np.bincount(inv, weights=s, minlength=len(uid)) / np.bincount(inv, minlength=len(uid)) >= .5).astype(int)
    cu = np.empty(len(uid), dtype=np.int64)
    for g in (0, 1):
        idx = rng.permutation(np.flatnonzero(us == g))
        p = rng.dirichlet(alpha * np.ones(K))
        cu[idx] = np.repeat(np.arange(K), np.diff(np.round(np.cumsum(np.r_[0, p]) * len(idx)).astype(int)))
    return cu[inv]


def load_adult(seed, K=10, alpha=0.5):
    """Adult with a Dirichlet(alpha) partition into K clients."""
    import pandas as pd
    cols = ["age", "workclass", "fnlwgt", "education", "edu_num", "marital", "occupation", "relationship", "race", "sex",
            "cap_gain", "cap_loss", "hours", "country", "income"]
    d = pd.concat([pd.read_csv(ROOT / "data/adult" / f, names=cols, skipinitialspace=True, skiprows=k, na_values="?")
                   for f, k in (("adult.data", 0), ("adult.test", 1))]).dropna()
    y = d["income"].str.startswith(">50K").to_numpy().astype(np.int64)
    s = (d["sex"] == "Female").to_numpy().astype(np.int64)                      # sex removed from the inputs
    num = np.stack([d["age"], d["edu_num"], np.log1p(d["cap_gain"]), np.log1p(d["cap_loss"]), d["hours"]], 1).astype(np.float64)
    cats = [pd.factorize(d[c])[0] for c in ("workclass", "marital", "occupation", "relationship", "race", "country")]
    cid = dirichlet_clients(s, K, alpha, seed)
    return [f"c{k}" for k in range(K)], num, cats, y, s, cid


def load_celeba(seed, K=100, alpha=0.5, target="Attractive"):
    """CelebA CLIP features, whole celebrities per client, Dirichlet(alpha) partition."""
    D = torch.load(ROOT / "data/celeba_clip.pt", weights_only=False)
    A = D["attr"].numpy(); nm = D["names"]
    y = A[:, nm.index(target)].astype(np.int64)
    s = (~A[:, nm.index("Male")]).astype(np.int64)                               # s = female
    cid = dirichlet_clients(s, K, alpha, seed, units=D["celeb"].numpy())        # whole celebrities per client
    return [f"c{k}" for k in range(K)], D["X"].numpy().astype(np.float64), [], y, s, cid


BIOS_PROF = ["accountant", "architect", "attorney", "chiropractor", "comedian", "composer", "dentist", "dietitian", "dj",
             "filmmaker", "interior_designer", "journalist", "model", "nurse", "painter", "paralegal", "pastor",
             "personal_trainer", "photographer", "physician", "poet", "professor", "psychologist", "rapper",
             "software_engineer", "surgeon", "teacher", "yoga_teacher"]


def load_bios(seed, K=50, alpha=0.5, target="surgeon"):
    """Bias in Bios, frozen mpnet embeddings; one-vs-rest occupation; s = female; Dirichlet(alpha) over gender, K clients."""
    D = torch.load(ROOT / "data/bios_mpnet.pt", weights_only=False)
    y = (D["prof"].numpy() == BIOS_PROF.index(target)).astype(np.int64)
    s = D["gender"].numpy().astype(np.int64)
    cid = dirichlet_clients(s, K, alpha, seed)
    return [f"c{k}" for k in range(K)], D["X"].numpy().astype(np.float64), [], y, s, cid


def load_fed(task="income", seed=0, year="2018", K=None, alpha=0.5, target=None):
    """Federated splits of a task: per-client train / fairness / selection / test parts and their union."""
    if task in ("adult", "celeba", "bios"):
        kw = {"K": K} if K else {}
        if target: kw["target"] = target
        states, num, cats, y, s, cid = {"adult": load_adult, "celeba": load_celeba, "bios": load_bios}[task](seed, alpha=alpha, **kw)
        return _split(states, num, cats, y, s, cid, seed)
    from folktables import ACSDataSource, ACSEmployment, ACSIncome, ACSPublicCoverage
    from folktables.load_acs import state_list
    T_ = {"income": ACSIncome, "employment": ACSEmployment, "pubcov": ACSPublicCoverage}[task]
    ds = ACSDataSource(survey_year=year, horizon="1-Year", survey="person", root_dir=str(ROOT / "data/acs"))
    f = T_.features
    Xs, ys, cs = [], [], []
    states = [s for s in state_list if s != "PR"]
    for ci, st in enumerate(states):
        X, y, _ = T_.df_to_numpy(ds.get_data(states=[st], download=True))
        keep = np.isin(X[:, f.index("RAC1P")], (1, 2))
        Xs.append(X[keep]); ys.append(y[keep]); cs.append(np.full(keep.sum(), ci))
    X, y, cid = np.concatenate(Xs), np.concatenate(ys).astype(np.int64), np.concatenate(cs)
    col = lambda n: X[:, f.index(n)]
    s = (col("RAC1P") == 2).astype(np.int64)
    other = [(col("SEX") == 2).astype(int)]
    if task == "income":
        num = np.stack([col("AGEP"), col("WKHP"), col("SCHL")], 1).astype(np.float64)
        occ = (col("OCCP") // 100).astype(int)
        pob = col("POBP").astype(int); pob = np.where(pob < 100, 0, pob // 100)
        cats = [col("COW").astype(int), col("MAR").astype(int), col("RELP").astype(int), occ, pob] + other
    elif task == "pubcov":   # ST dropped (clients are states); PINCP signed-log scaled
        pinc = col("PINCP").astype(np.float64)
        num = np.stack([col("AGEP"), col("SCHL"), np.sign(pinc) * np.log1p(np.abs(pinc))], 1).astype(np.float64)
        cats = [col(c).astype(int) for c in ("MAR", "DIS", "ESP", "CIT", "MIG", "MIL", "ANC", "NATIVITY",
                                             "DEAR", "DEYE", "DREM", "ESR", "FER")] + other
    else:
        num = np.stack([col("AGEP"), col("SCHL")], 1).astype(np.float64)
        cats = [col(c).astype(int) for c in ("MAR", "RELP", "DIS", "ESP", "CIT", "MIG", "MIL", "ANC", "NATIVITY",
                                             "DEAR", "DEYE", "DREM")] + other
    return _split(states, num, cats, y, s, cid, seed)


def _split(states, num, cats, y, s, cid, seed):
    """One-hot encode, standardize and split every client stratified on (s, y)."""
    oh = [np.eye(len(np.unique(c)), dtype=np.float32)[np.searchsorted(np.unique(c), c)] for c in cats]
    # per-client stratified split on (s, y)
    part = np.empty(len(y), dtype=np.int8)        # 0 tr, 1 fd, 2 sel, 3 te
    for c in range(len(states)):
        rng = np.random.default_rng(1000 + 97 * seed + c)
        for a in (0, 1):
            for b in (0, 1):
                idx = rng.permutation(np.flatnonzero((cid == c) & (s == a) & (y == b)))
                n = len(idx); k = np.cumsum([0, int(round(.6 * n)), int(round(.1 * n)), int(round(.1 * n))])
                part[idx[k[0]:k[1]]] = 0; part[idx[k[1]:k[2]]] = 1; part[idx[k[2]:k[3]]] = 2; part[idx[k[3]:]] = 3
    mu, sd = num[part == 0].mean(0), num[part == 0].std(0); sd = np.where(sd > 1e-4, sd, 1.0)   # (near-)constant columns
    Xf = np.concatenate([((num - mu) / sd).astype(np.float32)] + oh, 1)
    T = lambda a: torch.tensor(a, device=DEV)
    names = ("tr", "fd", "sel", "te")
    clients = []
    for c in range(len(states)):
        clients.append({nm: (T(Xf[(cid == c) & (part == k)]), T(y[(cid == c) & (part == k)]), T(s[(cid == c) & (part == k)]))
                        for k, nm in enumerate(names)})
    union = {nm: (T(Xf[part == k]), T(y[part == k]), T(s[part == k])) for k, nm in enumerate(names)}
    return states, clients, union


# ---------------------------------------------------------------- FL primitives
def reweigh(D):
    """Kamiran & Calders (2012) reweighing on a client's own data: w(s,y) = P(s) P(y) / P(s,y)."""
    X, y, s = D
    w = torch.ones(len(y), device=DEV)
    for a in (0, 1):
        for b in (0, 1):
            c = (s == a) & (y == b)
            if c.any():
                w[c] = (s == a).float().mean() * (y == b).float().mean() / c.float().mean()
    return w


def local_train(net, th0, D, epochs, lr, bs, gen, extra=None, sw=None, steps=None):
    """steps (review 10, post-hoc fine-tuning baselines): a fixed number of minibatch steps instead of `epochs` epochs."""
    th = th0.clone().requires_grad_(True)
    opt = torch.optim.Adam([th], lr=lr, weight_decay=REG["wd"])
    X, y, s = D; n = len(y)
    if n == 0:
        return th0.clone()
    for _ in range(epochs if steps is None else 1):
        perm = torch.randperm(n, device=DEV, generator=gen)
        if steps is not None:
            perm = torch.randint(0, n, (steps * min(bs, n),), device=DEV, generator=gen)
        nb = max(1, n // bs) if steps is None else steps
        for i in range(nb):
            b = perm[i * bs:(i + 1) * bs] if steps is None else perm[i * min(bs, n):(i + 1) * min(bs, n)]
            if sw is None:
                loss = task_loss(net, th, (X[b], y[b], s[b]))
            else:
                loss = (sw[b] * F.binary_cross_entropy_with_logits(net.logits(th, X[b]), y[b].float(), reduction="none")).mean()
            if extra is not None:
                loss = loss + extra(th)
            opt.zero_grad(); loss.backward(); opt.step()
    return th.detach()


def local_eod(net, th, D, soft=False):
    """Local EOD of a model on a client's data; None if a group has no positives there."""
    X, y, s = D
    f, m = (s == 1) & (y == 1), (s == 0) & (y == 1)
    if f.sum() == 0 or m.sum() == 0:
        return None
    with torch.no_grad():
        p = torch.sigmoid(net.logits(th, X))
    v = p if soft else (p >= .5).float()
    return float(v[f].mean() - v[m].mean())


def fade_weights(f, w0, lam):
    """FADE-OptW (copied from src/fedlora/fl.py): min_w (sum_i w_i f_i)^2 + lam ||w - w0||^2 on the simplex; None -> 0."""
    from scipy.optimize import minimize
    f = np.array([0.0 if v is None else v for v in f], dtype=np.float64)
    n = len(f)
    obj = lambda w: float(w @ f) ** 2 + lam * float(((w - w0) ** 2).sum())
    jac = lambda w: 2 * float(w @ f) * f + 2 * lam * (w - w0)
    res = minimize(obj, w0, jac=jac, method="SLSQP", bounds=[(0, 1)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(n)}])
    w = np.clip(res.x, 0, None)
    return w / w.sum()


def fl_train(net, clients, union, a, mode="fedavg", par=None, log=None, tag="", cb=None):
    """FedAvg-style training from scratch with an aggregation-weight rule (fedavg / fairfed / fade / fadeorc / locreg).
    cb(round, theta) is called after every round (review 2, W4: checkpoint selection for the baselines)."""
    gen = torch.Generator(device=DEV).manual_seed(a.seed)
    th = net.init(a.seed)
    nk = np.array([len(c["tr"][1]) for c in clients], dtype=np.float64); w0 = nk / nk.sum()
    omega = w0.copy()
    if mode == "fedfb":   # one-time secure sums of the global cell counts on the training data
        n_ = float(sum(len(c["tr"][1]) for c in clients))
        n11 = float(sum(int(((c["tr"][1] == 1) & (c["tr"][2] == 1)).sum()) for c in clients))
        n10 = float(sum(int(((c["tr"][1] == 1) & (c["tr"][2] == 0)).sum()) for c in clients))
        n1 = n11 + n10; lam_fb = n11 / n_                       # Alg. 3: lambda_a initialized at n_{1,a} / n
    for r in range(a.rounds):
        lr = a.lr * 0.5 * (1 + math.cos(math.pi * r / a.rounds))
        w = w0
        if mode == "fedfb":
            # mu = L_{1,1} - L_{1,0}: global mean CE on positives of each group (SecAgg of per-client loss sums); update every round (k = 1)
            with torch.no_grad():
                S1 = S0 = 0.0
                for c in clients:
                    X_, y_, s_ = c["tr"]
                    if len(y_) == 0: continue
                    l_ = F.binary_cross_entropy_with_logits(net.logits(th, X_), y_.float(), reduction="none")
                    S1 += float(l_[(y_ == 1) & (s_ == 1)].sum()); S0 += float(l_[(y_ == 1) & (s_ == 0)].sum())
                mu = S1 / max(n11, 1) - S0 / max(n10, 1)
            if r > 0 and mu != 0:
                lam_fb = float(np.clip(lam_fb + par * np.sign(mu), 0.0, n1 / n_))   # alpha mu / ||mu|| with A = 2, projected on Lambda
            for c in clients:   # local objective lam L_{1,1} + (n_1/n - lam) L_{1,0} + n_0/n L_{0,*} as per-sample weights (global counts)
                X_, y_, s_ = c["tr"]; sw_ = torch.ones(len(y_), device=DEV)
                sw_[(y_ == 1) & (s_ == 1)] = lam_fb * n_ / max(n11, 1); sw_[(y_ == 1) & (s_ == 0)] = (n1 / n_ - lam_fb) * n_ / max(n10, 1)
                c["_fb"] = sw_
        if mode in ("fairfed", "fairfedrw"):
            Fg = local_eod(net, th, union["tr"])
            Fl = [local_eod(net, th, c["tr"]) for c in clients]
            Dl = np.array([abs(Fg - v) if v is not None else np.nan for v in Fl])
            Dl = np.where(np.isnan(Dl), np.nanmean(Dl), Dl)
            omega = np.clip(omega - par * (Dl - Dl.mean()), 0, None); omega = omega / omega.sum()
            w = omega
        thetas = []
        for c in clients:
            extra = None
            if mode == "locreg":
                Xf_, yf_, sf_ = c["fd"]
                if ((sf_ == 1) & (yf_ == 1)).any() and ((sf_ == 0) & (yf_ == 1)).any():
                    extra = lambda t, D=c["fd"]: par * soft_eod(net, t, D) ** 2
            sw = c.setdefault("_rw", reweigh(c["tr"])) if mode == "fairfedrw" else (c["_fb"] if mode == "fedfb" else None)
            thetas.append(local_train(net, th, c["tr"], a.local_epochs, lr, a.bs, gen, extra, sw))
        if mode in ("fade", "fadeorc"):
            src = [(c["fd"] if mode == "fade" else union["fd"]) for c in clients]
            f = [local_eod(net, t_, D_) for t_, D_ in zip(thetas, src)]
            w = fade_weights(f, w0, par)
        th = sum(float(wi) * t_ for wi, t_ in zip(w, thetas))
        if cb is not None: cb(r + 1, th)
    if mode == "fedfb":
        print(f"  fedfb alpha {par}: final lambda {lam_fb:.4f} (init {n11 / n_:.4f}, max {n1 / n_:.4f})", flush=True)
    return th


def fedft(net, th0, clients, union, lam, a, mode, log=None, variant="", steps=10, lr=1e-3, rounds=300, ckpts=(80, 150, 230, 300)):
    """Review 10: post-hoc federated fine-tuning from theta* with FedAvg-style LOCAL steps (Adam, `steps` minibatches per round,
    aggregation weights n_i/N), objective task loss + lam U^2.
    mode "loc":  client i penalizes its own local soft gap U_i^2 (clients missing a group use the task loss only), i.e., the local
                 penalty of Table 2 run post hoc.
    mode "glob": client i uses its share of the POOLED gap gradient. The server broadcasts U_t (one secure sum of the per-cell prediction
                 sums), and client i minimizes L_i + (N/n_i) 2 lam U_t (S^i_11/N_11 - S^i_01/N_01), whose n_i/N-weighted gradient at
                 theta_t equals grad(L + lam U^2). Messages: the model (+ 2 scalars), i.e., Fed-BCD's estimator with local steps.
    Checkpoints are certified like the penalty rule (exact full sum of the guard loss, kept iff <= 1.3 L* in main_table)."""
    gen = torch.Generator(device=DEV).manual_seed(a.seed + 11)
    N11 = sum(int(((c["fd"][2] == 1) & (c["fd"][1] == 1)).sum()) for c in clients)
    N01 = sum(int(((c["fd"][2] == 0) & (c["fd"][1] == 1)).sum()) for c in clients)
    nk = np.array([len(c["tr"][1]) for c in clients], dtype=np.float64); NG = nk.sum(); w0 = nk / NG

    def glob(th):   # exact full secure sums: pooled soft gap, guard loss (incl. weight decay), guard accuracy
        S11 = S01 = LG = AC = 0.0
        for c in clients:
            Xf_, yf_, sf_ = c["fd"]
            p = torch.sigmoid(net.logits(th, Xf_)); S11 += float(p[(sf_ == 1) & (yf_ == 1)].sum()); S01 += float(p[(sf_ == 0) & (yf_ == 1)].sum())
            Xt, yt, _ = c["tr"]
            if len(yt):
                zt = net.logits(th, Xt); LG += float(F.binary_cross_entropy_with_logits(zt, yt.float(), reduction="sum"))
                AC += float(((zt > 0).float() == yt.float()).sum())
        return S11 / N11 - S01 / N01, LG / NG + 0.5 * REG["wd"] * float(th @ th), AC / NG

    with torch.no_grad():
        U_star, L_star, A_star = glob(th0)
    th = th0.clone(); recs = []; U_t = U_star
    for t in range(1, rounds + 1):
        thetas = []
        for i, c in enumerate(clients):
            Xf_, yf_, sf_ = c["fd"]; f1, f0 = (sf_ == 1) & (yf_ == 1), (sf_ == 0) & (yf_ == 1)
            extra = None
            if mode == "loc":
                if f1.any() and f0.any():
                    extra = lambda t_, D=c["fd"]: lam * soft_eod(net, t_, D) ** 2
            elif f1.any() or f0.any():
                coef = (NG / nk[i]) * 2 * lam * U_t
                def extra(t_, X=Xf_, f1=f1, f0=f0, coef=coef):
                    p_ = torch.sigmoid(net.logits(t_, X)); return coef * (p_[f1].sum() / N11 - p_[f0].sum() / N01)
            thetas.append(local_train(net, th, c["tr"], 1, lr, a.bs, gen, extra, None, steps=steps))
        th = sum(float(wi) * t_ for wi, t_ in zip(w0, thetas))
        with torch.no_grad():
            if mode == "glob" or t in ckpts:
                U_t, L_c, A_c = glob(th)
        if t in ckpts:
            recs.append({"method": variant, "round": t, "U_fd": U_t, "L": L_c, "L_cert": L_c, "U_cert": U_t, "L_star": L_star,
                         "A_cert": A_c, "A_star": A_star, "sel": metrics(net, th, union["sel"]), "test": metrics(net, th, union["te"])})
    if log:
        with open(log, "a") as fh:
            for r_ in recs: fh.write(json.dumps(r_) + "\n")
    return th


def fedbcd(net, th0, clients, union, eps, a, m=None, log=None, variant="", pen=None, mode="switch", rho=1.0, beta=0.05):
    """Algorithm 2. Every aggregate is a (Horvitz-Thompson weighted) sum of client terms.
    pen = lambda: ablation without the basin (W2 of the review), d = grad(L_gd + lambda U^2) from the same global sums at every round,
    no switching, no slack (eps is ignored except for the record).
    mode (review W2 follow-up): "switch" = Algorithm 2; "split" = same switching rule with separate server-Adam states for fairness and
    restore steps; "dual" = joint step d = grad U^2 + lam grad L with dual ascent lam <- max(0, lam + rho (L - (1+eps)L*) / L*);
    "fedfair" / "fedfairsgd" (review W3) = FedFair (Chu et al. 2021): Lagrangian of min L s.t. |mean_i D_i| <= eps, D_i = client i's LOCAL
    gap of mean CE on positives (s=1 minus s=0) on its training data (clients missing a cell are left out of the mean), AGP updates
    d = grad L + (la - lb) grad Dbar, la <- max((1 - g b) la + b Dbar - b eps, 0), lb <- max((1 - g b) lb - b Dbar - b eps, 0), g = .001;
    "fedfair" uses our server Adam, "fedfairsgd" the paper's plain step alpha = .05.
    "dualacc" = same joint step, constraint on guard ACCURACY (secure count of correct guard predictions): A >= A* - eps,
    lam <- max(0, lam + rho (A* - eps - A))."""
    n = len(clients)
    rng = np.random.default_rng(a.seed + 5)
    # one-time secure sums: fairness-split cell counts and guard sizes
    N11 = sum(int(((c["fd"][2] == 1) & (c["fd"][1] == 1)).sum()) for c in clients)
    N01 = sum(int(((c["fd"][2] == 0) & (c["fd"][1] == 1)).sum()) for c in clients)
    NG = sum(len(c["tr"][1]) for c in clients)
    pi = np.array([len(c["tr"][1]) for c in clients], dtype=np.float64); pi = pi / pi.sum()

    def sums(th, idx, w):
        """Weighted secure sum over clients idx (weights w[i]) of (S_11, S_01, guard-loss sum), differentiable."""
        S11 = S01 = LG = AC = 0.0
        for i, w in zip(idx, w):
            Xf_, yf_, sf_ = clients[i]["fd"]
            p = torch.sigmoid(net.logits(th, Xf_))
            S11 = S11 + w * p[(sf_ == 1) & (yf_ == 1)].sum()
            S01 = S01 + w * p[(sf_ == 0) & (yf_ == 1)].sum()
            Xt, yt, _ = clients[i]["tr"]
            if len(yt):
                zt = net.logits(th, Xt)
                LG = LG + w * F.binary_cross_entropy_with_logits(zt, yt.float(), reduction="sum")
                AC = AC + w * float(((zt.detach() > 0).float() == yt.float()).sum())
        return S11 / N11 - S01 / N01, LG / NG + 0.5 * REG["wd"] * (th @ th), AC / NG

    with torch.no_grad():
        U_star, L_star, A_star = (float(v) for v in sums(th0, list(range(n)), [1.0] * n))
    c_abs = (1 + eps) * L_star
    th = th0.clone().requires_grad_(True)
    opt = torch.optim.Adam([th], lr=a.lr2, betas=(getattr(a, "beta1", 0.9), 0.999))
    opt_r = torch.optim.Adam([th], lr=a.lr2, betas=(getattr(a, "beta1", 0.9), 0.999)) if mode == "split" else opt
    U_prev = U_star; n_restore = 0; lam = 0.0; la = lb = 0.0
    if mode == "fedfairsgd":
        opt = opt_r = torch.optim.SGD([th], lr=0.05)

    def dbar(th):
        Ds = []
        for c in clients:
            X_, y_, s_ = c["tr"]; f1, f0 = (y_ == 1) & (s_ == 1), (y_ == 1) & (s_ == 0)
            if f1.any() and f0.any():
                l_ = F.binary_cross_entropy_with_logits(net.logits(th, X_), y_.float(), reduction="none"); Ds.append(l_[f1].mean() - l_[f0].mean())
        return sum(Ds) / len(Ds)

    def uloc(th):   # review 2: FedFair-style estimator of the SAME soft gap, mean of the clients' local gaps (clients missing a cell left out)
        Us = []
        for c in clients:
            X_, y_, s_ = c["fd"]; f1, f0 = (y_ == 1) & (s_ == 1), (y_ == 1) & (s_ == 0)
            if f1.any() and f0.any():
                p_ = torch.sigmoid(net.logits(th, X_)); Us.append(p_[f1].mean() - p_[f0].mean())
        return sum(Us) / len(Us)
    recs = []
    for t in range(1, a.rounds2 + 1):
        if m is None:
            idx, w = list(range(n)), [1.0] * n
        else:   # probability-proportional-to-size sampling with replacement, Hansen-Hurwitz weights 1/(m pi_i)
            idx = rng.choice(n, m, replace=True, p=pi)
            w = [1.0 / (m * pi[i]) for i in idx]
        U, L, A = sums(th, idx, w); use = opt
        if mode in ("fedfair", "fedfairsgd"):
            Db = dbar(th); g_ = 0.001
            d = torch.autograd.grad(L + (la - lb) * Db, th)[0]; Dv = float(Db)
            la, lb = max((1 - g_ * beta) * la + beta * Dv - beta * eps, 0.0), max((1 - g_ * beta) * lb - beta * Dv - beta * eps, 0.0)
            lam = la - lb
        elif mode in ("dual", "dualacc"):
            gU = torch.autograd.grad(U * U, th, retain_graph=True)[0]; gL = torch.autograd.grad(L, th)[0]
            d = gU + lam * gL
            viol = (float(L) - c_abs) / L_star if mode == "dual" else (A_star - eps) - float(A)
            lam = max(0.0, lam + rho * viol); n_restore += int(viol > 0)
        elif pen is not None and mode == "penloc":   # penalty rule on the averaged-local-gap estimator instead of the pooled gap
            Ul = uloc(th); d = torch.autograd.grad(L + pen * Ul * Ul, th)[0]
        elif pen is not None:
            d = torch.autograd.grad(L + pen * U * U, th)[0]
        elif float(L) > c_abs:
            d = torch.autograd.grad(L, th)[0]; n_restore += 1; use = opt_r
        else:
            d = 2 * U_prev * torch.autograd.grad(U, th)[0]
        U_prev = float(U)
        if getattr(a, "lr2_sched", "const") == "cos":   # cosine-decayed server step (overshoot ablation)
            for o_ in {opt, opt_r}:
                for g_ in o_.param_groups: g_["lr"] = a.lr2 * 0.5 * (1 + math.cos(math.pi * (t - 1) / a.rounds2))
        th.grad = d; use.step(); th.grad = None
        if t % a.eval_every == 0 or t == a.rounds2:
            with torch.no_grad():   # certification: full-participation secure sum of the guard loss AT the checkpoint
                U_cert, L_cert, A_cert = (float(v) for v in sums(th, list(range(n)), [1.0] * n))
                if getattr(a, "save_ckpts", False) and log:
                    (Path(log).parent / "ckpts").mkdir(exist_ok=True); torch.save(th.detach().cpu(), Path(log).parent / "ckpts" / f"{variant}_{t}.pt")
                recs.append({"method": variant, "round": t, "n_restore": n_restore, "U_fd": float(U), "L": float(L),
                             "L_cert": L_cert, "U_cert": U_cert, "L_star": L_star, "A_cert": A_cert, "A_star": A_star, "lam": lam,
                             "sel": metrics(net, th, union["sel"]), "test": metrics(net, th, union["te"])})
    if log:
        with open(log, "a") as fh:
            for r_ in recs: fh.write(json.dumps(r_) + "\n")
    return th.detach()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="income", choices=["income", "employment", "pubcov", "adult", "celeba", "bios"])
    ap.add_argument("--clients", type=int, default=None)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--target", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hidden", default="32,32")
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--local-epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--rounds2", type=int, default=600)
    ap.add_argument("--lr2", type=float, default=1e-3)
    ap.add_argument("--beta1", type=float, default=0.9, help="server Adam beta1 for Fed-BCD")
    ap.add_argument("--lr2-sched", default="const", choices=["const", "cos"])
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--methods", default="fedbcd:0.01,fedbcd:0.03,fedbcd:0.1,fedbcd:0.3,fedbcd:0.03:10,fedbcd:0.1:10,"
                                         "fedhardt:0.005,fedhardt:0.01,fedhardt:0.02,fedhardt:0.05,"
                                         "fairfed:0.1,fairfed:0.5,fairfed:1,fairfedrw:0.5,fairfedrw:1,fade:0.01,fade:0.1,fadeorc:0.01,fadeorc:0.1,"
                                         "locreg:1,locreg:10,locreg:100")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--ckpt-every", type=int, default=0, help="baselines: also log sel/test metrics every k rounds (review 2, W4)")
    ap.add_argument("--save-theta-at", type=int, default=0, help="review 7: baselines save their parameters at this round -> theta_start.pt (Fed-BCD from FedFB)")
    ap.add_argument("--ft-steps", type=int, default=10, help="review 10: local Adam steps per round of ftloc/ftglob")
    ap.add_argument("--ft-lr", type=float, default=1e-3, help="review 10: local Adam step of ftloc/ftglob")
    ap.add_argument("--save-ckpts", action="store_true", help="Fed-BCD: save the parameters of every logged checkpoint (hybrid baseline)")
    a = ap.parse_args()
    REG["wd"] = a.wd
    tag = a.tag or f"{a.task}_s{a.seed}"
    out = ROOT / "results" / "fed_acs" / tag; out.mkdir(parents=True, exist_ok=True)
    log = out / "log.jsonl"
    done = set()
    if log.exists():
        done = {json.loads(l)["method"] for l in open(log)}
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))
    t0 = time.time()
    states, clients, union = load_fed(a.task, a.seed, K=a.clients, alpha=a.alpha, target=a.target)
    h = tuple(int(x) for x in a.hidden.split(","))
    net = MLP(union["tr"][0].shape[1], h)
    cnt = [(int(((c["fd"][2] == 1) & (c["fd"][1] == 1)).sum()), len(c["tr"][1])) for c in clients]
    print(f"[{tag}] {len(clients)} clients, train {len(union['tr'][1])}, d={union['tr'][0].shape[1]}; "
          f"clients with <5 Black positives in their fairness split: {sum(1 for x, _ in cnt if x < 5)}  ({time.time()-t0:.0f}s)", flush=True)

    def write(method, th, extra=None):
        with open(log, "a") as fh:
            fh.write(json.dumps({"method": method, "round": -1, "sel": metrics(net, th, union["sel"]),
                                 "test": metrics(net, th, union["te"]), **(extra or {})}) + "\n")

    ck = out / "theta_fedavg.pt"
    if ck.exists():
        th_star = torch.load(ck, weights_only=True).to(DEV)
    else:
        th_star = fl_train(net, clients, union, a, "fedavg")
        torch.save(th_star.cpu(), ck)
    if "fedavg" not in done:
        write("fedavg", th_star)
    print(f"[{tag}] FedAvg: test {metrics(net, th_star, union['te'])}  ({time.time()-t0:.0f}s)", flush=True)

    with torch.no_grad():
        P = {k: torch.sigmoid(net.logits(th_star, union[k][0])).cpu().numpy() for k in ("fd", "sel", "te")}
    Y = {k: union[k][1].cpu().numpy() for k in union}; S = {k: union[k][2].cpu().numpy() for k in union}
    for meth in a.methods.split(","):
        if meth in done:
            continue
        parts = meth.split(":"); base, par = parts[0], float(parts[1])
        t1 = time.time()
        if base == "fedbcd":
            m = int(parts[2]) if len(parts) > 2 else None
            fedbcd(net, th_star, clients, union, par, a, m=m, log=log, variant=meth)
            rec = None
        elif base == "fedpen":   # global-penalty fine-tuning from theta* (same sums as Fed-BCD, no basin)
            m = int(parts[2]) if len(parts) > 2 else None
            fedbcd(net, th_star, clients, union, 0.0, a, m=m, log=log, variant=meth, pen=par)
            rec = None
        elif base == "fedpenloc":   # review 2: penalty rule with the averaged local gap (FedFair's estimator) instead of the pooled gap
            fedbcd(net, th_star, clients, union, 0.0, a, log=log, variant=meth, pen=par, mode="penloc")
            rec = None
        elif base in ("fedfair", "fedfairsgd"):   # W3: FedFair warm-started from theta*; parts[2] = dual step beta
            fedbcd(net, th_star, clients, union, par, a, log=log, variant=meth, mode=base, beta=float(parts[2]) if len(parts) > 2 else 0.05)
            rec = None
        elif base in ("fedsplit", "feddual", "feddualacc"):   # W2 follow-up optimizers (full participation; parts[2] = rho)
            mode = {"fedsplit": "split", "feddual": "dual", "feddualacc": "dualacc"}[base]
            fedbcd(net, th_star, clients, union, par, a, log=log, variant=meth, mode=mode, rho=float(parts[2]) if len(parts) > 2 else 1.0)
            rec = None
        elif base in ("ftloc", "ftglob"):   # review 10: post-hoc federated fine-tuning with local steps (local or pooled gap)
            fedft(net, th_star, clients, union, par, a, base[2:], log=log, variant=meth, steps=a.ft_steps, lr=a.ft_lr, rounds=a.rounds2)
            rec = None
        elif base == "fedhardt":
            from .acs_baselines import expected_metrics
            (_, mte), = hardt(P["fd"], Y["fd"], S["fd"], P["te"], Y["te"], S["te"], [par])
            (_, msel), = hardt(P["fd"], Y["fd"], S["fd"], P["sel"], Y["sel"], S["sel"], [par])
            with open(log, "a") as fh:
                fh.write(json.dumps({"method": meth, "round": -1, "sel": msel, "test": mte}) + "\n")
            rec = mte
        else:
            def cb(r_, th_, meth=meth):
                if a.save_theta_at and r_ == a.save_theta_at: torch.save(th_.detach().cpu(), out / "theta_start.pt")
                if a.ckpt_every and r_ % a.ckpt_every == 0:
                    with open(log, "a") as fh:
                        fh.write(json.dumps({"method": meth, "round": r_, "sel": metrics(net, th_, union["sel"]),
                                             "test": metrics(net, th_, union["te"])}) + "\n")
            th = fl_train(net, clients, union, a, base, par, cb=cb)
            write(meth, th); rec = metrics(net, th, union["te"])
        last = rec if rec is not None else json.loads(open(log).readlines()[-1])["test"]
        print(f"[{tag}] {meth}: test acc {last['acc']:.4f} EOD {last['EOD']:+.3f}  ({(time.time()-t1)/60:.1f} min)", flush=True)
    print(f"[{tag}] done ({(time.time()-t0)/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
