"""Fed-BCD over threshold-FHE aggregation (OpenFHE BFV, exact fixed-point sums), with noise-flooded multiparty decryption.
(OpenFHE disables NOISE_FLOODING_MULTIPARTY for CKKS, so threshold CKKS partial decryptions would not be flooded.)

Each round every client encrypts its message m_i = (U_i, L_i, grad U_i, grad L_i) under the joint public key; the server adds the
ciphertexts (depth 0); every client returns a partial decryption; the server fuses them and obtains only the sum.
  --mode exact   : full encrypted Fed-BCD run, compared with the same run aggregated in plaintext (same client code path)
  --mode bench   : per-round costs for a model size d and n clients (no training)
Run with PYTHONPATH=extern/pyfhe (openfhe-python 1.5.1).
"""
from __future__ import annotations

import openfhe as fhe  # first: its libstdc++ must load before torch/anaconda's
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------- threshold BFV (exact sums of fixed-point messages)
def _is_prime(n):
    """Deterministic Miller-Rabin primality test for 64-bit integers."""
    if n < 2: return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0: return n == p
    d, r = n - 1, 0
    while d % 2 == 0: d //= 2; r += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        x = pow(a, d, n)
        if x in (1, n - 1): continue
        for _ in range(r - 1):
            x = pow(x, 2, n)
            if x == n - 1: break
        else: return False
    return True


def batching_prime(bits, ring):
    """Largest prime t < 2^bits with t = 1 mod 2*ring (needed for SIMD packing)."""
    m = 2 * ring
    t = ((1 << bits) // m) * m + 1
    while not _is_prime(t): t -= m
    return t


class ThresholdHE:
    """n-out-of-n threshold BFV (OpenFHE) with NOISE_FLOODING_MULTIPARTY partial decryptions.
    Real messages are quantized to fixed point (frac_bits); sums are exact modulo t."""
    def __init__(self, n_parties, ring_log=15, t_bits=48, frac_bits=30):
        p = fhe.CCParamsBFVRNS()
        p.SetRingDim(1 << ring_log)
        p.SetPlaintextModulus(batching_prime(t_bits, 1 << ring_log))
        p.SetMultiplicativeDepth(1)
        p.SetSecurityLevel(fhe.SecurityLevel.HEStd_128_classic)
        p.SetMultipartyMode(fhe.MultipartyMode.NOISE_FLOODING_MULTIPARTY)
        p.SetThresholdNumOfParties(max(n_parties, 2))
        cc = fhe.GenCryptoContext(p)
        for f in (fhe.PKESchemeFeature.PKE, fhe.PKESchemeFeature.KEYSWITCH, fhe.PKESchemeFeature.LEVELEDSHE,
                  fhe.PKESchemeFeature.MULTIPARTY):
            cc.Enable(f)
        self.cc, self.ring = cc, cc.GetRingDimension()
        self.slots, self.t, self.q = self.ring, cc.GetPlaintextModulus(), 1 << frac_bits
        t = time.time()
        kps = [cc.KeyGen()]
        for _ in range(1, n_parties):
            kps.append(cc.MultipartyKeyGen(kps[-1].publicKey))
        self.keygen_s = time.time() - t
        self.kps, self.pk = kps, kps[-1].publicKey

    def n_ct(self, length):
        """Number of ciphertexts needed for a vector of this length."""
        return math.ceil(length / self.slots)

    def encrypt(self, v):
        """Fixed-point encode and encrypt a vector under the joint public key."""
        z = np.rint(np.asarray(v, dtype=np.float64) * self.q).astype(np.int64)
        assert np.abs(z).max() < self.t // (2 * 1024), "fixed-point overflow risk"
        return [self.cc.Encrypt(self.pk, self.cc.MakePackedPlaintext(z[i:i + self.slots].tolist()))
                for i in range(0, len(z), self.slots)]

    def add(self, cts_per_client):
        """Homomorphic sum of the clients' ciphertexts."""
        acc = list(cts_per_client[0])
        for cts in cts_per_client[1:]:
            for k, c in enumerate(cts):
                acc[k] = self.cc.EvalAdd(acc[k], c)
        return acc

    def partial(self, i, cts):
        """Partial decryption by party i (threshold BFV)."""
        sk = self.kps[i].secretKey
        return self.cc.MultipartyDecryptLead(cts, sk) if i == 0 else self.cc.MultipartyDecryptMain(cts, sk)

    def fuse(self, partials, length):
        """Fuse the partial decryptions and decode the fixed-point sum."""
        out = []
        for k in range(len(partials[0])):
            pt = self.cc.MultipartyDecryptFusion([p[k] for p in partials])
            m = min(self.slots, length - k * self.slots)
            pt.SetLength(m)
            out.append(np.array(pt.GetPackedValue()[:m], dtype=np.float64) / self.q)
        return np.concatenate(out)

    def ct_bytes(self, ct):
        """Serialized size of a ciphertext in bytes."""
        for fmt in ("BINARY",):
            try:
                return len(fhe.Serialize(ct, getattr(fhe, fmt)))
            except Exception:
                pass
        return None


# ---------------------------------------------------------------- Fed-BCD with explicit per-client messages
def client_message(net, th, c, N11, N01, NG, w=1.0):
    """m_i = (U_i, L_i, grad U_i, grad L_i): additive shares of the global gap and guard loss (wd term added by the server)."""
    from ..fedbcd.acs import REG  # noqa
    th = th.detach().requires_grad_(True)
    Xf, yf, sf = c["fd"]
    p = torch.sigmoid(net.logits(th, Xf))
    Ui = p[(sf == 1) & (yf == 1)].sum() / N11 - p[(sf == 0) & (yf == 1)].sum() / N01
    Xt, yt, _ = c["tr"]
    Li = F.binary_cross_entropy_with_logits(net.logits(th, Xt), yt.float(), reduction="sum") / NG
    gU, = torch.autograd.grad(Ui, th, retain_graph=False)
    gL, = torch.autograd.grad(Li, th)
    return w * torch.cat([Ui.detach().view(1), Li.detach().view(1), gU, gL]).double().cpu().numpy()


def fedbcd_msgs(net, th0, clients, union, eps, lr2, rounds, wd, agg, every=10):
    """Fed-BCD (full participation) where the only cross-client operation is agg(list of client vectors) -> sum."""
    from ..fedbcd.acs import metrics
    N11 = sum(int(((c["fd"][2] == 1) & (c["fd"][1] == 1)).sum()) for c in clients)
    N01 = sum(int(((c["fd"][2] == 0) & (c["fd"][1] == 1)).sum()) for c in clients)
    NG = sum(len(c["tr"][1]) for c in clients)
    d = th0.numel()
    th = th0.clone().requires_grad_(True)
    opt = torch.optim.Adam([th], lr=lr2)
    tot = agg([client_message(net, th0, c, N11, N01, NG) for c in clients])
    L_star = tot[1] + 0.5 * wd * float(th0 @ th0); U_prev = tot[0]
    recs = []
    for t in range(1, rounds + 1):
        tot = agg([client_message(net, th.detach(), c, N11, N01, NG) for c in clients])
        U, L = tot[0], tot[1] + 0.5 * wd * float(th.detach() @ th.detach())
        gU = torch.tensor(tot[2:2 + d], dtype=torch.float32, device=th.device)
        gL = torch.tensor(tot[2 + d:], dtype=torch.float32, device=th.device) + wd * th.detach()
        dvec = gL if L > (1 + eps) * L_star else 2 * U_prev * gU
        U_prev = U
        th.grad = dvec; opt.step(); opt.zero_grad()
        if t % every == 0 or t == rounds:
            with torch.no_grad():
                recs.append({"round": t, "U": float(U), "L": float(L), "sel": metrics(net, th, union["sel"]),
                             "test": metrics(net, th, union["te"])})
    return th.detach(), recs


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["exact", "bench"], default="exact")
    ap.add_argument("--task", default="adult")
    ap.add_argument("--src", default="adult_a0.5_s0", help="results/fed_acs/<src>/theta_fedavg.pt")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--clients", type=int, default=None)
    ap.add_argument("--target", default=None)
    ap.add_argument("--eps", default="0.01,0.03,0.1,0.3")
    ap.add_argument("--rounds", type=int, default=300)
    ap.add_argument("--lr2", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--slots-log", type=int, default=13)
    ap.add_argument("--bench", default="adult:10:3841,income:50:5633,pubcov:50:2945,celeba:100:17505,bios:50:25697",
                    help="name:n_clients:d")
    ap.add_argument("--bench-parties", type=int, default=0, help="if >0, cap parties in keygen for timing (decrypt cost scales linearly)")
    o = ap.parse_args()
    out = ROOT / "results" / "fhe"; out.mkdir(parents=True, exist_ok=True)

    if o.mode == "bench":
        rows = []
        for spec in o.bench.split(","):
            name, n, d = spec.split(":"); n, d = int(n), int(d)
            L = 2 * d + 2
            H = ThresholdHE(n)
            k = H.n_ct(L)
            v = np.random.default_rng(0).normal(0, 1e-2, L)
            t = time.time(); cts = [H.encrypt(v) for _ in range(3)]; t_enc = (time.time() - t) / 3
            cl = [cts[i % 3] for i in range(n)]
            t = time.time(); s = H.add(cl); t_add = time.time() - t
            t = time.time(); part = [H.partial(i, s) for i in range(n)]; t_part = (time.time() - t) / n
            t = time.time(); dec = H.fuse(part, L); t_fuse = time.time() - t
            err = float(np.abs(dec - sum(v for _ in range(n))).max())
            r = {"name": name, "n": n, "d": d, "msg_len": L, "ring": H.ring, "slots": H.slots, "n_ct": k,
                 "ct_bytes": H.ct_bytes(cts[0][0]), "keygen_s": H.keygen_s, "client_enc_s": t_enc, "client_partial_s": t_part,
                 "server_add_s": t_add, "server_fuse_s": t_fuse, "max_abs_err": err, "plain_bytes": 4 * L}
            rows.append(r); print(json.dumps(r), flush=True)
        (out / "bench.json").write_text(json.dumps(rows, indent=1))
        return

    # exact mode: encrypted vs plaintext aggregation, same client code
    from ..fedbcd.acs import DEV, MLP, REG
    from ..fedbcd.fed_acs import load_fed
    REG["wd"] = o.wd
    states, clients, union = load_fed(o.task, int(o.src.split("_s")[-1]), K=o.clients, alpha=o.alpha, target=o.target)
    net = MLP(union["tr"][0].shape[1], (32, 32))
    th0 = torch.load(ROOT / "results/fed_acs" / o.src / "theta_fedavg.pt", weights_only=True).to(DEV)
    H = ThresholdHE(len(clients))
    stats = {"enc": 0.0, "add": 0.0, "part": 0.0, "fuse": 0.0, "calls": 0, "maxerr": 0.0}

    def agg_fhe(msgs):
        t = time.time(); cts = [H.encrypt(m) for m in msgs]; stats["enc"] += (time.time() - t) / len(msgs)
        t = time.time(); s = H.add(cts); stats["add"] += time.time() - t
        t = time.time(); part = [H.partial(i, s) for i in range(len(msgs))]; stats["part"] += (time.time() - t) / len(msgs)
        t = time.time(); v = H.fuse(part, len(msgs[0])); stats["fuse"] += time.time() - t
        exact = np.sum(msgs, 0); stats["maxerr"] = max(stats["maxerr"], float(np.abs(v - exact).max())); stats["calls"] += 1
        return v

    agg_plain = lambda msgs: np.sum(msgs, 0)
    res = []
    for eps in [float(e) for e in o.eps.split(",")]:
        t0 = time.time(); thp, rp = fedbcd_msgs(net, th0, clients, union, eps, o.lr2, o.rounds, o.wd, agg_plain); tp = time.time() - t0
        for k in ("enc", "add", "part", "fuse", "calls"): stats[k] = 0 if k == "calls" else 0.0
        t0 = time.time(); thf, rf = fedbcd_msgs(net, th0, clients, union, eps, o.lr2, o.rounds, o.wd, agg_fhe); tf = time.time() - t0
        c = max(stats["calls"], 1)
        r = {"src": o.src, "eps": eps, "rounds": o.rounds, "n": len(clients), "d": th0.numel(), "ring": H.ring, "slots": H.slots,
             "theta_maxdiff": float((thp - thf).abs().max()), "theta_norm": float(thp.norm()),
             "plain_final": rp[-1], "fhe_final": rf[-1],
             "max_metric_diff": max(abs(a["test"][m] - b["test"][m]) for a, b in zip(rp, rf) for m in ("acc", "EOD")),
             "agg_maxerr": stats["maxerr"], "per_round_client_enc_s": stats["enc"] / c, "per_round_client_partial_s": stats["part"] / c,
             "per_round_server_s": (stats["add"] + stats["fuse"]) / c, "wall_plain_s": tp, "wall_fhe_s": tf}
        res.append(r)
        print(f"[{o.src}] eps {eps}: theta maxdiff {r['theta_maxdiff']:.2e} (|theta| {r['theta_norm']:.1f}); metric diff "
              f"{r['max_metric_diff']:.1e}; agg err {r['agg_maxerr']:.1e}; test plain acc {rp[-1]['test']['acc']:.4f} EOD {rp[-1]['test']['EOD']:+.4f} "
              f"| fhe acc {rf[-1]['test']['acc']:.4f} EOD {rf[-1]['test']['EOD']:+.4f}; per round: client enc {r['per_round_client_enc_s']*1e3:.0f} ms, "
              f"partial {r['per_round_client_partial_s']*1e3:.0f} ms, server {r['per_round_server_s']*1e3:.0f} ms", flush=True)
        (out / f"exact_{o.src}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
