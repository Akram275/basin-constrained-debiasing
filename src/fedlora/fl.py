"""Federated LoRA with fairness-linearity probes (go/no-go experiment).

Per round t:
  1. every client starts from the global state, trains locally, returns its adapter state;
  2. each client model is evaluated on (a) the shared validation set -> f_i^val
     and (b) its own training data -> f_i^loc (what a FADE client would report);
  3. the server aggregates with the chosen rule and FedAvg weights -> next global model;
  4. probes: for P weight vectors (FedAvg weights + random Dirichlet(1) draws) we build
     BOTH the factor-averaged and the product-averaged merge of the same client adapters
     and evaluate them on the validation set. This measures, independently of the
     training rule, (i) how well sum_i w_i f_i predicts the merged model's fairness,
     (ii) how much the LoRA cross terms move fairness.

Output: one JSON line per round in results/<run>/rounds.jsonl, plus final test metrics.

Aggregators (--agg):
  fedit : average A and B separately (cross terms)
  ffa   : A frozen & shared, only B trained, average B (exact)
  exact : merge sum_i w_i B_i A_i into base weights, re-init adapters (exact)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .aggregate import cross_term_norm, factor_avg, head_avg, product_delta
from .data import (ROOT, dirichlet_cell_partition, load_task, mirror_partition,
                   partition_summary, split_holdout)
from .fairness import metrics
from .model import Classifier

METRIC_KEYS = ["acc", "SPD", "EOD", "FPD", "SPD_soft", "EOD_soft", "FPD_soft"]


def fade_weights(f, w0, lam):
    """FADE-OptW, cancellation form: min_w (sum_i w_i f_i)^2 + lam * ||w - w0||^2 on the simplex.
    (w0 = FedAvg weights; NaN fairness reports are treated as 0.)"""
    from scipy.optimize import minimize
    f = np.nan_to_num(np.asarray(f, dtype=np.float64))
    n = len(f)
    obj = lambda w: float(w @ f) ** 2 + lam * float(((w - w0) ** 2).sum())
    jac = lambda w: 2 * float(w @ f) * f + 2 * lam * (w - w0)
    res = minimize(obj, w0, jac=jac, method="SLSQP", bounds=[(0, 1)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1,
                                 "jac": lambda w: np.ones(n)}])
    w = np.clip(res.x, 0, None)
    return w / w.sum()


def batches(n, bs, rng=None):
    """Minibatch index arrays (shuffled if rng is given)."""
    idx = rng.permutation(n) if rng is not None else np.arange(n)
    for i in range(0, n, bs):
        yield idx[i:i + bs]


@torch.no_grad()
def predict(model, data, idx=None, bs=256, device="cuda"):
    """p(Y=1|x) on a (subset of a) tokenized split."""
    model.eval()
    ids, am = data["input_ids"], data["attention_mask"]
    if idx is not None:
        ids, am = ids[idx], am[idx]
    probs = []
    for b in batches(len(ids), bs):
        x = ids[b].to(device, non_blocking=True)
        m = am[b].to(device, non_blocking=True).long()
        L = int(m.sum(1).max())  # trim padding for speed
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x[:, :L], m[:, :L])
        probs.append(torch.softmax(logits.float(), -1)[:, 1].cpu())
    return torch.cat(probs).numpy()


def evaluate(model, data, idx=None, device="cuda"):
    """Fairness and accuracy metrics on a (subset of a) split."""
    p = predict(model, data, idx, device=device)
    y = data["y"].numpy() if idx is None else data["y"][idx].numpy()
    s = data["s"].numpy() if idx is None else data["s"][idx].numpy()
    return metrics(p, y, s)


def local_train(model, data, idx, epochs, lr, bs, rng, train_A, device="cuda"):
    """One client's local epochs of LoRA fine-tuning."""
    model.set_trainable(train_A)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    ids, am, y = data["input_ids"][idx], data["attention_mask"][idx], data["y"][idx]
    losses = []
    for _ in range(epochs):
        for b in batches(len(idx), bs, rng):
            x = ids[b].to(device, non_blocking=True)
            m = am[b].to(device, non_blocking=True).long()
            L = int(m.sum(1).max())
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x[:, :L], m[:, :L])
            loss = F.cross_entropy(logits.float(), y[b].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss))
    return float(np.mean(losses))


def slim(m):
    """Keep the reported metrics only."""
    return {k: m[k] for k in METRIC_KEYS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agg", choices=["fedit", "ffa", "exact"], required=True)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clients", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--local-epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--lora-alpha", type=float, default=16.0)
    ap.add_argument("--probes", type=int, default=3, help="random Dirichlet weight probes per round")
    ap.add_argument("--local-eval-max", type=int, default=1000)
    ap.add_argument("--val-max", type=int, default=0, help="0 = full val set")
    ap.add_argument("--task", default="nurse_surgeon")
    ap.add_argument("--out", default=None)
    # --- descent / mirrored-partition experiments (defaults = go/no-go behaviour) ---
    ap.add_argument("--partition", choices=["dirichlet", "mirror"], default="dirichlet")
    ap.add_argument("--anti-frac", type=float, default=0.3)
    ap.add_argument("--leak", type=float, default=0.1)
    ap.add_argument("--holdout", type=float, default=0.0,
                    help="per-client holdout fraction; union of holdouts = audit set")
    ap.add_argument("--weighting", choices=["fedavg", "fade_loc", "fade_glob", "secure"],
                    default="fedavg",
                    help="fade_loc: FADE-OptW on local holdout reports; fade_glob: FADE-OptW on "
                         "client-model fairness over the audit set; secure: exact audit-set "
                         "evaluation of candidate merges (secure-count stand-in)")
    ap.add_argument("--steer", default="EOD_soft", help="metric steered by the weighting rule")
    ap.add_argument("--lam", type=float, default=0.1, help="FADE-OptW regulariser")
    ap.add_argument("--cands", type=int, default=6, help="candidate merges per round (secure)")
    ap.add_argument("--acc-tol", type=float, default=0.005,
                    help="secure: max audit-accuracy drop vs FedAvg candidate")
    args = ap.parse_args()
    if args.weighting != "fedavg" and args.holdout <= 0:
        ap.error("non-FedAvg weighting needs --holdout > 0")

    device = "cuda"
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    run = args.out or f"{args.task}_{args.agg}_a{args.alpha}_s{args.seed}"
    out_dir = ROOT / "results" / run
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "args.json").write_text(json.dumps(vars(args), indent=1))

    data = load_task(args.task)
    tr, va, te = data["train"], data["val"], data["test"]
    if args.val_max:
        sel = np.random.default_rng(1234).permutation(len(va["y"]))[:args.val_max]
        va = {k: v[sel] for k, v in va.items()}
    if args.partition == "dirichlet":
        parts = dirichlet_cell_partition(tr["y"].numpy(), tr["s"].numpy(), args.clients,
                                         args.alpha, seed=args.seed)
    else:
        parts = mirror_partition(tr["y"].numpy(), tr["s"].numpy(), args.clients,
                                 args.anti_frac, seed=args.seed, leak=args.leak)
    parts, holdouts = split_holdout(parts, args.holdout, args.seed)
    audit = np.sort(np.concatenate(holdouts)) if args.holdout > 0 else None
    sizes = np.array([len(p) for p in parts], dtype=np.float64)
    w_fedavg = sizes / sizes.sum()
    (out_dir / "partition.json").write_text(json.dumps(
        partition_summary(parts, tr["y"].numpy(), tr["s"].numpy()), indent=1))
    local_eval_idx = [p if len(p) <= args.local_eval_max else
                      np.sort(rng.choice(p, args.local_eval_max, replace=False)) for p in parts]

    model = Classifier(r=args.rank, alpha=args.lora_alpha).to(device)
    lora_names = list(model.loras.keys())
    scale = args.lora_alpha / args.rank
    gen = torch.Generator().manual_seed(10_000 + args.seed)
    for m in model.loras.values():
        m.reset(gen)
    global_state = model.adapter_state()
    global_base = model.base_state()
    train_A = args.agg != "ffa"

    log = open(out_dir / "rounds.jsonl", "w")
    for t in range(args.rounds):
        t0 = time.time()
        client_states, client_val, client_loc, losses = [], [], [], []
        client_hold, client_audit = [], []
        for k, idx in enumerate(parts):
            model.load_base_state(global_base)
            model.load_adapter_state(global_state)
            losses.append(local_train(model, tr, idx, args.local_epochs, args.lr, args.bs,
                                      rng, train_A, device))
            client_states.append({k_: v.clone() for k_, v in model.adapter_state().items()})
            if args.probes >= 0:
                client_val.append(evaluate(model, va, device=device))
                client_loc.append(evaluate(model, tr, local_eval_idx[k], device=device))
            if args.weighting in ("fade_loc", "secure"):
                client_hold.append(evaluate(model, tr, holdouts[k], device=device))
            if args.weighting == "fade_glob":
                client_audit.append(evaluate(model, tr, audit, device=device))

        # ---- choose this round's merge weights ----
        def merged_eval(w, data, idx):
            if args.agg in ("fedit", "ffa"):
                model.load_base_state(global_base)
                model.load_adapter_state(factor_avg(client_states, w))
            else:
                pd_ = product_delta(client_states, w, lora_names, scale)
                model.load_base_state({n: global_base[n] + pd_[n] for n in lora_names})
                st_ = factor_avg(client_states, w)
                for n in lora_names:
                    st_[f"{n}.B"].zero_()
                model.load_adapter_state(st_)
            return evaluate(model, data, idx, device=device)

        weight_info = {}
        if args.weighting == "fedavg":
            w_t = w_fedavg
        elif args.weighting in ("fade_loc", "fade_glob"):
            src = client_hold if args.weighting == "fade_loc" else client_audit
            f = [c[args.steer] for c in src]
            w_t = fade_weights(f, w_fedavg, args.lam)
            weight_info["f"] = [None if np.isnan(x) else float(x) for x in f]
        else:  # secure: exact audit-set fairness of candidate merges
            f_loc = [c[args.steer] for c in client_hold] if client_hold else None
            cands = [w_fedavg]
            if f_loc is not None:
                cands += [fade_weights(f_loc, w_fedavg, lam) for lam in (args.lam, args.lam / 10)]
            while len(cands) < args.cands:  # local random search around FedAvg
                cands.append(0.5 * w_fedavg + 0.5 * rng.dirichlet(np.ones(args.clients)))
            evals = [merged_eval(w, tr, audit) for w in cands]
            acc0 = evals[0]["acc"]
            ok = [j for j, e in enumerate(evals) if e["acc"] >= acc0 - args.acc_tol]
            best = min(ok, key=lambda j: abs(evals[j][args.steer]))
            w_t = cands[best]
            weight_info["cands"] = [{"steer": e[args.steer], "acc": e["acc"], "EOD": e["EOD"]}
                                    for e in evals]
            weight_info["chosen"] = int(best)

        # ---- probes: same client adapters, factor-avg vs product-avg merges ----
        probe_ws = ([w_fedavg] + [rng.dirichlet(np.ones(args.clients)) for _ in range(args.probes)]
                    if args.probes >= 0 else [])
        probes = []
        for j, w in enumerate(probe_ws):
            rec = {"w": w.round(5).tolist(), "fedavg": j == 0,
                   "cross_rel": cross_term_norm(client_states, w, lora_names, scale)}
            # factor average on top of current global base
            model.load_base_state(global_base)
            model.load_adapter_state(factor_avg(client_states, w))
            rec["factor"] = slim(evaluate(model, va, device=device))
            # product average merged into base, zero adapters
            pd = product_delta(client_states, w, lora_names, scale)
            model.load_base_state({n: global_base[n] + pd[n] for n in lora_names})
            st = factor_avg(client_states, w)
            for n in lora_names:
                st[f"{n}.B"].zero_()
            st.update(head_avg(client_states, w))
            model.load_adapter_state(st)
            rec["product"] = slim(evaluate(model, va, device=device))
            rec["pred_val"] = {k: float(np.nansum([wi * c[k] for wi, c in zip(w, client_val)]))
                               for k in METRIC_KEYS}
            rec["pred_loc"] = {k: float(np.nansum([wi * c[k] for wi, c in zip(w, client_loc)]))
                               for k in METRIC_KEYS}
            probes.append(rec)

        # ---- actual aggregation for the next round ----
        if args.agg in ("fedit", "ffa"):
            global_state = factor_avg(client_states, w_t)
        else:  # exact: merge product into base, fresh adapters
            pd = product_delta(client_states, w_t, lora_names, scale)
            global_base = {n: global_base[n] + pd[n] for n in lora_names}
            global_state = factor_avg(client_states, w_t)
            for m in model.loras.values():
                m.reset(gen)
            fresh = model.adapter_state()
            for n in lora_names:
                global_state[f"{n}.A"] = fresh[f"{n}.A"]
                global_state[f"{n}.B"] = fresh[f"{n}.B"]
        model.load_base_state(global_base)
        model.load_adapter_state(global_state)
        g = evaluate(model, va, device=device)

        row = {"round": t, "time_s": round(time.time() - t0, 1), "loss": losses,
               "global": slim(g), "global_counts": g["counts"],
               "client_val": [slim(c) for c in client_val],
               "client_loc": [slim(c) for c in client_loc],
               "client_loc_counts": [c["counts"] for c in client_loc],
               "probes": probes, "w": np.round(w_t, 5).tolist(), "weight_info": weight_info}
        if audit is not None:
            row["global_audit"] = slim(evaluate(model, tr, audit, device=device))
            model.load_base_state(global_base)
            model.load_adapter_state(global_state)
        log.write(json.dumps(row) + "\n")
        log.flush()
        msg = (f"[{run}] r{t:02d} {row['time_s']}s acc={g['acc']:.4f} EOD={g['EOD']:+.4f} "
               f"EODs={g['EOD_soft']:+.4f} SPD={g['SPD']:+.4f}")
        if probes:
            msg += (f" cross={probes[0]['cross_rel']:.3f} "
                    f"predEOD_val={probes[0]['pred_val']['EOD']:+.4f} "
                    f"factorEOD={probes[0]['factor']['EOD']:+.4f} "
                    f"prodEOD={probes[0]['product']['EOD']:+.4f}")
        if args.weighting != "fedavg":
            msg += f" w_maxdev={np.abs(w_t - w_fedavg).max():.3f}"
        print(msg, flush=True)

    test = evaluate(model, te, device=device)
    (out_dir / "final.json").write_text(json.dumps({"test": slim(test), "test_counts": test["counts"]},
                                                   indent=1))
    print(f"[{run}] TEST {slim(test)}", flush=True)


if __name__ == "__main__":
    main()
