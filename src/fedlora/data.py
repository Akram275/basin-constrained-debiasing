"""Bias in Bios binary task + Dirichlet-per-cell federated partition.

Task: nurse (Y=1) vs surgeon (Y=0); sensitive attribute S = gender (1 = female).
Splits: HF 'train' -> client pool, 'dev' -> per-round validation, 'test' -> final test.
Tokenized tensors are cached in data/bios_<task>_<maxlen>.pt.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"

# profession ids in LabHC/bias_in_bios (De-Arteaga et al. order)
PROFESSIONS = ["accountant", "architect", "attorney", "chiropractor", "comedian", "composer",
               "dentist", "dietitian", "dj", "filmmaker", "interior_designer", "journalist",
               "model", "nurse", "painter", "paralegal", "pastor", "personal_trainer",
               "photographer", "physician", "poet", "professor", "psychologist", "rapper",
               "software_engineer", "surgeon", "teacher", "yoga_teacher"]

TASKS = {
    # name: (positive profession ids, negative profession ids)
    "nurse_surgeon": ([13], [25]),
}


def _encode(split, pos, neg, tok, max_len):
    """Tokenize the biographies of the selected professions; labels and gender attribute as tensors."""
    keep = [i for i, p in enumerate(split["profession"]) if p in pos or p in neg]
    sub = split.select(keep)
    enc = tok(list(sub["hard_text"]), truncation=True, max_length=max_len,
              padding="max_length", return_tensors="pt")
    y = torch.tensor([1 if p in pos else 0 for p in sub["profession"]], dtype=torch.long)
    s = torch.tensor(sub["gender"], dtype=torch.long)  # 1 = female
    return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"].to(torch.int8),
            "y": y, "s": s}


def _encode_mc(split, tok, max_len):
    """All 28 professions: Y = profession id (multi-class), S = gender (1 = female)."""
    enc = tok(list(split["hard_text"]), truncation=True, max_length=max_len,
              padding="max_length", return_tensors="pt")
    return {"input_ids": enc["input_ids"].to(torch.int32), "attention_mask": enc["attention_mask"].to(torch.int8),
            "y": torch.tensor(split["profession"], dtype=torch.long), "s": torch.tensor(split["gender"], dtype=torch.long)}


def load_task(task="nurse_surgeon", max_len=128, model_name="roberta-base"):
    """Tokenized train/val/test splits of a Bias in Bios task, cached in data/."""
    DATA_DIR.mkdir(exist_ok=True)
    if task == "bios28":
        cache = DATA_DIR / f"bios_{task}_{max_len}.pt"
        if cache.exists():
            return torch.load(cache, weights_only=True)
        from datasets import load_dataset
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(model_name)
        ds = load_dataset("LabHC/bias_in_bios")
        out = {name: _encode_mc(ds[hf], tok, max_len) for name, hf in [("train", "train"), ("val", "dev"), ("test", "test")]}
        torch.save(out, cache)
        return out
    cache = DATA_DIR / f"bios_{task}_{max_len}.pt"
    if cache.exists():
        return torch.load(cache, weights_only=True)
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    ds = load_dataset("LabHC/bias_in_bios")
    pos, neg = TASKS[task]
    out = {name: _encode(ds[hf], pos, neg, tok, max_len)
           for name, hf in [("train", "train"), ("val", "dev"), ("test", "test")]}
    torch.save(out, cache)
    return out


def dirichlet_cell_partition(y, s, n_clients, alpha, seed, min_size=200, max_tries=10_000):
    """Split each (s, y) cell across clients with proportions ~ Dir(alpha).

    Small alpha -> each client concentrates on few cells -> clients carry
    opposite gender/label correlations (opposing biases).
    Returns a list of index arrays.
    """
    y = np.asarray(y)
    s = np.asarray(s)
    rng = np.random.default_rng(seed)
    cells = [np.flatnonzero((s == a) & (y == b)) for a in (0, 1) for b in (0, 1)]
    for _ in range(max_tries):
        parts = [[] for _ in range(n_clients)]
        for idx in cells:
            idx = rng.permutation(idx)
            p = rng.dirichlet(alpha * np.ones(n_clients))
            cuts = (np.cumsum(p)[:-1] * len(idx)).astype(int)
            for k, chunk in enumerate(np.split(idx, cuts)):
                parts[k].extend(chunk.tolist())
        if min(len(p) for p in parts) >= min_size:
            return [np.array(sorted(p)) for p in parts]
    raise RuntimeError(f"no partition with min_size={min_size} after {max_tries} tries")


def mirror_partition(y, s, n_clients, anti_frac, seed, leak=0.1):
    """Opposing-bias federation.

    Stereotypical cells (female nurse, male surgeon) go to the n - k 'stereo' clients,
    anti-stereotypical cells (male nurse, female surgeon) to the k = round(anti_frac*n)
    'anti' clients; a fraction `leak` of every cell is spread over the other type.
    Every client gets both labels; stereo clients carry gender ~ label, anti clients
    the reverse correlation, so their models are biased in opposite directions.
    """
    y = np.asarray(y)
    s = np.asarray(s)
    rng = np.random.default_rng(seed)
    k = max(1, int(round(anti_frac * n_clients)))
    anti = list(range(k))
    stereo = list(range(k, n_clients))
    parts = [[] for _ in range(n_clients)]
    for a in (0, 1):
        for b in (0, 1):
            idx = rng.permutation(np.flatnonzero((s == a) & (y == b)))
            is_stereo_cell = (a == 1 and b == 1) or (a == 0 and b == 0)
            own, other = (stereo, anti) if is_stereo_cell else (anti, stereo)
            n_leak = int(leak * len(idx))
            for chunk, group in ((idx[n_leak:], own), (idx[:n_leak], other)):
                for j, piece in enumerate(np.array_split(chunk, len(group))):
                    parts[group[j]].extend(piece.tolist())
    return [np.array(sorted(p)) for p in parts]


def split_holdout(parts, frac, seed):
    """Per-client train / holdout split. The union of holdouts is the 'audit set'
    whose per-cell counts secure aggregation would reveal."""
    if frac <= 0:
        return parts, [np.array([], dtype=int) for _ in parts]
    rng = np.random.default_rng(seed + 777)
    tr, ho = [], []
    for p in parts:
        p = rng.permutation(p)
        n = int(round(frac * len(p)))
        ho.append(np.sort(p[:n]))
        tr.append(np.sort(p[n:]))
    return tr, ho


def partition_summary(parts, y, s):
    """Size, label rate and female share of every client of a partition."""
    y = np.asarray(y)
    s = np.asarray(s)
    rows = []
    for k, idx in enumerate(parts):
        yy, ss = y[idx], s[idx]
        rows.append({
            "client": k, "n": len(idx),
            "p_female": float(ss.mean()),
            "p_nurse_f": float(yy[ss == 1].mean()) if (ss == 1).any() else float("nan"),
            "p_nurse_m": float(yy[ss == 0].mean()) if (ss == 0).any() else float("nan"),
        })
    return rows


if __name__ == "__main__":
    d = load_task()
    for k, v in d.items():
        print(k, v["y"].shape[0], "pos", int(v["y"].sum()), "female", int(v["s"].sum()))
    for a in (0.1, 0.5, 10.0):
        parts = dirichlet_cell_partition(d["train"]["y"], d["train"]["s"], 10, a, seed=0)
        print(f"alpha={a}")
        for r in partition_summary(parts, d["train"]["y"], d["train"]["s"]):
            print("  ", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})
