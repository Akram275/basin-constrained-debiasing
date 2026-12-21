"""Accuracy cost of exact equal opportunity on CelebA attributes, used for the 1.8-point remark (paper, Sec. 6, Q3) and for choosing the
second CelebA-LoRA target (scripts/fedbcd/run_lora_celeba_brown.sh).

Logistic regression on the frozen CLIP ViT-B/32 features (data/celeba_clip.pt from src/features/celeba_feats.py, sensitive attribute = female), 60k training points and the
images from index 150k of a fixed permutation as evaluation points. The cost is the accuracy at threshold 0.5 minus the best accuracy over
group-wise thresholds (grid .02..98) whose true-positive rates differ by at most .01, chosen on the evaluation labels themselves, so it is a
best case for this score.

    python -m src.report.eo_cost [attributes]     (default: Attractive Brown_Hair)
"""
import sys

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

D = torch.load("data/celeba_clip.pt", weights_only=False)
X = D["X"].float().numpy(); A = np.asarray(D["attr"]).astype(bool); nm = list(D["names"])
s = (~A[:, nm.index("Male")]).astype(int)
rng = np.random.default_rng(0); idx = rng.permutation(len(X)); tr, te = idx[:60000], idx[150000:]
T = np.linspace(.02, .98, 97)
for t in sys.argv[1:] or ["Attractive", "Brown_Hair"]:
    y = A[:, nm.index(t)].astype(int)
    p = LogisticRegression(max_iter=300).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]; yt, st = y[te], s[te]
    pred = p > .5; tpr = lambda pr, g: pr[(st == g) & (yt == 1)].mean(); eod = tpr(pred, 1) - tpr(pred, 0)
    r = {g: [((p[st == g] > th) == yt[st == g]).sum() for th in T] for g in (0, 1)}
    tp = {g: [(p[(st == g) & (yt == 1)] > th).mean() for th in T] for g in (0, 1)}
    best = max(r[0][i] + r[1][j] for i in range(len(T)) for j in range(len(T)) if abs(tp[0][i] - tp[1][j]) <= .01) / len(yt)
    print(f"{t:14s} rate {y.mean():.2f}  acc {100 * (pred == yt).mean():.1f}  EOD {eod:+.3f}  cost of exact EO {100 * ((pred == yt).mean() - best):.1f} points",
          flush=True)
