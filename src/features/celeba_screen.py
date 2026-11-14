"""Screen CelebA targets: logistic regression on frozen CLIP features (Male excluded as a label), report acc and EOD (female - male)."""
import torch
import torch.nn.functional as F

D = torch.load("data/celeba_clip.pt", weights_only=False)
X = D["X"].float().cuda(); A = D["attr"].cuda(); nm = D["names"]
s = ~A[:, nm.index("Male")]
g = torch.Generator(device="cuda").manual_seed(0)
perm = torch.randperm(len(X), device="cuda", generator=g); tr, te = perm[:150000], perm[150000:]
for t in ("Attractive", "Smiling", "Young", "Heavy_Makeup", "Wavy_Hair", "Blond_Hair", "Big_Nose", "Bags_Under_Eyes",
          "High_Cheekbones", "Mouth_Slightly_Open", "Pointy_Nose", "Oval_Face", "Brown_Hair", "Black_Hair", "Chubby"):
    y = A[:, nm.index(t)].float()
    w = torch.zeros(512, device="cuda", requires_grad=True); b = torch.zeros(1, device="cuda", requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=200, line_search_fn="strong_wolfe")
    def clo():
        opt.zero_grad(); l = F.binary_cross_entropy_with_logits(X[tr] @ w * 10 + b, y[tr]) + 1e-4 * w.pow(2).sum(); l.backward(); return l
    opt.step(clo)
    with torch.no_grad():
        yh = (X[te] @ w * 10 + b > 0).float(); yt, st = y[te], s[te]
        acc = (yh == yt).float().mean()
        eod = yh[st & (yt == 1)].mean() - yh[~st & (yt == 1)].mean()
        pf = yt[st].mean(); pm = yt[~st].mean()
    print(f"{t:20s} acc {acc:.3f}  EOD(f-m) {eod:+.3f}  base rate f {pf:.2f} m {pm:.2f}", flush=True)
