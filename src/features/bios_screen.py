"""Screen one-vs-rest Bias in Bios targets on frozen mpnet embeddings: logistic regression, acc / EOD (female - male) / positives."""
import torch
import torch.nn.functional as F
from src.fedbcd.fed_acs import BIOS_PROF

D = torch.load("data/bios_mpnet.pt", weights_only=False)
X = D["X"].float().cuda(); P = D["prof"].cuda(); s = D["gender"].cuda() == 1
g = torch.Generator(device="cuda").manual_seed(0)
perm = torch.randperm(len(X), device="cuda", generator=g); tr, te = perm[:300000], perm[300000:]
for t in ("professor", "physician", "attorney", "journalist", "photographer", "surgeon", "teacher", "nurse", "psychologist",
          "dentist", "architect", "software_engineer", "painter", "poet"):
    y = (P == BIOS_PROF.index(t)).float()
    w = torch.zeros(768, device="cuda", requires_grad=True); b = torch.zeros(1, device="cuda", requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=200, line_search_fn="strong_wolfe")
    def clo():
        opt.zero_grad(); l = F.binary_cross_entropy_with_logits(X[tr] @ w * 10 + b, y[tr]) + 1e-5 * w.pow(2).sum(); l.backward(); return l
    opt.step(clo)
    with torch.no_grad():
        yh = (X[te] @ w * 10 + b > 0).float(); yt, st = y[te], s[te]
        acc = (yh == yt).float().mean(); eod = yh[st & (yt == 1)].mean() - yh[~st & (yt == 1)].mean()
    print(f"{t:18s} acc {acc:.3f} EOD(f-m) {eod:+.3f}  pos {int(y.sum())}  female-pos {int((y.bool() & s).sum())}  maj {1-y.mean():.3f}", flush=True)
