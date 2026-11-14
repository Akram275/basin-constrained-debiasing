"""Frozen all-mpnet-base-v2 sentence embeddings (mean pooling, L2-normalised) for Bias in Bios (all splits pooled).
Output: data/bios_mpnet.pt = {"X": float16 (N,768), "prof": int64, "gender": int64 (1 = female)}
"""
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset, concatenate_datasets
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
M = "sentence-transformers/all-mpnet-base-v2"


def main(bs=512, maxlen=256):
    d = load_dataset("LabHC/bias_in_bios"); ds = concatenate_datasets([d[k] for k in ("train", "dev", "test")])
    tok = AutoTokenizer.from_pretrained(M); model = AutoModel.from_pretrained(M, use_safetensors=True).cuda().half().eval()
    txt = ds["hard_text"]; X = np.empty((len(txt), 768), dtype=np.float16)
    for i in range(0, len(txt), bs):
        b = tok(txt[i:i + bs], padding=True, truncation=True, max_length=maxlen, return_tensors="pt").to("cuda")
        with torch.no_grad():
            h = model(**b).last_hidden_state.float(); m = b["attention_mask"].unsqueeze(-1).float()
            X[i:i + bs] = torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=1).cpu().numpy()
        if (i // bs) % 50 == 0: print(f"{i}/{len(txt)}", flush=True)
    torch.save({"X": torch.from_numpy(X), "prof": torch.tensor(ds["profession"]), "gender": torch.tensor(ds["gender"])},
               ROOT / "data/bios_mpnet.pt")
    print("saved", flush=True)


if __name__ == "__main__":
    main()
