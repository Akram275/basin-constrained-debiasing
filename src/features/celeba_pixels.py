"""CLIP-preprocessed CelebA images for the CelebA-LoRA setting, cached once as a uint8 memmap.

Same images and order as src/celeba_feats.py (flwrlabs/celeba, all splits concatenated), so row i here is row i of
data/celeba_clip.pt and the frozen-CLIP setting and CelebA-LoRA share clients and splits exactly.
Preprocessing = CLIPImageProcessor resize (shortest edge 224, bicubic) + center crop 224, without rescaling or
normalisation (done on the GPU in model.VitClassifier).
Output: data/celeba_px224.u8 (N, 3, 224, 224) uint8, data/celeba_px224.json (shape, order check).
Usage: python -m src.features.celeba_pixels [--workers 24]
"""
import argparse
import json
from multiprocessing import Pool

import numpy as np
import torch

from ..fedlora.data import ROOT

OUT = ROOT / "data" / "celeba_px224.u8"
_DS = None


def _init():
    global _DS, _PROC
    from datasets import concatenate_datasets, load_dataset
    from transformers import CLIPImageProcessor
    dsd = load_dataset("flwrlabs/celeba", "img_align+identity+attr")
    _DS = concatenate_datasets([dsd[k] for k in dsd]).select_columns(["image"])
    _PROC = CLIPImageProcessor.from_pretrained("openai/clip-vit-base-patch32")


def _chunk(args):
    lo, hi, n = args
    mm = np.memmap(OUT, dtype=np.uint8, mode="r+", shape=(n, 3, 224, 224))
    ims = [im.convert("RGB") for im in _DS[lo:hi]["image"]]
    px = _PROC(images=ims, do_rescale=False, do_normalize=False, return_tensors="np")["pixel_values"]
    mm[lo:hi] = np.clip(np.rint(px), 0, 255).astype(np.uint8)
    mm.flush()
    return hi - lo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--chunk", type=int, default=500)
    a = ap.parse_args()
    D = torch.load(ROOT / "data" / "celeba_clip.pt", weights_only=False)
    n = len(D["attr"])
    from datasets import concatenate_datasets, load_dataset
    dsd = load_dataset("flwrlabs/celeba", "img_align+identity+attr")
    ds = concatenate_datasets([dsd[k] for k in dsd])
    names = [c for c in ds.column_names if c not in ("image", "celeb_id")]
    attr = np.stack([np.asarray(ds[c], dtype=bool) for c in names], 1)
    assert len(ds) == n and names == D["names"] and (attr == D["attr"].numpy()).all() and (np.asarray(ds["celeb_id"]) == D["celeb"].numpy()).all(), \
        "image order differs from data/celeba_clip.pt"
    np.memmap(OUT, dtype=np.uint8, mode="w+", shape=(n, 3, 224, 224)).flush()
    jobs = [(i, min(i + a.chunk, n), n) for i in range(0, n, a.chunk)]
    done = 0
    with Pool(a.workers, initializer=_init) as pool:
        for k in pool.imap_unordered(_chunk, jobs):
            done += k
            if done % 20000 < a.chunk: print(f"{done}/{n}", flush=True)
    (ROOT / "data" / "celeba_px224.json").write_text(json.dumps({"shape": [n, 3, 224, 224], "order": "data/celeba_clip.pt"}))
    print("saved", OUT, flush=True)


if __name__ == "__main__":
    main()
