"""Frozen CLIP ViT-B/32 image embeddings for CelebA (flwrlabs/celeba, all splits, with celeb_id).
Output: data/celeba_clip.pt = {"X": float16 (N,512) L2-normalised, "attr": bool (N,40), "names": [...], "celeb": int64 (N,)}
"""
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset, concatenate_datasets
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "celeba_clip.pt"


def main(bs=512):
    dsd = load_dataset("flwrlabs/celeba", "img_align+identity+attr")
    ds = concatenate_datasets([dsd[k] for k in dsd])
    names = [c for c in ds.column_names if c not in ("image", "celeb_id")]
    print(len(ds), "images,", len(names), "attributes", flush=True)
    attr = np.stack([np.asarray(ds[c], dtype=bool) for c in names], 1)
    celeb = np.asarray(ds["celeb_id"], dtype=np.int64)
    proc = CLIPImageProcessor.from_pretrained("openai/clip-vit-base-patch32")
    model = CLIPVisionModelWithProjection.from_pretrained("openai/clip-vit-base-patch32", use_safetensors=True).cuda().half().eval()
    X = np.empty((len(ds), 512), dtype=np.float16)
    img = ds.select_columns(["image"])
    for i in range(0, len(ds), bs):
        batch = img[i:i + bs]["image"]
        px = proc(images=[im.convert("RGB") for im in batch], return_tensors="pt")["pixel_values"].cuda().half()
        with torch.no_grad():
            e = model(pixel_values=px).image_embeds.float()
        X[i:i + len(batch)] = torch.nn.functional.normalize(e, dim=1).cpu().numpy()
        if (i // bs) % 40 == 0:
            print(f"{i + len(batch)}/{len(ds)}", flush=True)
    torch.save({"X": torch.from_numpy(X), "attr": torch.from_numpy(attr), "names": names,
                "celeb": torch.from_numpy(celeb)}, OUT)
    print("saved", OUT, flush=True)


if __name__ == "__main__":
    main()
