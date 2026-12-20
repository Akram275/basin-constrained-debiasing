"""RoBERTa-base + LoRA (query, value) + linear head on <s>.

State that moves between server and clients ("adapter state"):
  {"<module>.A", "<module>.B" for each LoRA module} + {"head.weight", "head.bias"}.
The frozen base weights can also change (the 'exact' aggregator merges the
averaged product into them), so the server keeps its own copy of those.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoModel

from .lora import inject_lora


class Classifier(nn.Module):
    """RoBERTa encoder with LoRA on the attention projections and a linear head on the CLS token."""
    def __init__(self, model_name="roberta-base", r=8, alpha=16.0, targets=("query", "value"), n_cls=2):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_name, add_pooling_layer=False)
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.loras = inject_lora(self.backbone, targets, r, alpha)
        self.head = nn.Linear(self.backbone.config.hidden_size, n_cls)
        self.drop = nn.Dropout(0.1)

    def forward(self, input_ids, attention_mask):
        h = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        return self.head(self.drop(h))

    # ---- state helpers -------------------------------------------------
    def adapter_state(self):
        """Copy of the trainable state (LoRA factors and head)."""
        st = {}
        for n, m in self.loras.items():
            st[f"{n}.A"] = m.A.detach().clone()
            st[f"{n}.B"] = m.B.detach().clone()
        st["head.weight"] = self.head.weight.detach().clone()
        st["head.bias"] = self.head.bias.detach().clone()
        return st

    def load_adapter_state(self, st):
        """Load LoRA factors and head."""
        with torch.no_grad():
            for n, m in self.loras.items():
                m.A.copy_(st[f"{n}.A"])
                m.B.copy_(st[f"{n}.B"])
            self.head.weight.copy_(st["head.weight"])
            self.head.bias.copy_(st["head.bias"])

    def base_state(self):
        """Copy of the frozen base weights of the adapted layers."""
        return {n: m.base.weight.detach().clone() for n, m in self.loras.items()}

    def load_base_state(self, st):
        """Load base weights of the adapted layers (used when merging updates)."""
        with torch.no_grad():
            for n, m in self.loras.items():
                m.base.weight.copy_(st[n])

    def set_trainable(self, train_A: bool):
        """Train B and the head always, A only if train_A (FFA-LoRA freezes A)."""
        for m in self.loras.values():
            m.A.requires_grad_(train_A)
            m.B.requires_grad_(True)
        for p in self.head.parameters():
            p.requires_grad_(True)


class VitClassifier(Classifier):
    """CLIP ViT-B/32 vision tower + LoRA (q_proj, v_proj) + linear head on the pooled CLS token (CelebA-LoRA).

    Same adapter-state interface as Classifier. Input: uint8 pixels (B, 3, 224, 224) already resized and center-cropped
    (src/features/celeba_pixels.py); rescaling and CLIP normalisation happen here. The second argument of forward is ignored, so
    the training code can call model(x, m) for both modalities."""
    MEAN, STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)

    def __init__(self, model_name="openai/clip-vit-base-patch32", r=8, alpha=16.0, targets=("q_proj", "v_proj"), n_cls=2):
        nn.Module.__init__(self)
        from transformers import CLIPVisionModel
        self.backbone = CLIPVisionModel.from_pretrained(model_name, use_safetensors=True)
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.loras = inject_lora(self.backbone, targets, r, alpha)
        self.head = nn.Linear(self.backbone.config.hidden_size, n_cls)
        self.drop = nn.Dropout(0.1)
        self.register_buffer("mean", torch.tensor(self.MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(self.STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, px, _mask=None):
        x = (px.float() / 255.0 - self.mean) / self.std
        h = self.backbone(pixel_values=x).pooler_output
        return self.head(self.drop(h))
