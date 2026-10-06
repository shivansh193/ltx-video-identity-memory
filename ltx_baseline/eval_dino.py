"""Held-out appearance-consistency metric using DINOv2 (the feature family VBench uses for
"subject consistency"). We *select* clips with cheap ResNet18/optical-flow metrics, so the
claim "selection helped" must be checked on a feature extractor the selector never saw.

subject consistency (VBench definition): mean over t of 0.5 * (cos(f_t, f_0) + cos(f_t, f_{t-1})).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

DINO_MODEL = "facebook/dinov2-small"
_STATE: dict = {}


def _load(model_name: str = DINO_MODEL):
    if model_name not in _STATE:
        from transformers import AutoImageProcessor, AutoModel
        device = "cuda" if torch.cuda.is_available() else "cpu"
        proc = AutoImageProcessor.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name).to(device).eval()
        _STATE[model_name] = (proc, model, device)
    return _STATE[model_name]


def _embed_dino(frames, model_name: str = DINO_MODEL, batch: int = 16):
    proc, model, device = _load(model_name)
    embs = []
    for i in range(0, len(frames), batch):
        chunk = [f.convert("RGB") for f in frames[i:i + batch]]
        inputs = proc(images=chunk, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model(**inputs)
        embs.append(F.normalize(out.last_hidden_state[:, 0], dim=-1))
    return torch.cat(embs)


def dino_similarity_curve(frames, ref, model_name: str = DINO_MODEL) -> list[float]:
    """cos(DINOv2(frame_t), DINOv2(ref)) for every frame -- similarity to ONE fixed reference."""
    e = _embed_dino([ref, *frames], model_name)
    return [round(float(x), 5) for x in (e[1:] * e[0:1]).sum(-1).cpu()]


def dino_consistency_score(frames, model_name: str = DINO_MODEL, batch: int = 16) -> dict:
    proc, model, device = _load(model_name)
    embs = []
    for i in range(0, len(frames), batch):
        chunk = [f.convert("RGB") for f in frames[i:i + batch]]
        inputs = proc(images=chunk, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model(**inputs)
        embs.append(F.normalize(out.last_hidden_state[:, 0], dim=-1))   # CLS token
    e = torch.cat(embs)
    first = (e[1:] * e[0:1]).sum(-1)
    adj = (e[1:] * e[:-1]).sum(-1)
    subj = 0.5 * (first + adj)
    return {
        "dino_subject_consistency": float(subj.mean()) if len(subj) else 1.0,
        "dino_sim_to_first_min": float(first.min()) if len(first) else 1.0,
        "dino_adjacent_min": float(adj.min()) if len(adj) else 1.0,
    }
