"""Feature-space frame-consistency metric -- a practical stand-in for the "DINO/CLIP
feature-consistency" eval proposed in docs/BASELINE_RESULTS.md section 6.

Optical flow (metrics.py) measures *pixel motion*; it can't tell smooth pixel motion from
a subject quietly losing its identity while it moves. This measures *appearance* drift
instead: embed every frame with a small pretrained CNN and look at how much consecutive
embeddings diverge. A real DINOv2/CLIP version is a drop-in upgrade later (swap the model
in _get_model) -- ResNet18 is used here because it's a ~45MB one-time download and runs on
CPU in about a second per clip, so it costs nothing to run alongside every generation.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models

_MODEL = None
_DEVICE = None
_TRANSFORM = None


def _get_model():
    global _MODEL, _DEVICE, _TRANSFORM
    if _MODEL is None:
        _DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        weights = models.ResNet18_Weights.IMAGENET1K_V1
        net = models.resnet18(weights=weights)
        net.fc = torch.nn.Identity()   # use the 512-d pooled feature, not the classifier
        net.eval()
        _MODEL = net.to(_DEVICE)
        _TRANSFORM = weights.transforms()
    return _MODEL, _DEVICE, _TRANSFORM


def _embed(frames):
    model, device, tfm = _get_model()
    imgs = []
    for f in frames:
        img = f.convert("RGB") if hasattr(f, "convert") else Image.fromarray(np.asarray(f)).convert("RGB")
        imgs.append(tfm(img))
    batch = torch.stack(imgs).to(device)
    with torch.no_grad():
        feats = model(batch)
    return F.normalize(feats, dim=1)


def feature_consistency_score(frames) -> dict:
    """
    frames: list of RGB images (PIL.Image or ndarray).
    Returns cosine similarity between consecutive frames' ResNet18 embeddings:
      feat_sim_mean -> average consecutive-frame similarity  (HIGHER = more consistent)
      feat_sim_min  -> worst single jump (drops here = an abrupt appearance change /
                       identity break -- this is what optical flow alone can miss)
      feat_sim_std  -> how much similarity itself varies over the clip
      per_step_feat_sim -> full series, for a timeline plot alongside the flow one
    """
    feats = _embed(frames)
    sims = (feats[:-1] * feats[1:]).sum(dim=1).cpu().numpy().astype(np.float64)
    return {
        "feat_sim_mean": float(sims.mean()) if sims.size else 1.0,
        "feat_sim_min": float(sims.min()) if sims.size else 1.0,
        "feat_sim_std": float(sims.std()) if sims.size else 0.0,
        "n_pairs": int(sims.size),
        "per_step_feat_sim": [round(x, 5) for x in sims.tolist()],
    }


def anchor_similarity_curve(frames, anchor) -> dict:
    """Identity drift: cosine similarity of every frame to a fixed ANCHOR image (e.g. the
    conditioning image). Consecutive-frame similarity can stay ~1 while a subject slowly
    wanders away (each step small, the sum large); similarity to a fixed anchor cannot hide
    that. This is the drift metric used for chained long-video generation."""
    feats = _embed([anchor, *frames])
    sims = (feats[1:] * feats[0:1]).sum(dim=1).cpu().numpy().astype(np.float64)
    return {
        "anchor_sim_mean": float(sims.mean()) if sims.size else 1.0,
        "anchor_sim_min": float(sims.min()) if sims.size else 1.0,
        "anchor_sim_last": float(sims[-1]) if sims.size else 1.0,
        "per_frame_anchor_sim": [round(x, 5) for x in sims.tolist()],
    }
