"""Face-recognition identity (FaceNet / InceptionResnetV1 trained on VGGFace2) as a metric next to DINOv2 and ResNet18.

DINOv2 and ResNet18 are general-purpose features; this one is trained to tell people apart, so it is the stronger check that a face is still the
same person. It is optional: if `facenet-pytorch` or its weights are unavailable, `load_facenet()` returns None and callers skip the metric.

    embed = load_facenet()                      # callable: list of PIL images -> (n, 512) L2-normalised numpy array, or None
    sims  = fr_similarity_curve(embed, crops, ref_crop)
"""
from __future__ import annotations

import numpy as np


def load_facenet(device: str | None = None):
    try:
        import torch
        from facenet_pytorch import InceptionResnetV1
    except Exception:  # noqa: BLE001 - optional dependency
        return None
    try:
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = InceptionResnetV1(pretrained="vggface2").eval().to(dev)
    except Exception:  # noqa: BLE001 - weights could not be downloaded
        return None

    def embed(images, batch: int = 32):
        out = []
        for i in range(0, len(images), batch):
            arr = np.stack([np.asarray(im.convert("RGB").resize((160, 160)), dtype=np.float32) for im in images[i:i + batch]])
            x = torch.from_numpy((arr - 127.5) / 128.0).permute(0, 3, 1, 2).to(dev)
            with torch.no_grad():
                e = model(x)
            out.append(torch.nn.functional.normalize(e, dim=1).cpu().numpy())
        return np.concatenate(out, axis=0)

    return embed


def fr_similarity_curve(embed, crops, ref_crop):
    """Cosine similarity of every crop to the reference crop. `embed` maps a list of PIL images to an (n, d) array of unit vectors."""
    e = np.asarray(embed(list(crops)), dtype=np.float64)
    r = np.asarray(embed([ref_crop]), dtype=np.float64)[0]
    e = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)
    r = r / max(np.linalg.norm(r), 1e-12)
    return (e @ r).tolist()
