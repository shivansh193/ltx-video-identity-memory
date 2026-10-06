"""One call that scores a clip with every metric the experiments use."""
from __future__ import annotations

from .metrics import temporal_consistency_score


def clip_metrics(frames, anchor=None, with_dino: bool = False) -> dict:
    """Flat metrics dict for one clip.
    flow_*      pixel-motion energy + scale-free jitter (optical flow)
    feat_sim_*  consecutive-frame appearance similarity (ResNet18)
    anchor_sim_* identity drift vs a fixed anchor image (only when `anchor` is given)
    dino_*      held-out DINOv2 subject consistency (only when with_dino; needs a download)
    """
    from .eval_features import anchor_similarity_curve, feature_consistency_score

    out = dict(temporal_consistency_score(frames))
    out.update(feature_consistency_score(frames))
    if anchor is not None:
        out.update(anchor_similarity_curve(frames, anchor))
    if with_dino:
        try:
            from .eval_dino import dino_consistency_score
            out.update(dino_consistency_score(frames))
        except Exception as e:  # noqa: BLE001 - held-out metric is optional, never fatal
            out["dino_error"] = f"{type(e).__name__}: {e}"
    return out
