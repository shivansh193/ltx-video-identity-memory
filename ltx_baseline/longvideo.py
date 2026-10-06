"""Verifier-gated chaining for long image-to-video.

Single-shot long clips drift (Experiment 2). The naive alternative -- chain I2V segments,
each conditioned on the previous segment's last frame -- trades one problem for another:
errors compound (blur, colour shift, identity wander) with no cap. Two additions, both
training-free and both label-free:

  1. Per-segment best-of-N with the motion-gated verifier from selection.py, where the
     consistency terms include *anchor similarity* (identity drift vs. the ORIGINAL image,
     not vs. the previous segment) -- so a segment that wanders off the subject loses even
     if it is locally smooth.
  2. Handoff-frame choice: among the last `handoff_window` frames, hand off the sharpest one
     (Laplacian variance), because chained I2V otherwise inherits the softest, motion-blurred
     final frame.

The orchestration takes injected callables so it is unit-testable without a GPU.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .selection import Candidate, select_best


def sharpness(img) -> float:
    gray = cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def pick_handoff_index(frames, window: int = 4) -> int:
    """Index (into `frames`) of the sharpest of the last `window` frames."""
    start = max(0, len(frames) - window)
    return max(range(start, len(frames)), key=lambda i: sharpness(frames[i]))


@dataclass
class ChainResult:
    frames: list
    boundaries: list[int]                       # frame indices where a new segment starts
    segments: list[dict] = field(default_factory=list)


def chain_segments(generate_fn, metrics_fn, anchor_image, prompts, *, candidates_per_segment: int = 2,
                   base_seed: int = 42, handoff_window: int = 4,
                   higher_better=("feat_sim_min", "anchor_sim_min"), lower_better=("flow_cv",)) -> ChainResult:
    """generate_fn(image, prompt, seed) -> list[PIL.Image]
       metrics_fn(frames, anchor_image) -> dict with flow_mag_mean, flow_cv, feat_sim_min, anchor_sim_min
    """
    current = anchor_image
    all_frames: list = []
    boundaries: list[int] = []
    segments: list[dict] = []
    for s, prompt in enumerate(prompts):
        cands, clips = [], []
        for k in range(candidates_per_segment):
            seed = base_seed + 1000 * s + k
            frames = generate_fn(current, prompt, seed)
            cands.append(Candidate(index=k, seed=seed, metrics=metrics_fn(frames, anchor_image)))
            clips.append(frames)
        best, scores = select_best(cands, higher_better=higher_better, lower_better=lower_better)
        chosen = clips[best]
        boundaries.append(len(all_frames))
        # frame 0 of a chained segment IS the handoff frame -> already in the output
        all_frames.extend(chosen if s == 0 else chosen[1:])
        h = pick_handoff_index(chosen, handoff_window)
        segments.append({"segment": s, "prompt": prompt, "chosen": best, "seed": cands[best].seed,
                         "scores": [None if sc == float("-inf") else round(sc, 3) for sc in scores],
                         "handoff_index": h, "metrics": cands[best].metrics})
        current = chosen[h]
    return ChainResult(frames=all_frames, boundaries=boundaries, segments=segments)


def boundary_jump_ratio(per_step_flow: list[float], boundaries: list[int]) -> float | None:
    """Flow magnitude at segment seams relative to the clip's median step. ~1 = seamless;
    >>1 = visible pop at the join. per_step_flow[i] is the motion between frame i and i+1."""
    seams = [b - 1 for b in boundaries[1:] if 0 <= b - 1 < len(per_step_flow)]
    if not seams or not per_step_flow:
        return None
    med = float(np.median(per_step_flow)) or 1e-9
    return float(np.mean([per_step_flow[i] for i in seams]) / med)
