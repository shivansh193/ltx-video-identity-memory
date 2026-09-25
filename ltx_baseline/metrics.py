"""Pure-Python pieces of the LTX baseline harness that don't need a GPU or LTX itself.

This is the reference implementation: notebooks/ltxv_2b_distilled_baseline.ipynb inlines
the same logic (Kaggle notebooks can't `pip install` this private repo), but this module
is what tests/test_metrics.py actually exercises. If you change the metric, change it here
first, run the tests, then copy the change into the notebook's build script.
"""
from __future__ import annotations

import cv2
import numpy as np

# LTX constraints: height & width must be divisible by 32; num_frames must be 8*k + 1
# (the VAE has a temporal compression factor of 8).
FRAME_GRID = 8
MIN_FRAMES = 9
DIM_GRID = 32

# Every clip is downsampled to this fixed (w, h) before flow is computed, so the score is
# comparable across clips generated at different resolutions.
FLOW_ANALYSIS_WH = (256, 160)  # keeps the 16:10 aspect of the harness's base resolution


def snap_frames(seconds: float, fps: int = 24) -> int:
    """Round a duration in seconds to the nearest valid LTX frame count (8k+1)."""
    n = int(round(seconds * fps))
    n = max(MIN_FRAMES, n)
    n = int(round((n - 1) / FRAME_GRID) * FRAME_GRID + 1)
    return n


def snap_dim(x: float) -> int:
    """Round a pixel dimension down to a multiple of 32."""
    return max(DIM_GRID, (int(x) // DIM_GRID) * DIM_GRID)


def temporal_consistency_score(frames, analysis_wh=FLOW_ANALYSIS_WH) -> dict:
    """
    frames: list of RGB images, anything array(...)-convertible via np.asarray
            (PIL.Image.Image or ndarray both work).
    Returns (magnitudes in pixels/step at the analysis resolution):
      flow_mag_mean -> average per-step mean flow magnitude   (overall MOTION ENERGY)
      flow_mag_var  -> variance of the per-step series        (absolute jitter)
      flow_mag_std  -> sqrt of the above
      flow_mag_max  -> largest single per-step value          (worst glitch)
      flow_cv       -> std / mean  ==> SCALE-FREE jitter: "how bumpy is the motion
                       *relative to how much motion there is*". Comparable across clips
                       with different motion energy. LOWER = steadier.
      per_step_flow_mag -> the full series, for a timeline plot.
    Dense Farneback flow is parameter-light and deterministic; the variance of its
    magnitude over time is a cheap proxy for popping / warping / drift.
    """
    aw, ah = analysis_wh
    grays = []
    for f in frames:
        arr = np.asarray(f.convert("RGB") if hasattr(f, "convert") else f)
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        grays.append(cv2.resize(gray, (aw, ah), interpolation=cv2.INTER_AREA))

    per_step = []
    for a, b in zip(grays[:-1], grays[1:]):
        flow = cv2.calcOpticalFlowFarneback(
            a, b, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
        )
        mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
        per_step.append(float(mag.mean()))

    per_step = np.asarray(per_step, dtype=np.float64)
    mean = float(per_step.mean()) if per_step.size else 0.0
    std = float(per_step.std()) if per_step.size else 0.0
    return {
        "flow_mag_mean": mean,
        "flow_mag_var": float(per_step.var()) if per_step.size else 0.0,
        "flow_mag_std": std,
        "flow_mag_max": float(per_step.max()) if per_step.size else 0.0,
        "flow_cv": (std / mean) if mean > 1e-9 else 0.0,
        "n_pairs": int(per_step.size),
        "per_step_flow_mag": [round(x, 4) for x in per_step.tolist()],
    }
