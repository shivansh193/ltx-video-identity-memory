# --- 2c. Shared helpers ----------------------------------------------------------
import gc, json, time
import numpy as np
from diffusers.utils import export_to_video

from ltx_baseline.evaluate import clip_metrics
from ltx_baseline.generate import generate_frames, make_generator

NEG = "worst quality, blurry, jittery, distorted, watermark, text"
IMG_H, IMG_W = snap_dim(BASE_H), snap_dim(BASE_W)

LTX2_SIGMAS = None
if FAMILY == "ltx2" and MODEL_CFG.get("ltx2_distilled"):
    from diffusers.pipelines.ltx2.utils import DISTILLED_SIGMA_VALUES
    LTX2_SIGMAS = DISTILLED_SIGMA_VALUES


def _sync():
    if CUDA and not SMOKE_TEST:
        torch.cuda.synchronize()


def cleanup():
    gc.collect()
    if CUDA:
        torch.cuda.empty_cache()


def timed_generate(image, prompt, seed, num_frames, *, steps=None, generator=None, **kw):
    """-> (frames, seconds). Same call path for every experiment, so timings are comparable."""
    cleanup(); _sync()
    t0 = time.perf_counter()
    frames = generate_frames(
        pipe, image=image, prompt=prompt, width=IMG_W, height=IMG_H, num_frames=num_frames,
        steps=(steps if (steps and FAMILY == "ltx1") else NUM_STEPS), guidance=GUIDANCE, seed=seed,
        device=GEN_DEVICE, negative_prompt=NEG, fps=FPS, ltx2_sigmas=LTX2_SIGMAS,
        max_sequence_length=(16 if SMOKE_TEST else None), generator=generator, **kw)
    _sync()
    return frames, time.perf_counter() - t0


def save_clip(frames, name):
    path = OUT_DIR / f"{name}.mp4"
    export_to_video(frames, str(path), fps=FPS)
    return str(path)


def looks_degenerate(frames):
    """Catches black / flat / NaN-decoded clips. (The old np.isfinite check was a no-op on uint8 frames.)"""
    idx = sorted({0, len(frames) // 2, len(frames) - 1})
    arr = np.stack([np.asarray(frames[i].convert("RGB"), dtype=np.float32) for i in idx])
    return bool(arr.mean() < 3.0 or arr.std() < 1.0)


def slim(m, keep_series=False):
    """Metrics without the long per-step arrays (they bloat tables/JSON) unless asked."""
    return {k: v for k, v in m.items() if keep_series or not (k.startswith("per_") or k == "n_pairs")}


def mean_over(records, keys):
    return {k: float(np.mean([r[k] for r in records if k in r])) for k in keys if any(k in r for r in records)}


print(f"helpers ready | generation {IMG_W}x{IMG_H} | LTX-2 sigmas: {'distilled' if LTX2_SIGMAS else 'n/a'}")
