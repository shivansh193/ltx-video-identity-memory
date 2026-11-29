# --- Avatar helpers: masks, pinned generation, one row per clip --------------------------------------------------
import pandas as pd

from ltx_baseline.avatar import (LatentPin, avatar_metrics, background_curve, box_mask, change_mask, composite, face_box,
                                 mask_area, static_latents, token_weights)
from ltx_baseline.avatar_hypotheses import (a1_pin_beats_paste, a2_required_pixels_only, a3_avatar_chains, b1_face_memory,
                                             b2_face_memory_chains, c1_gated_tracked_chains, d1_new_identities_full,
                                             d2_new_identities_memory)
from ltx_baseline.eval_dino import _embed_dino, dino_similarity_curve
from ltx_baseline.eval_features import anchor_similarity_curve
from ltx_baseline.memory_eval import late_mean
from ltx_baseline.memory_hypotheses import format_report
from ltx_baseline.memory_modulation import latent_token_shape
from ltx_baseline.metrics import temporal_consistency_score
from ltx_baseline.selection import write_blind_rating_sheet

def crop_resize(img, w, h, vertical=0.5):
    """Crop to the target aspect ratio (vertical: 0 keeps the top, 0.5 the centre, 1 the bottom), then resize."""
    W, H = img.size
    target = w / h
    if W / H > target:
        nw = int(round(H * target)); x0 = (W - nw) // 2; box = (x0, 0, x0 + nw, H)
    else:
        nh = int(round(W / target)); y0 = int(round((H - nh) * vertical)); box = (0, y0, W, y0 + nh)
    return img.crop(box).resize((w, h), Image.LANCZOS)


def load_avatar(name):
    """Real avatar-like stills from scikit-image's bundled data (offline, no download); a synthetic scene in smoke mode or on failure."""
    if not SMOKE_TEST and name in ("portrait", "cat"):
        try:
            from skimage import data as _sk
            arr = _sk.astronaut() if name == "portrait" else _sk.chelsea()
            return crop_resize(Image.fromarray(np.asarray(arr).astype("uint8")).convert("RGB"), IMG_W, IMG_H, AV_CROP_TOP[name])
        except Exception as e:  # noqa: BLE001 - a synthetic stand-in would silently void the avatar premise: fail loudly instead
            raise RuntimeError(f"avatar image {name!r} needs scikit-image's bundled data (pip install scikit-image): {e}") from e
    return synth_scene(IMG_H, IMG_W, {"portrait": (135, 180, 235), "cat": (200, 150, 120), "scene": (110, 160, 200)}[name])


for _n in sorted(set(AV_IMAGES) | set(AV_CHAIN_IMAGES)):
    anchors[_n] = load_avatar(_n)
    prompts[_n] = AV_PROMPTS[_n]                      # the prompt describes the still (see a06): a mismatched prompt rebuilds the scene
print("avatar anchors:", {n: anchors[n].size for n in sorted(set(AV_IMAGES) | set(AV_CHAIN_IMAGES))})

try:
    _embed_dino([anchors[AV_IMAGES[0]]])
    USE_DINO = True
except Exception as e:  # noqa: BLE001 - offline / no weights: ResNet18 identity everywhere
    USE_DINO = False
    print(f"DINOv2 unavailable ({type(e).__name__}); identity uses ResNet18")

CLIP_N = frames_for(AV_CLIP_SECONDS)
CHAIN_SEG_N = frames_for(AV_CHAIN_SEG_SECONDS)
AV_UNITS = [(img, seed) for seed in AV_SEEDS for img in AV_IMAGES]
clip_paths = {}                                       # (unit, variant) -> mp4 on disk (not RAM)
av_rows, av_chain_rows, av_masks = [], [], {}
montage = {}                                          # unit -> {variant: last frame}, for the figure


def uid(img, seed):
    return f"{img}#s{seed}"


def show(df):
    display(df) if "display" in globals() else print(df.to_string())


def auto_mask(frames, ref, tag=""):
    """Change mask at AV_THRESH; if that finds (almost) nothing -- the 2B model barely moves on calm prompts -- retry at lower thresholds and
    say so. An empty mask would pin the whole frame and freeze the clip, which would 'win' every background metric for the wrong reason."""
    for thr in (AV_THRESH, 0.035, 0.025, 0.015):
        m = change_mask(frames, ref, thresh=thr)
        if mask_area(m) >= 0.01:
            if thr != AV_THRESH:
                print(f"   {tag}: threshold lowered {AV_THRESH} -> {thr} (area {mask_area(m):.1%})")
            return m
    print(f"   {tag}: the clip barely moves (no region above threshold 0.015): the mask is empty and pinned variants will be static")
    return m


def identity_curve(frames, ref):
    return dino_similarity_curve(frames, ref) if USE_DINO else anchor_similarity_curve(frames, ref)["per_frame_anchor_sim"]


def gen_pinned(handoff, ref, mask, prompt, seed, n):
    """Second pass: same seed, but outside `mask` the latents are pinned to the noised `ref` at every denoising step."""
    shape = latent_token_shape(pipe, n, IMG_H, IMG_W)
    pin = LatentPin(static_latents(pipe, ref, n, IMG_H, IMG_W, EXEC_DEVICE), token_weights(mask, shape), seed=seed)
    frames, secs = gen(handoff, [], prompt, seed, n, callback=pin)
    if pin.calls != NUM_STEPS:
        print(f"WARNING: the pin ran on {pin.calls} of {NUM_STEPS} steps")
    return frames, secs


def plan(n_gen, sec, label):
    print(f"[{label}] planned generations: {n_gen}  (~{n_gen * sec / 60:.0f} min at ~{sec}s each; estimate, never timed)")


def progress(tag, secs):
    try:
        import os as _os
        import psutil as _ps
        ram = f"{_ps.Process(_os.getpid()).memory_info().rss / 1e9:.1f}GB"
    except Exception:
        ram = "n/a"
    gpu = f"{torch.cuda.max_memory_allocated() / 1e9:.1f}GB" if torch.cuda.is_available() else "n/a"
    print(f"{tag}: {secs:.0f}s  rss={ram}  gpu_peak={gpu}", flush=True)
