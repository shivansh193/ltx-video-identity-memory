"""Avatar mode: frame 0 is the identity baseline, and only the pixels that need to change are allowed to change.

The memory study (docs/RESEARCH_RESULTS_RUN1.md) found that anything that pulls a clip toward its anchor through the
conditioning-token channel also freezes it. This module takes the other route: identity by construction. Pixels outside
a region of change are held at the reference image; only the region is generated.

  change_mask / face_box / box_mask   where is the subject allowed to change?
  composite                           paste the reference back outside the region (exact outside, pixel level)
  static_latents + LatentPin          the same thing inside the sampler: outside the region the latents are pinned to the
                                      noised reference at every denoising step (inpainting-style), so the model
                                      generates the region in harmony with a still background instead of being patched after
  avatar_metrics                      background drift, fraction of pixels that changed, motion inside the region, seam
                                      visibility at the region boundary

Training-free; nothing here touches the weights. The masks are a static spatial union (one region per clip).
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def _f32(img: Image.Image, size=None) -> np.ndarray:
    if size is not None and img.size != size:
        img = img.resize(size, Image.BICUBIC)
    return np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0


def _odd(k: int) -> int:
    return max(1, int(k) | 1)


# ---------------------------------------------------------------- masks -----------------------------------------
def change_mask(frames, ref: Image.Image, *, quantile: float = 0.9, thresh: float = 0.05, blur: int = 7, close: int = 15,
                dilate: int = 11, feather: int = 9, min_area_frac: float = 0.0005) -> np.ndarray:
    """Where does this clip move away from `ref`? -> float32 (H, W) in [0, 1] (1 = free to change).

    Per pixel: the `quantile` (over time) of the absolute colour difference to `ref`, blurred, thresholded, closed,
    dilated, small blobs removed, then feathered. A quantile rather than a max, so one noisy frame cannot light up a pixel."""
    size = frames[0].size
    r = _f32(ref, size)
    d = np.stack([np.abs(_f32(f) - r).mean(-1) for f in frames[1:] or frames])            # frame 0 is the reference itself
    d = np.quantile(d, quantile, axis=0).astype(np.float32)
    d = cv2.GaussianBlur(d, (0, 0), max(blur / 3.0, 0.1))
    m = (d > thresh).astype(np.uint8)
    if close > 1:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_odd(close), _odd(close))))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros_like(m)
    for k in range(1, n):
        if stats[k, cv2.CC_STAT_AREA] >= min_area_frac * m.size:
            keep[lab == k] = 1
    if dilate > 1:
        keep = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_odd(dilate), _odd(dilate))))
    out = keep.astype(np.float32)
    if feather > 1:
        out = cv2.GaussianBlur(out, (0, 0), feather / 3.0)
        out = np.clip(out * 1.5, 0.0, 1.0)                                                 # keep the core at 1.0 after feathering
    return out


def box_mask(h: int, w: int, box, feather: int = 9) -> np.ndarray:
    """Rectangular region (x0, y0, x1, y1) in pixels, feathered."""
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    m = np.zeros((h, w), np.float32)
    m[max(0, y0):min(h, y1), max(0, x0):min(w, x1)] = 1.0
    if feather > 1:
        m = np.clip(cv2.GaussianBlur(m, (0, 0), feather / 3.0) * 1.5, 0.0, 1.0)
    return m


def face_box(img: Image.Image, margin: float = 0.6):
    """Most confident frontal face (OpenCV Haar cascade, histogram-equalised), grown by `margin` of its size (head, hair, neck).
    None if no face. Picks by detector confidence, not by size: the largest candidate on a studio portrait was a false positive."""
    try:
        gray = cv2.equalizeHist(cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2GRAY))
        best = None
        for name in ("haarcascade_frontalface_default.xml", "haarcascade_frontalface_alt2.xml"):
            cc = cv2.CascadeClassifier(cv2.data.haarcascades + name)
            rects, _, weights = cc.detectMultiScale3(gray, scaleFactor=1.1, minNeighbors=6, minSize=(max(24, img.size[0] // 12),) * 2,
                                                     outputRejectLevels=True)
            for r, w in zip(rects, weights):
                if best is None or float(w) > best[1]:
                    best = (r, float(w))
            if best is not None:
                break
    except Exception:  # noqa: BLE001 - no cascade available: the caller falls back to the automatic mask
        return None
    if best is None:
        return None
    x, y, w, h = best[0]
    mx, my = margin * w, margin * h
    W, H = img.size
    return (max(0, x - mx), max(0, y - my), min(W, x + w + mx), min(H, y + h + my))


def mask_area(mask: np.ndarray, level: float = 0.5) -> float:
    return float((mask > level).mean())


# ------------------------------------------------------------ pixel level ---------------------------------------
def composite(frames, ref: Image.Image, mask: np.ndarray):
    """out = mask * frame + (1 - mask) * ref, per frame. Exact `ref` wherever mask == 0."""
    size = frames[0].size
    r = _f32(ref, size)
    m = mask if mask.shape == (size[1], size[0]) else cv2.resize(mask, size, interpolation=cv2.INTER_LINEAR)
    m = m[..., None]
    out = []
    for f in frames:
        a = m * _f32(f) + (1.0 - m) * r
        out.append(Image.fromarray(np.clip(a * 255.0 + 0.5, 0, 255).astype(np.uint8)))
    return out


# --------------------------------------------------------- latent level -----------------------------------------
def token_weights(mask: np.ndarray, shape: tuple[int, int, int], dilate_cells: int = 1, gain: float = 3.0) -> torch.Tensor:
    """Pixel mask -> per-token weight (F*h*w,) in [0, 1]: 1 = free, 0 = pinned to the reference.

    Area-pooled onto the latent grid, scaled so a cell that is partly in the region is free, and grown by `dilate_cells` so the
    model has room to blend. Latent frame 0 (the hard-conditioned hand-off frame) is left free: it is never overwritten."""
    f, h, w = shape
    m = torch.from_numpy(np.ascontiguousarray(mask, dtype=np.float32))[None, None]
    pooled = F.interpolate(m, size=(h, w), mode="area")
    pooled = (pooled * gain).clamp(0.0, 1.0)
    if dilate_cells > 0:
        k = 2 * dilate_cells + 1
        pooled = F.max_pool2d(pooled, k, stride=1, padding=dilate_cells)
    wt = pooled.reshape(1, h * w).expand(f, h * w).clone()
    wt[0] = 1.0
    return wt.reshape(-1)


def static_latents(pipe, ref: Image.Image, num_frames: int, height: int, width: int, device) -> torch.Tensor:
    """Packed, normalised latents of a *still* video of `ref` (num_frames copies) -- what the pinned region is held at.
    Shape (1, F*h*w, C), the layout the pipeline's own latents have."""
    vae = pipe.vae
    video = pipe.video_processor.preprocess_video([ref] * num_frames, height, width)
    home = next(vae.parameters()).device                      # under cpu-offload the VAE lives on the CPU between calls
    vae.to(device)
    try:
        with torch.no_grad():
            lat = vae.encode(video.to(device, vae.dtype)).latent_dist.mode()
            lat = pipe._normalize_latents(lat, vae.latents_mean, vae.latents_std, vae.config.scaling_factor)
    finally:
        vae.to(home)
    return pipe._pack_latents(lat, pipe.transformer_spatial_patch_size, pipe.transformer_temporal_patch_size).float().cpu()


class LatentPin:
    """`callback_on_step_end` for the LTX pipelines. After every denoising step, tokens with weight 0 are overwritten by the
    reference latents noised to the *next* step's level (flow matching: x_s = (1 - s) * x0 + s * eps, one fixed eps), so the
    pinned region follows the forward process and only the free region is generated. Soft weights blend.

    n_extra: tokens prepended to the clip's own (memory tokens), left untouched.
    Records `calls` and `last_sigma` so a run can prove the pin was applied at every step."""

    def __init__(self, static: torch.Tensor, weights: torch.Tensor, *, n_extra: int = 0, seed: int = 0):
        if static.shape[1] != weights.shape[0]:
            raise ValueError(f"static latents have {static.shape[1]} tokens but the weights have {weights.shape[0]}")
        self.static, self.w, self.n_extra, self.seed = static, weights, int(n_extra), int(seed)
        self._noise = None
        self.calls, self.sigmas = 0, []

    def __call__(self, pipe, step, timestep, kwargs):
        lat = kwargs["latents"]
        sig = pipe.scheduler.sigmas
        s = float(sig[min(step + 1, len(sig) - 1)])
        if self._noise is None:
            g = torch.Generator().manual_seed(self.seed)
            self._noise = torch.randn(self.static.shape, generator=g)
        target = ((1.0 - s) * self.static + s * self._noise).to(lat.device, lat.dtype)
        w = self.w.to(lat.device, lat.dtype)[None, :, None]
        clip = lat[:, self.n_extra:]
        if clip.shape[1] != target.shape[1]:
            raise ValueError(f"latent token count {clip.shape[1]} != pin target {target.shape[1]}")
        blended = w * clip + (1.0 - w) * target
        self.calls += 1
        self.sigmas.append(s)
        return {"latents": torch.cat([lat[:, :self.n_extra], blended], dim=1)}


# ------------------------------------------------------------- metrics ------------------------------------------
def _gray(img, size=None):
    return cv2.cvtColor((_f32(img, size) * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)


def masked_flow(frames, region: np.ndarray, analysis_w: int = 256) -> float:
    """Mean Farneback flow magnitude inside `region` (> 0.5), as a percentage of the frame diagonal, per step."""
    h0, w0 = region.shape
    s = analysis_w / float(w0)
    size = (analysis_w, max(8, int(round(h0 * s))))
    reg = cv2.resize(region, size, interpolation=cv2.INTER_AREA) > 0.5
    if reg.sum() == 0:
        return 0.0
    grays = [cv2.resize(_gray(f), size, interpolation=cv2.INTER_AREA) for f in frames]
    diag = float(np.hypot(*size))
    mags = []
    for a, b in zip(grays[:-1], grays[1:]):
        flow = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mags.append(float(np.linalg.norm(flow, axis=-1)[reg].mean()))
    return 100.0 * float(np.mean(mags)) / diag


def avatar_metrics(frames, ref: Image.Image, mask: np.ndarray, *, region: np.ndarray | None = None, changed_thresh: float = 12 / 255,
                   band: int = 9) -> dict:
    """mask: the region this clip was allowed to change. region: the region motion is measured in (default: mask) -- pass the
    *unconstrained* clip's change mask to compare variants on equal terms.

    bg_drift_mean / bg_drift_end : mean |frame - ref| (0-255) outside the mask, averaged over frames / on the last frame
    changed_frac                 : share of pixels that differ from ref by more than `changed_thresh`, averaged over frames
    region_motion                : flow inside `region`, % of diagonal per step
    seam_ratio                   : edge energy in a band around the mask boundary, clip / reference (1.0 = no visible seam)"""
    size = frames[0].size
    r = _f32(ref, size)
    m = mask if mask.shape == (size[1], size[0]) else cv2.resize(mask, size, interpolation=cv2.INTER_LINEAR)
    outside = m < 0.02
    reg = region if region is not None else m
    if reg.shape != (size[1], size[0]):
        reg = cv2.resize(reg, size, interpolation=cv2.INTER_LINEAR)
    diffs = [np.abs(_f32(f) - r) for f in frames]
    out_drift = [float(d[outside].mean() * 255) if outside.any() else 0.0 for d in diffs]
    changed = [float((d.max(-1) > changed_thresh).mean()) for d in diffs[1:]] or [0.0]
    core = (m > 0.5).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_odd(band), _odd(band)))
    ring = (cv2.dilate(core, k) - cv2.erode(core, k)).astype(bool)

    def edge(img_gray):
        gx = cv2.Sobel(img_gray.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(img_gray.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
        return np.hypot(gx, gy)

    if ring.any():
        e_ref = float(edge(_gray(ref, size))[ring].mean()) + 1e-6
        seam = float(np.mean([edge(_gray(f))[ring].mean() for f in frames[1:] or frames]) / e_ref)
    else:
        seam = float("nan")
    return {"bg_drift_mean": float(np.mean(out_drift)), "bg_drift_end": out_drift[-1], "changed_frac": float(np.mean(changed)),
            "region_motion": masked_flow(frames, reg), "seam_ratio": seam, "mask_area": mask_area(m)}


def background_curve(frames, ref: Image.Image, mask: np.ndarray) -> list[float]:
    """Per-frame mean |frame - ref| (0-255) outside the mask: how far the part that should not change has wandered over time."""
    size = frames[0].size
    r = _f32(ref, size)
    m = mask if mask.shape == (size[1], size[0]) else cv2.resize(mask, size, interpolation=cv2.INTER_LINEAR)
    outside = m < 0.02
    if not outside.any():
        return [0.0] * len(frames)
    return [float(np.abs(_f32(f) - r)[outside].mean() * 255) for f in frames]


# ------------------------------------------------- head tracking and gated selection ---------------------------------
def box_area_frac(box, w: int, h: int) -> float:
    x0, y0, x1, y1 = box
    return max(0.0, (x1 - x0) * (y1 - y0)) / float(w * h)


def union_box(a, b, w: int, h: int):
    return (max(0.0, min(a[0], b[0])), max(0.0, min(a[1], b[1])), min(float(w), max(a[2], b[2])), min(float(h), max(a[3], b[3])))


def track_box(handoff: Image.Image, ref_box, *, max_area: float = 0.5, margin: float = 0.6):
    """Region for the next segment: the reference face box grown to include where the head is NOW (detected on the hand-off frame).
    No detection -> the reference box. If the union would cover more than `max_area` of the frame (a false detection, or the head ran
    away) the reference box is kept: the region must stay a region."""
    w, h = handoff.size
    det = face_box(handoff, margin=margin)
    if det is None:
        return tuple(ref_box)
    u = union_box(ref_box, det, w, h)
    return u if box_area_frac(u, w, h) <= max_area else tuple(ref_box)


def face_inside(img: Image.Image, region: np.ndarray, level: float = 0.5) -> bool:
    """False only if a face is detected AND its centre lies outside the region. No detection (head turned, blur) is 'cannot tell' -> True."""
    det = face_box(img, margin=0.0)
    if det is None:
        return True
    cx, cy = int(round((det[0] + det[2]) / 2)), int(round((det[1] + det[3]) / 2))
    h, w = region.shape
    return bool(region[min(max(cy, 0), h - 1), min(max(cx, 0), w - 1)] > level)


def select_gated(cands: list[dict], motion_frac: float = 0.7):
    """Best-of-N for one segment. cands: dicts with ident (higher better), motion (face-region flow), inside (head still in the region).
    Gate: inside AND motion >= motion_frac x the median candidate motion (a frozen face cannot win on identity). Among those, the
    highest identity. If nobody passes, the highest-identity candidate that is inside, else the highest identity. -> (index, gated)."""
    motions = sorted(c["motion"] for c in cands)
    med = motions[len(motions) // 2]
    ok = [i for i, c in enumerate(cands) if c["inside"] and c["motion"] >= motion_frac * med]
    if ok:
        return max(ok, key=lambda i: cands[i]["ident"]), True
    inside = [i for i, c in enumerate(cands) if c["inside"]] or list(range(len(cands)))
    return max(inside, key=lambda i: cands[i]["ident"]), False


# ---- adaptive memory strength and the seam-jump measure (replication round 2) ---------------------------------------------------------
ADAPT_D0, ADAPT_D1 = 0.10, 0.30        # fixed before the run: no memory below 0.10 drift, full strength from 0.30
# The same controller driven by a face-recognition score (FaceNet) instead of DINOv2. FaceNet similarity falls much further than DINOv2 for the same
# visible change (a different person scores about 0.2 to 0.4), so the thresholds are wider; chosen from the earlier re-score of existing clips
# (rescore_facenet.json), before the run that tests them: no memory above FaceNet similarity 0.85, full strength from 0.55.
FR_ADAPT_D0, FR_ADAPT_D1 = 0.15, 0.45


def adaptive_strength(drift, d0=ADAPT_D0, d1=ADAPT_D1, min_strength=0.05):
    """Memory strength for the next segment from how far the hand-off face has drifted (1 - similarity to the reference face): 0 below d0, 1 from d1
    on, linear in between. Strengths under `min_strength` mean the memory token is left out. Drift is clipped to >= 0."""
    d = max(float(drift), 0.0)
    if d <= d0:
        return 0.0
    s = min(1.0, (d - d0) / max(d1 - d0, 1e-9))
    return s if s >= min_strength else 0.0


def seam_jump_ratio(frames, boundaries):
    """How visible the segment seams are: the mean absolute pixel change across each seam divided by the median change between consecutive frames.
    `boundaries` are the indices of the first frame of every segment after the first. Around 1 means the seam looks like any other step; large
    means a jump cut. Frames: list of PIL images or arrays."""
    arr = [np.asarray(f, dtype=np.float32) for f in frames]
    steps = np.array([np.abs(arr[i] - arr[i - 1]).mean() for i in range(1, len(arr))])
    if len(steps) == 0 or not boundaries:
        return float("nan")
    med = max(float(np.median(steps)), 1e-6)
    return float(np.mean([steps[b - 1] for b in boundaries if 1 <= b <= len(steps)]) / med)
