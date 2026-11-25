"""Memory for chained LTX-Video generation, built on LTX's *native* conditioning primitives.

Not new machinery -- LTXConditionPipeline already implements, training-free:
  * frame_index == 0 : the condition is pinned IN PLACE at the clip start (our "handoff" frame);
  * frame_index != 0 : a single-image condition is appended as EXTRA TOKENS at the front of the
    sequence, carrying its own temporal coordinate (frame_index, in pixel frames, added directly
    -- there is no negative-index wrapping, so -12 means "12 frames before the clip starts" and
    num_frames + 12 means "12 frames after it ends");
  * `strength` s in [0, 1]: the condition starts at noise level (1 - s) and is denoised along
    with everything else once the sampler reaches that level. s = 1 is a clean, fixed condition.
This module only decides WHAT to inject, WHERE (coordinate), HOW STRONGLY, and optionally steers
HOW MUCH the model listens to it (MemoryGuidance). The research question is whether a model that
was never trained for out-of-window memory tokens uses them usefully.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from PIL import Image

from .generate import make_generator


def center_crop_resize(img: Image.Image, width: int, height: int) -> Image.Image:
    """Fit `img` to width x height by centre-cropping to the target aspect, not by stretching."""
    img = img.convert("RGB")
    w, h = img.size
    target = width / height
    if w / h > target:
        nw = int(round(h * target)); x0 = (w - nw) // 2
        img = img.crop((x0, 0, x0 + nw, h))
    else:
        nh = int(round(w / target)); y0 = (h - nh) // 2
        img = img.crop((0, y0, w, y0 + nh))
    return img.resize((width, height), Image.LANCZOS)


@dataclass
class MemoryItem:
    image: Image.Image
    frame_index: int            # coordinate in pixel frames; must not be 0 (0 = in-place handoff)
    strength: float = 1.0
    label: str = "mem"


def placements(num_frames: int, offset: int = 12) -> dict[str, int]:
    """Candidate coordinates for one memory token, relative to a clip of `num_frames` frames."""
    return {
        "past": -offset,                  # before the clip (StoryMem-style: memory outside the timeline)
        "early": max(1, offset // 3),     # right after the pinned handoff frame
        "mid": num_frames // 2,
        "end": num_frames - 1,            # inside the clip, at its last frame
        "future": num_frames + offset,    # after the clip (Lookahead-Anchoring-style target)
    }


def strength_policy(kind: str, base: float, age: float = 0.0, tau: float = 1.5) -> float:
    """Memory strength as a function of age (in segments). fixed | exp | linear."""
    if kind == "fixed":
        return base
    if kind == "exp":
        return base * math.exp(-age / tau)
    if kind == "linear":
        return max(0.0, base * (1.0 - age / (2.0 * tau)))
    raise ValueError(f"unknown strength policy {kind!r}")


def build_conditions(handoff: Image.Image, items: list[MemoryItem]):
    from diffusers.pipelines.ltx.pipeline_ltx_condition import LTXVideoCondition

    for it in items:
        if it.frame_index == 0:
            raise ValueError("a MemoryItem at frame_index 0 would collide with the pinned handoff frame")
        if not 0.0 <= it.strength <= 1.0:
            raise ValueError(f"strength must be in [0, 1], got {it.strength}")
    conds = [LTXVideoCondition(image=handoff, frame_index=0, strength=1.0)]
    conds += [LTXVideoCondition(image=m.image, frame_index=m.frame_index, strength=m.strength) for m in items]
    return conds


def make_condition_pipeline(pipe):
    """A LTXConditionPipeline sharing every module (and offload hook) with an already-loaded I2V
    pipeline -- no second copy of the weights."""
    from diffusers import LTXConditionPipeline

    cp = LTXConditionPipeline(**pipe.components)
    cp.set_progress_bar_config(disable=True)
    return cp


def extra_token_count(pipe, n_items: int, height: int, width: int) -> int:
    """Tokens that n single-image memory items add to the front of the sequence (patch sizes 1)."""
    lh, lw = height // pipe.vae_spatial_compression_ratio, width // pipe.vae_spatial_compression_ratio
    ps = pipe.transformer_spatial_patch_size
    return n_items * (lh // ps) * (lw // ps)


def generate_with_memory(cpipe, handoff, items, prompt, *, width, height, num_frames, steps, guidance,
                         seed, device="cpu", fps=24, negative_prompt=None, image_cond_noise_scale=0.15,
                         frame_rate_scale=1.0, max_sequence_length=None, generator=None, base_pipe=None,
                         callback_on_step_end=None):
    """frame_rate_scale > 1 compresses the time axis of the positional encoding (the pipeline uses
    `frame_rate` only to turn frame indices into seconds) -- the D6 positional-interpolation lever."""
    kw = dict(conditions=build_conditions(handoff, items), prompt=prompt, width=width, height=height,
              num_frames=num_frames, frame_rate=float(fps) * frame_rate_scale, num_inference_steps=steps,
              guidance_scale=guidance, generator=generator or make_generator(seed, device),
              image_cond_noise_scale=image_cond_noise_scale, output_type="pil")
    if negative_prompt:
        kw["negative_prompt"] = negative_prompt
    if callback_on_step_end is not None:
        kw["callback_on_step_end"], kw["callback_on_step_end_tensor_inputs"] = callback_on_step_end, ["latents"]
    if max_sequence_length is not None:
        kw["max_sequence_length"] = max_sequence_length
    frames = cpipe(**kw).frames[0]
    if base_pipe is not None:
        base_pipe.maybe_free_model_hooks()
    return frames


class MemoryGuidance:
    """Memory-CFG: steer how much the model listens to the memory tokens.

        v = v_without + w * (v_with - v_without)

    where v_with is the normal prediction and v_without is a second forward pass with the first
    `n_extra` (memory) tokens removed from the sequence (their coordinates and timesteps too). The
    pinned handoff frame is NOT removed, so w only controls the *extra* memory. w = 1 is a no-op,
    w = 0 behaves like having no memory, w > 1 amplifies it. Analogous to history guidance, but
    training-free; costs one extra forward pass per guided step. Any failure falls back to the
    unguided prediction.
    """

    def __init__(self, pipe, n_extra: int, weight: float = 2.0, steps: int | None = None):
        self.pipe, self.n_extra, self.weight, self.steps = pipe, int(n_extra), float(weight), steps
        self._orig, self._calls = None, 0
        self.stats = {"guided_steps": 0, "skipped": 0, "errors": []}

    def __enter__(self):
        self._orig = self.pipe.transformer.forward
        self.pipe.transformer.forward = self._wrapped
        return self

    def __exit__(self, *exc):
        self.pipe.transformer.forward = self._orig
        return False

    @staticmethod
    def _sample(out):
        if isinstance(out, (tuple, list)):
            return out[0]
        return out.sample if hasattr(out, "sample") else out

    def _wrapped(self, hidden_states, encoder_hidden_states, timestep, *args, **kwargs):
        call = self._calls
        self._calls += 1
        off = (self.weight == 1.0 or self.n_extra <= 0 or hidden_states.shape[1] <= self.n_extra
               or (self.steps is not None and call >= self.steps))
        if off:
            return self._orig(hidden_states, encoder_hidden_states, timestep, *args, **kwargs)
        try:
            e = self.n_extra
            out_mem = self._orig(hidden_states, encoder_hidden_states, timestep, *args, **kwargs)
            kw2 = dict(kwargs)
            if kw2.get("video_coords") is not None:
                kw2["video_coords"] = kw2["video_coords"][..., e:]
            out_no = self._orig(hidden_states[:, e:], encoder_hidden_states, timestep[:, e:], *args, **kw2)
            v_mem, v_no = self._sample(out_mem), self._sample(out_no)
            guided = torch.cat([v_mem[:, :e], v_no + self.weight * (v_mem[:, e:] - v_no)], dim=1)
            self.stats["guided_steps"] += 1
            if isinstance(out_mem, (tuple, list)):
                return (guided, *out_mem[1:])
            return type(out_mem)(sample=guided)
        except Exception as ex:  # noqa: BLE001 - guidance must never lose a run
            self.stats["skipped"] += 1
            self.stats["errors"].append(f"{type(ex).__name__}: {ex}")
            return self._orig(hidden_states, encoder_hidden_states, timestep, *args, **kwargs)
