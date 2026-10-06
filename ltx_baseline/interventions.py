"""Training-free interventions for LTX-Video image-to-video, motivated by our run-2 result:
the distilled 2B model on a calm prompt produced an almost frozen clip (~0.5 px/step).

Both interventions work through public hooks only -- the `latents=` argument and
`callback_on_step_end` for low-pass conditioning, a wrapped `transformer.forward` for the
variance guidance -- so no diffusers internals are patched.

* LowPassConditioning (ALG-inspired). In LTXImageToVideoPipeline the image is latent frame 0,
  re-pinned (clean, timestep 0) at every step. Handing the model a fully sharp frame 0 from
  step 0 plausibly lets it take a "copy the image" shortcut (reported for I2V models by the
  Adaptive Low-Pass Guidance paper, CVPR 2026). We instead feed a blurred frame 0 early and
  anneal to the sharp one, so the final frame 0 is always the true image. This is our
  reimplementation of the idea for LTX's pinned-latent conditioning, not the paper's code.

* TemporalVarianceGuidance (FlowMo-inspired). FlowMo (NeurIPS 2025) lowers the patch-wise
  temporal variance of consecutive-frame latent differences using the model's own prediction.
  We implement that idea from the paper's abstract (we could not read its full text), adapted
  to LTX: the I2V conditioned frame is excluded, the loss is taken on the predicted clean
  latent x0 = x_t - sigma * v, and the update is a normalised gradient step applied for the
  first few (few-step distilled) denoising steps only.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter


# --------------------------------------------------------------------------- low-pass conditioning
@dataclass
class LowPassSchedule:
    sigma0: float = 12.0   # gaussian-blur radius (px of the generation resolution) at step 0
    frac: float = 0.4      # fraction of denoising steps that get a blurred condition

    def sigmas(self, num_steps: int) -> list[float]:
        """Length num_steps + 1: blur radius fed to the model at each step input, ending sharp.
        Linear decay over the first ceil(frac * num_steps) steps, then exactly 0."""
        k = max(1, int(-(-self.frac * num_steps // 1)))  # ceil
        out = []
        for i in range(num_steps + 1):
            out.append(0.0 if i >= k else self.sigma0 * (1.0 - i / k))
        return out


def blur_image(image: Image.Image, radius: float) -> Image.Image:
    return image if radius <= 0 else image.filter(ImageFilter.GaussianBlur(radius))


@dataclass
class LowPassConditioning:
    """Usage:
        lpc = LowPassConditioning.prepare(pipe, image, height=, width=, num_frames=, num_steps=,
                                          generator=gen, device=dev)
        pipe(image=image, latents=lpc.latents, callback_on_step_end=lpc.callback,
             callback_on_step_end_tensor_inputs=["latents"], ...)
    The generator must be the same freshly-seeded one a baseline call would use, so the noise
    (and therefore the A/B comparison) is identical apart from the condition schedule.
    """
    latents: torch.Tensor
    cond_idx: torch.Tensor                 # bool (seq,) -- tokens belonging to the pinned frame 0
    tokens: list[torch.Tensor]             # per step input, frame-0 tokens (B, n0, C)
    sigmas: list[float] = field(default_factory=list)

    @classmethod
    def prepare(cls, pipe, image: Image.Image, *, height: int, width: int, num_frames: int,
                num_steps: int, generator, device, schedule: LowPassSchedule | None = None):
        schedule = schedule or LowPassSchedule()
        sigmas = schedule.sigmas(num_steps)
        channels = pipe.transformer.config.in_channels

        def encode(img: Image.Image, gen):
            t = pipe.video_processor.preprocess(img, height=height, width=width)
            t = t.to(device=device, dtype=pipe.vae.dtype)
            return pipe.prepare_latents(
                t, 1, channels, height, width, num_frames, torch.float32, device, gen, None)

        base_latents, mask = encode(image, generator)          # consumes `generator` like a baseline call
        cond_idx = mask[0] > 0.5
        scratch = torch.Generator(device="cpu").manual_seed(0)  # blurred encodes must not touch it
        cache: dict[float, torch.Tensor] = {}
        tokens = []
        for s in sigmas:
            if s not in cache:
                lat = base_latents if s == 0 else encode(blur_image(image, s), scratch)[0]
                cache[s] = lat[:, cond_idx].clone()
            tokens.append(cache[s])

        latents0 = base_latents.clone()
        latents0[:, cond_idx] = tokens[0]
        return cls(latents=latents0, cond_idx=cond_idx.to(device), tokens=tokens, sigmas=sigmas)

    def callback(self, pipe, step: int, timestep, kwargs: dict) -> dict:
        nxt = min(step + 1, len(self.tokens) - 1)
        lat = kwargs["latents"]
        lat[:, self.cond_idx] = self.tokens[nxt].to(lat.device, lat.dtype)
        kwargs["latents"] = lat
        return kwargs


# ------------------------------------------------------------------ temporal variance guidance
def temporal_variance_loss(x: torch.Tensor, patch: int = 4, skip_first: int = 1,
                           eps: float = 1e-6) -> torch.Tensor:
    """x: (B, C, F, H, W) predicted clean latents. Penalises *uneven* frame-to-frame change.

    Per spatial position: magnitude of the change between consecutive frames (the conditioned
    frame is skipped -- its jump to frame 1 is large by construction). Magnitudes are pooled to
    patches, then the variance over time is averaged. Constant-velocity motion -> ~0; stop/go
    jitter -> large. Note a frozen video also scores ~0, which is why guidance is applied for
    a few early steps with a small step and judged with a motion-gated metric."""
    x = x[:, :, skip_first:]
    if x.shape[2] < 4:                      # need >= 3 diffs for a meaningful variance
        return x.sum() * 0.0
    d = x[:, :, 1:] - x[:, :, :-1]
    mag = d.pow(2).mean(dim=1).add(eps).sqrt()           # (B, T-1, H, W)
    if patch > 1:
        mag = F.avg_pool2d(mag, patch, ceil_mode=True)
    return mag.var(dim=1, unbiased=False).mean()


def unpack_tokens(h: torch.Tensor, f: int, hh: int, ww: int) -> torch.Tensor:
    """(B, F*H*W, C) -> (B, C, F, H, W); valid for patch_size == patch_size_t == 1 (LTX-Video)."""
    b, s, c = h.shape
    assert s == f * hh * ww, f"token count {s} != {f}*{hh}*{ww}"
    return h.view(b, f, hh, ww, c).permute(0, 4, 1, 2, 3)


class TemporalVarianceGuidance:
    """Context manager wrapping `pipe.transformer.forward`.

        with TemporalVarianceGuidance(pipe, lam=0.03, n_steps=3) as tvg:
            pipe(...)
        tvg.stats  # {'guided_steps': .., 'skipped': .., 'errors': [...], 'loss_before/after': [...]}

    On any failure (non-finite grad, OOM, unsupported patching) the step falls back to the
    unguided forward -- a guided run never crashes where a baseline run would not.
    """

    def __init__(self, pipe, lam: float = 0.03, n_steps: int = 3, patch: int = 4):
        self.pipe, self.lam, self.n_steps, self.patch = pipe, lam, n_steps, patch
        self._orig = None
        self._calls = 0
        self.stats = {"guided_steps": 0, "skipped": 0, "errors": [], "loss_before": [], "loss_after": []}

    def __enter__(self):
        tr = self.pipe.transformer
        self._orig = tr.forward
        cfg = tr.config
        self._supported = getattr(cfg, "patch_size", 1) == 1 and getattr(cfg, "patch_size_t", 1) == 1
        tr.forward = self._wrapped
        return self

    def __exit__(self, *exc):
        self.pipe.transformer.forward = self._orig
        return False

    @staticmethod
    def _velocity(out):
        if isinstance(out, (tuple, list)):
            return out[0]
        return out.sample if hasattr(out, "sample") else out

    def _wrapped(self, hidden_states, encoder_hidden_states, timestep, *args, **kwargs):
        call = self._calls
        self._calls += 1
        if call >= self.n_steps or self.lam <= 0 or not self._supported:
            return self._orig(hidden_states, encoder_hidden_states, timestep, *args, **kwargs)
        try:
            guided = self._guide(hidden_states, encoder_hidden_states, timestep, args, kwargs)
        except Exception as e:  # noqa: BLE001 - guidance is best-effort by design
            self.stats["errors"].append(f"{type(e).__name__}: {e}")
            guided = None
        if guided is None:
            self.stats["skipped"] += 1
            guided = hidden_states
        else:
            self.stats["guided_steps"] += 1
        return self._orig(guided, encoder_hidden_states, timestep, *args, **kwargs)

    def _guide(self, hidden_states, encoder_hidden_states, timestep, args, kwargs):
        f, hh, ww = kwargs["num_frames"], kwargs["height"], kwargs["width"]
        free = (timestep > 0).unsqueeze(-1)                       # (B, S, 1): not the pinned frame
        sigma = (timestep.float() / 1000.0).unsqueeze(-1)
        with torch.enable_grad():
            z = hidden_states.detach().clone().requires_grad_(True)
            v = self._velocity(self._orig(z, encoder_hidden_states, timestep, *args, **kwargs))
            x0 = z.float() - sigma * v.float()
            loss = temporal_variance_loss(unpack_tokens(x0, f, hh, ww), patch=self.patch)
            (grad,) = torch.autograd.grad(loss, z)
        grad = grad.float()
        if not torch.isfinite(grad).all():
            raise FloatingPointError("non-finite guidance gradient")
        mask = free.expand_as(grad)
        if not mask.any():
            return None
        g_rms = grad[mask].pow(2).mean().sqrt()
        z_rms = z.detach().float()[mask].pow(2).mean().sqrt()
        if g_rms < 1e-12:
            return None
        delta = self.lam * z_rms * grad / g_rms
        new = (z.detach().float() - delta * mask).to(hidden_states.dtype)
        self.stats["loss_before"].append(float(loss))
        with torch.no_grad():
            v2 = self._velocity(self._orig(new, encoder_hidden_states, timestep, *args, **kwargs))
            x02 = new.float() - sigma * v2.float()
            self.stats["loss_after"].append(
                float(temporal_variance_loss(unpack_tokens(x02, f, hh, ww), patch=self.patch)))
        return new
