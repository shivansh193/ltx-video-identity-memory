"""Tests for the training-free interventions. The pipeline tests run a REAL diffusers
LTXImageToVideoPipeline (tiny random weights) on CPU, so the hooks are exercised against the
installed diffusers version rather than a mock."""
import math

import pytest
import torch

from ltx_baseline.generate import generate_frames, make_generator
from ltx_baseline.interventions import (
    LowPassConditioning,
    LowPassSchedule,
    TemporalVarianceGuidance,
    temporal_variance_loss,
    unpack_tokens,
)

W = H = 64
FRAMES = 25      # 4k+1 for the tiny VAE (ratio 4) and 8k+1 for the real one
STEPS = 4


# ------------------------------------------------------------------------------- schedule
def test_schedule_decays_to_exactly_sharp():
    s = LowPassSchedule(sigma0=12.0, frac=0.4).sigmas(8)
    assert len(s) == 9
    assert s[0] == 12.0
    assert all(a >= b for a, b in zip(s, s[1:]))
    assert s[-1] == 0.0 and s[4:] == [0.0] * 5      # ceil(0.4*8)=4 blurred steps, then sharp
    assert sum(1 for x in s if x > 0) == 4


def test_schedule_always_ends_sharp_even_with_frac_one():
    assert LowPassSchedule(frac=1.0).sigmas(5)[-1] == 0.0


# ------------------------------------------------------------------------------- loss
def _video(velocities, c=3, h=8, w=8):
    """(1,C,F,H,W) with a per-step scalar displacement pattern."""
    frames, x = [], 0.0
    for v in [0.0, *velocities]:
        x += v
        frames.append(torch.full((c, h, w), x))
    return torch.stack(frames, dim=1).unsqueeze(0)


def test_loss_zero_for_constant_velocity_and_larger_for_jitter():
    steady = temporal_variance_loss(_video([1.0] * 8))
    jitter = temporal_variance_loss(_video([0.2, 2.0] * 4))
    assert steady < 1e-6
    assert jitter > steady + 0.05


def test_loss_ignores_the_conditioned_first_frame():
    v = _video([1.0] * 8)
    v[:, :, 0] += 100.0                      # huge jump into frame 1 must not count
    assert temporal_variance_loss(v) < 1e-6


def test_loss_is_zero_with_gradient_path_for_short_clips():
    x = torch.zeros(1, 3, 3, 4, 4, requires_grad=True)
    loss = temporal_variance_loss(x)
    loss.backward()
    assert float(loss) == 0.0 and x.grad is not None


def test_gradient_descent_on_the_loss_reduces_it():
    torch.manual_seed(0)
    x = torch.randn(1, 4, 9, 8, 8, requires_grad=True)
    before = float(temporal_variance_loss(x))
    for _ in range(25):
        (g,) = torch.autograd.grad(temporal_variance_loss(x), x)
        x = (x - 0.5 * g / (g.pow(2).mean().sqrt() + 1e-9) * 0.05).detach().requires_grad_(True)
    assert float(temporal_variance_loss(x)) < before


def test_unpack_tokens_matches_pipelines_own_packing(tiny_pipe):
    x = torch.randn(2, 8, 5, 4, 6)
    packed = tiny_pipe._pack_latents(x, 1, 1)
    assert torch.equal(unpack_tokens(packed, 5, 4, 6), x)


# ------------------------------------------------------------------------------- low-pass conditioning
def _latents_out(pipe, image, **kw):
    out = pipe(image=image, prompt="a test", width=W, height=H, num_frames=FRAMES,
               num_inference_steps=STEPS, guidance_scale=1.0, output_type="latent",
               max_sequence_length=16, **kw)
    return out.frames


def test_low_pass_with_zero_blur_reproduces_the_baseline(tiny_pipe, textured_image):
    base = _latents_out(tiny_pipe, textured_image, generator=make_generator(3))
    lpc = LowPassConditioning.prepare(
        tiny_pipe, textured_image, height=H, width=W, num_frames=FRAMES, num_steps=STEPS,
        generator=make_generator(3), device="cpu", schedule=LowPassSchedule(sigma0=0.0))
    out = _latents_out(tiny_pipe, textured_image, latents=lpc.latents,
                       callback_on_step_end=lpc.callback,
                       callback_on_step_end_tensor_inputs=["latents"])
    assert torch.allclose(base, out, atol=1e-5)


def test_low_pass_changes_early_condition_but_ends_on_the_true_image(tiny_pipe, textured_image):
    lpc = LowPassConditioning.prepare(
        tiny_pipe, textured_image, height=H, width=W, num_frames=FRAMES, num_steps=STEPS,
        generator=make_generator(3), device="cpu", schedule=LowPassSchedule(sigma0=6.0, frac=0.5))
    assert not torch.allclose(lpc.tokens[0], lpc.tokens[-1]), "blurred condition should differ"
    assert torch.equal(lpc.tokens[-1], lpc.tokens[-2])            # final steps are sharp

    out = _latents_out(tiny_pipe, textured_image, latents=lpc.latents,
                       callback_on_step_end=lpc.callback,
                       callback_on_step_end_tensor_inputs=["latents"], generator=make_generator(3))
    assert torch.allclose(out[:, lpc.cond_idx.cpu()], lpc.tokens[-1], atol=1e-6), \
        "decoded frame 0 must be the sharp image latent"


def test_low_pass_does_not_consume_the_baseline_noise_stream(tiny_pipe, textured_image):
    """Same seed -> same noise as a baseline call: a blurred encode must not advance the generator."""
    g1, g2 = make_generator(5), make_generator(5)
    LowPassConditioning.prepare(tiny_pipe, textured_image, height=H, width=W, num_frames=FRAMES,
                                num_steps=STEPS, generator=g1, device="cpu",
                                schedule=LowPassSchedule(sigma0=8.0))
    tiny_pipe.prepare_latents(
        tiny_pipe.video_processor.preprocess(textured_image, height=H, width=W).to(tiny_pipe.vae.dtype),
        1, tiny_pipe.transformer.config.in_channels, H, W, FRAMES, torch.float32, "cpu", g2, None)
    assert torch.equal(g1.get_state(), g2.get_state())


# ------------------------------------------------------------------------------- variance guidance
def _frames(pipe, image, seed=1):
    return generate_frames(pipe, image=image, prompt="a test", width=W, height=H, num_frames=FRAMES,
                           steps=STEPS, guidance=1.0, seed=seed, max_sequence_length=16)


def test_guidance_with_zero_strength_is_a_noop_and_restores_forward(tiny_pipe, textured_image):
    orig = tiny_pipe.transformer.forward
    base = _frames(tiny_pipe, textured_image)
    with TemporalVarianceGuidance(tiny_pipe, lam=0.0, n_steps=2) as tvg:
        out = _frames(tiny_pipe, textured_image)
    assert tiny_pipe.transformer.forward == orig
    assert tvg.stats["guided_steps"] == 0
    assert [list(f.getdata()) for f in base] == [list(f.getdata()) for f in out]


def test_guidance_runs_on_the_real_pipeline_and_lowers_the_loss(tiny_pipe, textured_image):
    with TemporalVarianceGuidance(tiny_pipe, lam=0.02, n_steps=2, patch=2) as tvg:
        frames = _frames(tiny_pipe, textured_image)
    st = tvg.stats
    assert len(frames) == FRAMES
    assert st["errors"] == []
    assert st["guided_steps"] == 2 and st["skipped"] == 0
    assert all(math.isfinite(x) for x in st["loss_before"] + st["loss_after"])
    assert sum(a <= b for a, b in zip(st["loss_after"], st["loss_before"])) >= 1
    assert tiny_pipe.transformer.forward != tvg._wrapped


def test_guidance_falls_back_instead_of_crashing(tiny_pipe, textured_image):
    with TemporalVarianceGuidance(tiny_pipe, lam=0.05, n_steps=1) as tvg:
        tvg._guide = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))   # simulate OOM etc.
        frames = _frames(tiny_pipe, textured_image)
    assert len(frames) == FRAMES
    assert tvg.stats["skipped"] == 1 and "RuntimeError" in tvg.stats["errors"][0]
