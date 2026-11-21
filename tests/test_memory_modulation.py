"""MemoryModulator (release schedule + static/dynamic split guidance) against the REAL diffusers
LTXConditionPipeline with tiny random weights. These pin down the wiring and the algebra; they say
nothing about whether either lever helps real video."""
import numpy as np
import pytest
import torch
from PIL import Image

from ltx_baseline.generate import make_generator
from ltx_baseline.memory import (MemoryGuidance, MemoryItem, build_conditions, extra_token_count,
                                 make_condition_pipeline)
from ltx_baseline.memory_modulation import MemoryModulator, latent_token_shape, split_dc_ac

W = H = 64
FRAMES = 25
FPS = 8


@pytest.fixture(scope="module")
def cpipe(tiny_pipe):
    return make_condition_pipeline(tiny_pipe)


def _imgs(n, seed=0):
    rng = np.random.default_rng(seed)
    return [Image.fromarray((rng.random((H, W, 3)) * 255).astype("uint8")) for _ in range(n)]


def _latents(cp, handoff, items, *, steps=4, seed=3):
    return cp(conditions=build_conditions(handoff, items), prompt="x", width=W, height=H, num_frames=FRAMES,
              frame_rate=FPS, num_inference_steps=steps, guidance_scale=1.0, generator=make_generator(seed),
              image_cond_noise_scale=0.0, output_type="latent", max_sequence_length=16).frames


def test_latent_token_shape_matches_the_transformer_token_count(tiny_pipe):
    f, h, w = latent_token_shape(tiny_pipe, FRAMES, H, W)
    assert (f, h, w) == ((FRAMES - 1) // 4 + 1, H // 4, W // 4)


def test_split_dc_ac_is_an_exact_decomposition():
    f, h, w, c = 5, 3, 2, 4
    delta = torch.randn(2, f * h * w, c)
    dc, ac = split_dc_ac(delta, (f, h, w))
    assert torch.allclose(dc + ac, delta, atol=1e-6)
    d5, a5 = dc.reshape(2, f, h * w, c), ac.reshape(2, f, h * w, c)
    assert torch.allclose(d5[:, 1:], d5[:, 1:2].expand_as(d5[:, 1:]))      # dc is constant over the free frames
    assert torch.allclose(a5[:, 1:].mean(dim=1), torch.zeros(2, h * w, c), atol=1e-6)
    # the pinned first frame does not bias the static part: the mean is over frames 1.. only
    assert torch.allclose(d5[:, 1], delta.reshape(2, f, h * w, c)[:, 1:].mean(dim=1), atol=1e-6)
    assert torch.equal(a5[:, 0], torch.zeros_like(a5[:, 0])) and torch.allclose(d5[:, 0], delta.reshape(2, f, h * w, c)[:, 0])
    # a single latent frame degenerates cleanly (no frame to skip)
    one = torch.randn(1, 1 * h * w, c)
    dc1, ac1 = split_dc_ac(one, (1, h, w))
    assert torch.allclose(dc1, one) and torch.allclose(ac1, torch.zeros_like(one))
    with pytest.raises(ValueError):
        split_dc_ac(delta, (f, h, w + 1))


def test_default_modulator_is_a_noop(tiny_pipe, cpipe):
    a, b = _imgs(2)
    items = [MemoryItem(b, -12)]
    base = _latents(cpipe, a, items)
    with MemoryModulator(cpipe, extra_token_count(tiny_pipe, 1, H, W), total_steps=4) as m:
        out = _latents(cpipe, a, items)
    assert torch.allclose(base, out, atol=1e-6) and set(m.stats["trace"]) == {"plain"}


def test_release_trace_follows_the_window(tiny_pipe, cpipe):
    a, b = _imgs(2)
    e = extra_token_count(tiny_pipe, 1, H, W)
    items = [MemoryItem(b, -12)]
    with MemoryModulator(cpipe, e, 4, window=(0.0, 0.5)) as early:
        _latents(cpipe, a, items)
    with MemoryModulator(cpipe, e, 4, window=(0.5, 1.0)) as late:
        _latents(cpipe, a, items)
    assert early.stats["trace"] == ["plain", "plain", "released", "released"]
    assert late.stats["trace"] == ["released", "released", "plain", "plain"]
    assert early.stats["errors"] == [] and late.stats["errors"] == []


def test_releasing_memory_for_every_step_reproduces_the_no_memory_run(tiny_pipe, cpipe):
    a, b = _imgs(2)
    none = _latents(cpipe, a, [])
    with MemoryModulator(cpipe, extra_token_count(tiny_pipe, 1, H, W), 4, window=(0.0, 0.0)) as m:
        out = _latents(cpipe, a, [MemoryItem(b, -12)])
    assert set(m.stats["trace"]) == {"released"}
    assert torch.allclose(none, out, atol=1e-4), (none - out).abs().max()


def test_partial_release_differs_from_both_extremes(tiny_pipe, cpipe):
    a, b = _imgs(2)
    e = extra_token_count(tiny_pipe, 1, H, W)
    items = [MemoryItem(b, -12)]
    none, full = _latents(cpipe, a, []), _latents(cpipe, a, items)
    with MemoryModulator(cpipe, e, 4, window=(0.0, 0.5)):
        part = _latents(cpipe, a, items)
    assert not torch.allclose(part, none, atol=1e-5) and not torch.allclose(part, full, atol=1e-5)


def test_equal_weights_equal_ordinary_memory_guidance(tiny_pipe, cpipe):
    a, b = _imgs(2)
    e = extra_token_count(tiny_pipe, 1, H, W)
    items = [MemoryItem(b, -12)]
    with MemoryGuidance(cpipe, n_extra=e, weight=2.0):
        ref = _latents(cpipe, a, items)
    with MemoryModulator(cpipe, e, 4, w_dc=2.0, w_ac=2.0) as m:
        out = _latents(cpipe, a, items)
    assert set(m.stats["trace"]) == {"guided"} and torch.allclose(ref, out, atol=1e-5)


def test_split_guidance_is_linear_in_each_knob(tiny_pipe, cpipe):
    """One Euler step: x(a, b) = x(0,0) + a * Dc + b * Ac, so the two knobs act independently."""
    a, b = _imgs(2)
    e = extra_token_count(tiny_pipe, 1, H, W)
    shape = latent_token_shape(tiny_pipe, FRAMES, H, W)
    items = [MemoryItem(b, -12)]

    def run(w_dc, w_ac):
        with MemoryModulator(cpipe, e, 1, w_dc=w_dc, w_ac=w_ac, shape=shape) as m:
            out = _latents(cpipe, a, items, steps=1)
        assert m.stats["errors"] == [], m.stats["errors"]
        return out

    x00, x10, x01 = run(0.0, 0.0), run(1.0, 0.0), run(0.0, 1.0)
    pred = x00 + 2.0 * (x10 - x00) + 0.5 * (x01 - x00)
    assert torch.allclose(run(2.0, 0.5), pred, atol=1e-4)
    # and the two parts together are ordinary memory (w = 1)
    assert torch.allclose(run(1.0, 1.0), x00 + (x10 - x00) + (x01 - x00), atol=1e-4)
    # the knobs are genuinely different directions
    assert not torch.allclose(x10, x01, atol=1e-5)


def test_missing_shape_falls_back_and_restores_forward(tiny_pipe, cpipe):
    a, b = _imgs(2)
    orig = cpipe.transformer.forward
    with MemoryModulator(cpipe, extra_token_count(tiny_pipe, 1, H, W), 4, w_dc=2.0, w_ac=0.5) as m:    # no shape
        out = _latents(cpipe, a, [MemoryItem(b, -12)])
    assert cpipe.transformer.forward == orig
    assert torch.isfinite(out).all() and len(m.stats["errors"]) == 4 and "shape" in m.stats["errors"][0]


def test_invalid_window_is_rejected(tiny_pipe, cpipe):
    with pytest.raises(ValueError):
        MemoryModulator(cpipe, 4, 4, window=(0.8, 0.2))
