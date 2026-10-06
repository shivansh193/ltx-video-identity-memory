"""Tests for ltx_baseline.memory against the REAL diffusers LTXConditionPipeline (tiny random
weights). The point is to pin down our understanding of LTX's native memory primitives -- where a
memory token's coordinate lands, how many tokens it adds, what strength/frame_rate do -- before any
GPU time is spent interpreting results built on that understanding."""
import numpy as np
import pytest
import torch
from PIL import Image

from ltx_baseline.generate import make_generator
from ltx_baseline.memory import (
    MemoryGuidance,
    MemoryItem,
    build_conditions,
    center_crop_resize,
    extra_token_count,
    generate_with_memory,
    make_condition_pipeline,
    placements,
    strength_policy,
)

W = H = 64
FRAMES = 25          # 4k+1 for the tiny VAE (temporal ratio 4)
FPS = 8
STEPS = 3


@pytest.fixture(scope="module")
def cpipe(tiny_pipe):
    return make_condition_pipeline(tiny_pipe)


def _imgs(n, seed=0):
    rng = np.random.default_rng(seed)
    return [Image.fromarray((rng.random((H, W, 3)) * 255).astype("uint8")) for _ in range(n)]


class Recorder:
    """Records what the transformer actually receives."""

    def __init__(self, pipe):
        self.pipe, self.calls = pipe, []

    def __enter__(self):
        self.orig = self.pipe.transformer.forward

        def rec(hidden_states, encoder_hidden_states, timestep, *a, **k):
            self.calls.append({"S": hidden_states.shape[1], "coords": k["video_coords"].detach().clone(),
                               "timestep": timestep.detach().clone()})
            return self.orig(hidden_states, encoder_hidden_states, timestep, *a, **k)

        self.pipe.transformer.forward = rec
        return self

    def __exit__(self, *e):
        self.pipe.transformer.forward = self.orig


def _latents(cp, handoff, items, *, seed=3, steps=STEPS, noise=0.0, scale=1.0, num_frames=FRAMES):
    return cp(conditions=build_conditions(handoff, items), prompt="x", width=W, height=H, num_frames=num_frames,
              frame_rate=FPS * scale, num_inference_steps=steps, guidance_scale=1.0,
              generator=make_generator(seed), image_cond_noise_scale=noise, output_type="latent",
              max_sequence_length=16).frames


# ------------------------------------------------------------------------------ pure helpers
def test_center_crop_resize_fits_without_stretching():
    wide = Image.fromarray(np.tile(np.arange(200, dtype=np.uint8), (100, 1))[..., None].repeat(3, -1))
    out = center_crop_resize(wide, 64, 32)
    assert out.size == (64, 32)
    # a centred crop of a horizontal ramp keeps the middle of the ramp, not both ends
    assert 60 < np.asarray(out)[..., 0].mean() < 140
    tall = center_crop_resize(Image.new("RGB", (100, 300), "red"), 64, 32)
    assert tall.size == (64, 32)


def test_placements_are_ordered_and_outside_or_inside_the_clip_as_named():
    p = placements(73, offset=12)
    assert p["past"] < 0 < p["early"] < p["mid"] < p["end"] < 73 < p["future"]
    assert p["end"] == 72 and p["future"] == 85 and p["past"] == -12


def test_strength_policies():
    assert strength_policy("fixed", 0.8, age=5) == 0.8
    assert strength_policy("exp", 1.0, age=0) == 1.0
    assert strength_policy("exp", 1.0, age=3, tau=1.5) < strength_policy("exp", 1.0, age=1, tau=1.5)
    assert strength_policy("linear", 1.0, age=100) == 0.0
    with pytest.raises(ValueError):
        strength_policy("nope", 1.0)


def test_build_conditions_rejects_invalid_items():
    a, b = _imgs(2)
    with pytest.raises(ValueError):
        build_conditions(a, [MemoryItem(b, 0, 1.0)])          # would overwrite the handoff
    with pytest.raises(ValueError):
        build_conditions(a, [MemoryItem(b, 5, 1.5)])
    conds = build_conditions(a, [MemoryItem(b, -12, 0.5)])
    assert [c.frame_index for c in conds] == [0, -12] and conds[1].strength == 0.5


# ------------------------------------------------------------------------------ against the real pipeline
def test_extra_token_count_matches_what_the_transformer_sees(tiny_pipe, cpipe):
    a, b, c = _imgs(3)
    lat_tokens = ((FRAMES - 1) // 4 + 1) * (H // 4) * (W // 4)
    with Recorder(cpipe) as r0:
        _latents(cpipe, a, [])
    with Recorder(cpipe) as r2:
        _latents(cpipe, a, [MemoryItem(b, -12), MemoryItem(c, 20)])
    assert r0.calls[0]["S"] == lat_tokens
    assert r2.calls[0]["S"] == lat_tokens + extra_token_count(tiny_pipe, 2, H, W)
    assert extra_token_count(tiny_pipe, 2, H, W) == 2 * (H // 4) * (W // 4)


@pytest.mark.parametrize("name", ["past", "early", "mid", "end", "future"])
def test_memory_token_coordinate_is_frame_index_over_frame_rate(tiny_pipe, cpipe, name):
    a, b = _imgs(2)
    idx = placements(FRAMES, offset=12)[name]
    e = extra_token_count(tiny_pipe, 1, H, W)
    with Recorder(cpipe) as r:
        _latents(cpipe, a, [MemoryItem(b, idx)])
    t = r.calls[0]["coords"][0, 0]                    # time coordinate (seconds) of every token
    assert torch.allclose(t[:e], torch.full((e,), idx / FPS)), (name, t[:e].unique())
    if name == "past":
        assert (t[:e] < 0).all() and t[e:].min() >= 0                 # genuinely before the clip
    if name == "future":
        assert t[:e].min() > t[e:].max()                               # genuinely after the clip


def test_frame_rate_scale_compresses_the_time_axis(cpipe):
    a, = _imgs(1)
    with Recorder(cpipe) as r1:
        _latents(cpipe, a, [], scale=1.0)
    with Recorder(cpipe) as r2:
        _latents(cpipe, a, [], scale=2.0)
    assert torch.allclose(r2.calls[0]["coords"][0, 0] * 2.0, r1.calls[0]["coords"][0, 0], atol=1e-6)
    assert torch.equal(r2.calls[0]["coords"][0, 1], r1.calls[0]["coords"][0, 1])    # space untouched


def test_strength_sets_the_memory_tokens_timestep_ceiling(tiny_pipe, cpipe):
    a, b = _imgs(2)
    e = extra_token_count(tiny_pipe, 1, H, W)
    with Recorder(cpipe) as full:
        _latents(cpipe, a, [MemoryItem(b, -12, 1.0)])
    with Recorder(cpipe) as part:
        _latents(cpipe, a, [MemoryItem(b, -12, 0.4)])
    assert (full.calls[0]["timestep"][0, :e] == 0).all()                       # strength 1 -> clean
    assert torch.allclose(part.calls[0]["timestep"][0, :e].max(), torch.tensor(600.0), atol=1)  # (1-0.4)*1000


def test_memory_token_changes_the_output(cpipe):
    a, b = _imgs(2)
    base = _latents(cpipe, a, [])
    mem = _latents(cpipe, a, [MemoryItem(b, -12, 1.0)])
    assert not torch.allclose(base, mem, atol=1e-5)


def test_generate_with_memory_returns_frames_and_frees_hooks(tiny_pipe, cpipe):
    a, b = _imgs(2)
    frames = generate_with_memory(cpipe, a, [MemoryItem(b, 20)], "x", width=W, height=H, num_frames=FRAMES,
                                  steps=STEPS, guidance=1.0, seed=1, fps=FPS, max_sequence_length=16,
                                  base_pipe=tiny_pipe)
    assert len(frames) == FRAMES and frames[0].size == (W, H)


# ------------------------------------------------------------------------------ memory guidance
def test_guidance_weight_one_is_a_noop(tiny_pipe, cpipe):
    a, b = _imgs(2)
    items = [MemoryItem(b, -12)]
    base = _latents(cpipe, a, items)
    with MemoryGuidance(cpipe, n_extra=extra_token_count(tiny_pipe, 1, H, W), weight=1.0) as mg:
        out = _latents(cpipe, a, items)
    assert torch.allclose(base, out, atol=1e-5) and mg.stats["guided_steps"] == 0


def test_guidance_weight_zero_reproduces_the_no_memory_run(tiny_pipe, cpipe):
    a, b = _imgs(2)
    none = _latents(cpipe, a, [])
    with MemoryGuidance(cpipe, n_extra=extra_token_count(tiny_pipe, 1, H, W), weight=0.0) as mg:
        out = _latents(cpipe, a, [MemoryItem(b, -12)])
    assert mg.stats["errors"] == [] and mg.stats["guided_steps"] == STEPS
    assert torch.allclose(none, out, atol=1e-4), (none - out).abs().max()


def test_guidance_amplifies_between_none_and_memory(tiny_pipe, cpipe):
    a, b = _imgs(2)
    e = extra_token_count(tiny_pipe, 1, H, W)
    items = [MemoryItem(b, -12)]
    outs = {}
    for w in (0.0, 1.0, 3.0):
        with MemoryGuidance(cpipe, n_extra=e, weight=w):
            outs[w] = _latents(cpipe, a, items, steps=1)             # one step: linear in w
    # v(w) = v_no + w*(v_mem - v_no)  =>  x(w) is linear in w for a single Euler step
    lin = outs[0.0] + 3.0 * (outs[1.0] - outs[0.0])
    assert torch.allclose(outs[3.0], lin, atol=1e-4)


def test_guidance_restores_forward_and_falls_back_on_error(tiny_pipe, cpipe):
    a, b = _imgs(2)
    orig = cpipe.transformer.forward
    e = extra_token_count(tiny_pipe, 1, H, W)
    with MemoryGuidance(cpipe, n_extra=e, weight=2.0) as mg:
        mg._sample = staticmethod(lambda out: (_ for _ in ()).throw(RuntimeError("boom")))
        out = _latents(cpipe, a, [MemoryItem(b, -12)])
    assert cpipe.transformer.forward == orig
    assert torch.isfinite(out).all() and mg.stats["skipped"] == STEPS and "RuntimeError" in mg.stats["errors"][0]
