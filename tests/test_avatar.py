"""Avatar mode: masks, pixel composite, latent pin (against the REAL diffusers pipeline on tiny random weights) and metrics.
These pin down wiring and algebra; they say nothing about how good the video looks."""
import numpy as np
import pytest
import torch
from PIL import Image

from ltx_baseline.avatar import (LatentPin, avatar_metrics, background_curve, box_mask, change_mask, composite, face_box, mask_area,
                                 static_latents, token_weights)
from ltx_baseline.generate import make_generator
from ltx_baseline.memory import generate_with_memory, make_condition_pipeline
from ltx_baseline.memory_modulation import latent_token_shape

W = H = 64
FRAMES = 25
STEPS = 4


def _ref(seed=0, size=(96, 64)):
    rng = np.random.default_rng(seed)
    return Image.fromarray((rng.random((size[1], size[0], 3)) * 255).astype("uint8"))


def _clip_with_moving_block(ref, n=9, box=(30, 16, 60, 46), amp=40):
    """Frames equal to `ref` except a block whose brightness oscillates -- a stand-in for 'the face moves'."""
    base = np.asarray(ref).astype(np.int16)
    x0, y0, x1, y1 = box
    out = []
    for i in range(n):
        a = base.copy()
        if i:
            a[y0:y1, x0:x1] = np.clip(a[y0:y1, x0:x1] + amp * np.sin(i), 0, 255)
        out.append(Image.fromarray(a.astype(np.uint8)))
    return out


# ------------------------------------------------------------------ masks ---------------------------------------
def test_change_mask_finds_the_moving_block_and_nothing_else():
    ref = _ref()
    frames = _clip_with_moving_block(ref)
    m = change_mask(frames, ref, thresh=0.04, dilate=5, feather=5)
    assert m.shape == (64, 96) and m.dtype == np.float32 and 0.0 <= m.min() and m.max() <= 1.0
    assert m[31, 45] > 0.9                                                  # inside the block
    assert m[2:8, 2:20].max() < 0.05 and m[55:62, 70:94].max() < 0.05       # far outside it
    assert 0.05 < mask_area(m) < 0.5


def test_change_mask_of_a_still_clip_is_empty():
    ref = _ref()
    assert change_mask([ref] * 6, ref).max() == 0.0


def test_box_mask_and_face_box_edge_cases():
    m = box_mask(40, 60, (10, 10, 30, 30), feather=1)
    assert m.sum() == 400 and m[20, 20] == 1.0 and m[5, 5] == 0.0
    soft = box_mask(40, 60, (10, 10, 30, 30), feather=9)
    assert 0.0 < soft[9, 20] < 1.0 and soft[20, 20] == 1.0
    assert face_box(_ref(size=(96, 96))) is None                          # noise has no face; must not raise


# -------------------------------------------------------------- composite ---------------------------------------
def test_composite_is_exactly_the_reference_outside_the_mask():
    ref = _ref(0)
    frames = [_ref(i + 1) for i in range(5)]
    m = box_mask(64, 96, (30, 16, 60, 46), feather=1)
    out = composite(frames, ref, m)
    r, o, f = (np.asarray(x).astype(int) for x in (ref, out[2], frames[2]))
    assert (np.abs(o - r)[m == 0] == 0).all()                              # outside: bit-exact reference
    assert (np.abs(o - f)[m == 1] == 0).all()                              # inside: the generated frame


# ------------------------------------------------------------ latent pin ----------------------------------------
def test_token_weights_layout_and_frame_zero():
    mask = box_mask(64, 96, (60, 0, 96, 64), feather=1)                   # right third free
    w = token_weights(mask, (3, 8, 12), dilate_cells=0).reshape(3, 8, 12)
    assert (w[0] == 1).all()                                                # latent frame 0 is never pinned
    assert (w[1:, :, 9:] == 1).all() and (w[1:, :, :6] == 0).all()
    assert w[1, 0, 7] == 1 and w[1, 0, 6] == 0                              # cell 7 is half inside the box, cell 6 is out
    grown = token_weights(mask, (3, 8, 12), dilate_cells=1).reshape(3, 8, 12)
    assert grown[1, 0, 6] == 1 and grown[1, 0, 5] == 0                      # one cell of room around the region


class _FakeSched:
    sigmas = torch.tensor([1.0, 0.6, 0.3, 0.0])


class _FakePipe:
    scheduler = _FakeSched()


def test_latent_pin_overwrites_only_pinned_tokens_at_the_next_sigma():
    static = torch.ones(1, 6, 2) * 5.0
    w = torch.tensor([1.0, 1.0, 0.0, 0.0, 0.5, 1.0])
    pin = LatentPin(static, w, seed=0)
    lat = torch.zeros(1, 6, 2)
    out = pin(_FakePipe(), 0, None, {"latents": lat})["latents"]
    s = 0.6
    eps = pin._noise
    assert torch.allclose(out[:, :2], lat[:, :2]) and torch.allclose(out[:, 5], lat[:, 5])           # free tokens untouched
    assert torch.allclose(out[:, 2:4], (1 - s) * static[:, 2:4] + s * eps[:, 2:4])                  # pinned: noised reference
    assert torch.allclose(out[:, 4], 0.5 * ((1 - s) * static[:, 4] + s * eps[:, 4]))                # soft weight blends
    last = pin(_FakePipe(), 2, None, {"latents": lat})["latents"]                                    # next sigma is 0 -> clean reference
    assert torch.allclose(last[:, 2:4], static[:, 2:4]) and pin.calls == 2 and pin.sigmas == pytest.approx([0.6, 0.0])


def test_latent_pin_skips_prepended_memory_tokens_and_checks_sizes():
    pin = LatentPin(torch.ones(1, 4, 2), torch.zeros(4), n_extra=3)
    lat = torch.full((1, 7, 2), 9.0)
    out = pin(_FakePipe(), 0, None, {"latents": lat})["latents"]
    assert torch.allclose(out[:, :3], lat[:, :3]) and not torch.allclose(out[:, 3:], lat[:, 3:])
    with pytest.raises(ValueError):
        LatentPin(torch.ones(1, 4, 2), torch.zeros(5))
    with pytest.raises(ValueError):
        pin(_FakePipe(), 0, None, {"latents": torch.zeros(1, 9, 2)})


@pytest.fixture(scope="module")
def cpipe(tiny_pipe):
    return make_condition_pipeline(tiny_pipe)


def test_static_latents_have_the_pipelines_token_layout(tiny_pipe, textured_image):
    shape = latent_token_shape(tiny_pipe, FRAMES, H, W)
    st = static_latents(tiny_pipe, textured_image, FRAMES, H, W, "cpu")
    assert st.shape == (1, shape[0] * shape[1] * shape[2], tiny_pipe.transformer.config.in_channels)
    f, h, w = shape
    per = st.reshape(1, f, h * w, -1)
    assert torch.allclose(per[:, 1], per[:, 2], atol=1e-4)                  # a still video: later latent frames agree


def _frames(cp, tiny_pipe, image, cb=None, seed=3):
    return generate_with_memory(cp, image, [], "x", width=W, height=H, num_frames=FRAMES, steps=STEPS, guidance=1.0, seed=seed,
                                device="cpu", fps=8, negative_prompt=None, max_sequence_length=16, base_pipe=tiny_pipe,
                                image_cond_noise_scale=0.0, callback_on_step_end=cb)


def test_pinned_region_follows_the_static_reference_through_the_real_pipeline(tiny_pipe, cpipe, textured_image):
    """A randomly initialised VAE does not decode a still latent video to a still pixel video, so 'is the pinned region still'
    is the wrong question here. The right one: does the pinned region equal what the SAME decoder gives for the reference
    alone (every free token pinned), and is that far closer than the unconstrained clip?"""
    shape = latent_token_shape(tiny_pipe, FRAMES, H, W)
    st = static_latents(tiny_pipe, textured_image, FRAMES, H, W, "cpu")

    def pin_with(mask):
        return LatentPin(st, token_weights(mask, shape, dilate_cells=0), seed=1)

    all_pinned = box_mask(H, W, (0, 0, 1, 1), feather=1)                    # (almost) nothing free: pure decode of the reference
    half = box_mask(H, W, (32, 0, 64, 64), feather=1)                       # right half free, left half pinned
    ref_decode = _frames(cpipe, tiny_pipe, textured_image, cb=pin_with(all_pinned))
    pin = pin_with(half)
    pinned = _frames(cpipe, tiny_pipe, textured_image, cb=pin)
    plain = _frames(cpipe, tiny_pipe, textured_image)
    assert len(pinned) == FRAMES and pin.calls == STEPS and pin.sigmas[-1] == pytest.approx(0.0)

    def left(frames):
        return np.stack([np.asarray(f).astype(np.float32)[:, :20] for f in frames[1:]])

    err_pinned = float(np.abs(left(pinned) - left(ref_decode)).mean())
    err_plain = float(np.abs(left(plain) - left(ref_decode)).mean())
    assert err_pinned < 0.35 * err_plain, (err_pinned, err_plain)
    final = composite(pinned, textured_image, half)                         # the pixel composite then makes it exact
    assert (np.abs(np.asarray(final[-1]).astype(int) - np.asarray(textured_image).astype(int))[:, :30] == 0).all()


# --------------------------------------------------------------- metrics ----------------------------------------
def test_metrics_of_a_still_clip_and_of_a_clip_that_moves_inside_the_mask():
    ref = _ref()
    mask = box_mask(64, 96, (30, 16, 60, 46), feather=1)
    still = avatar_metrics([ref] * 6, ref, mask)
    assert still["bg_drift_mean"] == 0 and still["changed_frac"] == 0 and still["region_motion"] < 1e-4
    moving = avatar_metrics(_clip_with_moving_block(ref), ref, mask)
    assert moving["bg_drift_mean"] == 0 and moving["bg_drift_end"] == 0      # nothing outside the box changed
    assert moving["changed_frac"] > 0.05 and moving["region_motion"] > 0
    leaky = _clip_with_moving_block(ref, box=(0, 0, 20, 20))                 # moves OUTSIDE the allowed region
    assert avatar_metrics(leaky, ref, mask)["bg_drift_mean"] > 1.0


def test_background_curve_tracks_outside_drift_only():
    ref = _ref()
    mask = box_mask(64, 96, (30, 16, 60, 46), feather=1)
    inside = background_curve(_clip_with_moving_block(ref), ref, mask)
    assert len(inside) == 9 and max(inside) == 0                            # all change is inside the allowed box
    outside = background_curve(_clip_with_moving_block(ref, box=(0, 0, 20, 20)), ref, mask)
    assert outside[0] == 0 and max(outside) > 1.0


def test_face_box_finds_the_face_on_a_real_portrait():
    skdata = pytest.importorskip("skimage.data")
    portrait = Image.fromarray(skdata.astronaut()).crop((0, 0, 512, 320))        # the framing the notebook uses
    box = face_box(portrait)
    assert box is not None
    x0, y0, x1, y1 = box
    assert x0 < 215 < x1 and y0 < 110 < y1                                       # contains the face (about x 175-270, y 65-160)
    assert x1 - x0 < 320                                                         # and is not the whole frame / the shuttle model


def test_track_box_grows_with_the_head_but_stays_a_region():
    from ltx_baseline.avatar import box_area_frac, select_gated, track_box, union_box
    ref = (100.0, 20.0, 300.0, 220.0)
    assert union_box(ref, (200.0, 40.0, 420.0, 240.0), 512, 320) == (100.0, 20.0, 420.0, 240.0)
    blank = Image.new("RGB", (512, 320), (120, 120, 120))
    assert track_box(blank, ref) == ref                                          # no face detected -> reference box
    assert box_area_frac(ref, 512, 320) > 0.2


def test_select_gated_rejects_frozen_and_escaped_candidates():
    from ltx_baseline.avatar import select_gated
    cands = [{"ident": 0.95, "motion": 0.01, "inside": True},                  # frozen: best identity, no motion
             {"ident": 0.90, "motion": 0.06, "inside": False},                 # head left the region
             {"ident": 0.80, "motion": 0.06, "inside": True},
             {"ident": 0.70, "motion": 0.07, "inside": True}]
    assert select_gated(cands) == (2, True)
    assert select_gated([{"ident": 0.9, "motion": 0.0, "inside": True}, {"ident": 0.5, "motion": 0.0, "inside": True}])[0] == 0
    assert select_gated([{"ident": 0.4, "motion": 0.05, "inside": False}, {"ident": 0.6, "motion": 0.05, "inside": False}]) == (1, False)


def test_adaptive_strength_is_zero_when_there_is_no_drift_and_ramps_to_one():
    from ltx_baseline.avatar import adaptive_strength
    assert adaptive_strength(0.0) == 0.0 and adaptive_strength(0.10) == 0.0 and adaptive_strength(-0.2) == 0.0
    assert abs(adaptive_strength(0.20) - 0.5) < 1e-9
    assert adaptive_strength(0.30) == 1.0 and adaptive_strength(0.9) == 1.0
    assert adaptive_strength(0.103) == 0.0                       # below min_strength the token is left out


def test_seam_jump_ratio_sees_a_jump_cut_but_not_a_smooth_seam():
    import numpy as np
    from ltx_baseline.avatar import seam_jump_ratio
    smooth = [np.full((4, 4), v, dtype=np.float32) for v in range(0, 40, 2)]
    assert abs(seam_jump_ratio(smooth, [10]) - 1.0) < 1e-6
    cut = [f.copy() for f in smooth]
    for i in range(10, len(cut)):
        cut[i] = cut[i] + 30
    assert seam_jump_ratio(cut, [10]) > 10


def test_fr_adaptive_thresholds_are_wider_than_the_dino_ones_and_ramp():
    from ltx_baseline.avatar import FR_ADAPT_D0, FR_ADAPT_D1, adaptive_strength
    assert FR_ADAPT_D0 > 0.10 and FR_ADAPT_D1 > 0.30
    assert adaptive_strength(0.15, FR_ADAPT_D0, FR_ADAPT_D1) == 0.0 and adaptive_strength(0.45, FR_ADAPT_D0, FR_ADAPT_D1) == 1.0
    assert abs(adaptive_strength(0.30, FR_ADAPT_D0, FR_ADAPT_D1) - 0.5) < 1e-9
