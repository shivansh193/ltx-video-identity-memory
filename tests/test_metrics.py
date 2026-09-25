"""No-GPU tests for the LTX baseline harness's pure-math pieces.

These run in a few seconds on a laptop. They exist because run 2 (2026-09-07) showed the
flow metric reading ~0 for everything and we had never actually checked that it *can*
distinguish steady motion from jittery motion, or that it's invariant to render resolution
(the exact confound that inflated the run-1 "14.7x jitter ratio"). These tests pin that
down with synthetic sequences of known, controlled motion -- no LTX, no GPU, no download.
"""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from ltx_baseline.metrics import (
    FLOW_ANALYSIS_WH,
    snap_dim,
    snap_frames,
    temporal_consistency_score,
)


# --------------------------------------------------------------------------- snap_frames
@pytest.mark.parametrize(
    "seconds, expected",
    [(2, 49), (3, 73), (5, 121), (8, 193)],  # values observed in the real Kaggle T4 run
)
def test_snap_frames_matches_observed_run(seconds, expected):
    assert snap_frames(seconds) == expected


def test_snap_frames_is_always_on_the_8k_plus_1_grid():
    for seconds in np.linspace(0.1, 12, 40):
        n = snap_frames(float(seconds))
        assert n >= 9
        assert (n - 1) % 8 == 0


def test_snap_frames_rounds_to_nearest_not_floor():
    # 2.0s @ 24fps = 48 frames; floor-to-grid gives 41 (old, wrong behaviour),
    # nearest-to-grid gives 49 (current behaviour, closer to the requested 2.0s).
    assert snap_frames(2.0) == 49


# ------------------------------------------------------------------------------ snap_dim
def test_snap_dim_rounds_down_to_multiple_of_32():
    assert snap_dim(300) == 288
    assert snap_dim(320) == 320
    assert snap_dim(31) == 32          # clamped to the minimum, never 0


# -------------------------------------------------------- synthetic motion sequences
def _checkerboard(h: int, w: int, square: int = 16) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    return (((xx // square) + (yy // square)) % 2).astype(np.uint8) * 255


def _translating_sequence(per_step_shifts, size=(256, 192), square=16, margin=80):
    """size=(w,h). per_step_shifts[i] = horizontal pixels moved between frame i and i+1."""
    w, h = size
    big = _checkerboard(h + 2 * margin, w + 2 * margin, square)
    frames, x = [], margin
    for dx in [0, *per_step_shifts]:
        x += dx
        crop = big[margin: margin + h, x: x + w]
        frames.append(Image.fromarray(np.stack([crop] * 3, axis=-1), mode="RGB"))
    return frames


def test_static_sequence_has_near_zero_motion_and_zero_cv():
    frames = _translating_sequence([0] * 12)
    score = temporal_consistency_score(frames)
    assert score["flow_mag_mean"] < 0.5
    assert score["flow_cv"] == 0.0            # guarded: no motion -> cv defined as 0


def test_steady_motion_is_detected_with_low_jitter():
    # 8 px/step, perfectly constant -> real motion, low relative jitter.
    frames = _translating_sequence([8] * 15)
    score = temporal_consistency_score(frames)
    assert score["flow_mag_mean"] > 2.0        # real, non-trivial motion detected
    assert score["flow_cv"] < 0.35              # steady -> low coefficient of variation


def test_jittery_motion_has_higher_cv_than_steady_motion_at_similar_energy():
    # Both sequences average ~9 px/step of motion; the jittery one alternates hard
    # stop/go (2, 16, 2, 16, ...) instead of moving evenly. This is the actual
    # calibration check: the metric must rank the jittery clip as LESS consistent
    # even though it has almost the same total motion energy as the steady one.
    steady = _translating_sequence([9] * 16)
    jittery = _translating_sequence([2, 16] * 8)

    steady_score = temporal_consistency_score(steady)
    jittery_score = temporal_consistency_score(jittery)

    assert jittery_score["flow_cv"] > steady_score["flow_cv"] * 1.5
    # motion energy should be in the same ballpark (this isn't the axis we're testing)
    assert steady_score["flow_mag_mean"] == pytest.approx(
        jittery_score["flow_mag_mean"], rel=0.6
    )


def test_score_is_resolution_invariant():
    # This is the direct regression test for the run-1 confound: the SAME physical
    # motion (as a fraction of the frame) rendered at two different sizes must score
    # the same after the fixed-size analysis-resolution downsample.
    small = _translating_sequence([8] * 10, size=(256, 192), square=16, margin=80)
    big = _translating_sequence([16] * 10, size=(512, 384), square=32, margin=160)

    small_score = temporal_consistency_score(small)
    big_score = temporal_consistency_score(big)

    assert small_score["flow_mag_mean"] == pytest.approx(
        big_score["flow_mag_mean"], rel=0.3
    )


def test_analysis_resolution_is_fixed_size_tuple():
    assert FLOW_ANALYSIS_WH == (256, 160)
