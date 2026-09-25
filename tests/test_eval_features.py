"""Tests for the feature-space consistency metric (ltx_baseline/eval_features.py).

First run costs a one-time ~45MB ResNet18 weights download (cached by torch afterward).
Marked slow-ish since it imports torch/torchvision; still runs on CPU in a few seconds.
"""
import numpy as np
import pytest
from PIL import Image

from ltx_baseline.eval_features import feature_consistency_score


def _solid(color, size=(224, 224)):
    return Image.new("RGB", size, color)


def _gradient(shift, size=(224, 224)):
    w, h = size
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    for x in range(w):
        v = (x + shift) % 256
        arr[:, x, :] = v
    return Image.fromarray(arr, "RGB")


def test_identical_frames_are_maximally_consistent():
    frames = [_solid((120, 140, 130))] * 8
    score = feature_consistency_score(frames)
    assert score["feat_sim_mean"] > 0.999
    assert score["feat_sim_min"] > 0.999
    assert score["feat_sim_std"] < 1e-3


def test_smooth_gradual_change_stays_highly_similar():
    # a slowly shifting gradient: real but gentle appearance change
    frames = [_gradient(shift) for shift in range(0, 64, 8)]
    score = feature_consistency_score(frames)
    assert score["feat_sim_mean"] > 0.9


def test_abrupt_content_swap_is_the_minimum_and_a_visible_dip():
    # static scene, then one frame swaps to something completely different, then back --
    # this is exactly the "identity break" optical flow alone can miss if the swap
    # happens to involve little pixel motion.
    calm = _solid((80, 160, 90))
    other = _solid((220, 30, 200))
    frames = [calm, calm, calm, other, calm, calm, calm]

    score = feature_consistency_score(frames)
    sims = score["per_step_feat_sim"]

    assert score["feat_sim_min"] == pytest.approx(min(sims), abs=1e-4)  # min(sims) is rounded to 5dp
    # the two pairs touching the swapped frame (index 2->3 and 3->4) must be the
    # weakest links in the chain.
    swap_pair_sims = [sims[2], sims[3]]
    other_pair_sims = [sims[0], sims[1], sims[4], sims[5]]
    assert max(swap_pair_sims) < min(other_pair_sims)
