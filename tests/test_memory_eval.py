import numpy as np
import pytest
from PIL import Image, ImageDraw

from ltx_baseline.memory_eval import (
    DRIFT_LEVELS,
    choose_best,
    late_mean,
    motion_retention,
    paired_summary,
    pareto_front,
    recovery,
    simulate_drift,
)


@pytest.fixture(scope="module")
def structured():
    im = Image.new("RGB", (96, 96), (40, 90, 160))
    d = ImageDraw.Draw(im)
    d.rectangle([10, 10, 50, 60], fill=(220, 60, 40))
    d.ellipse([55, 40, 90, 85], fill=(240, 220, 60))
    d.line([0, 90, 96, 70], fill=(255, 255, 255), width=3)
    return im


def test_simulate_drift_is_deterministic_and_size_preserving(structured):
    a, b = simulate_drift(structured, "medium"), simulate_drift(structured, "medium")
    assert a.size == structured.size and np.array_equal(np.asarray(a), np.asarray(b))
    assert not np.array_equal(np.asarray(a), np.asarray(structured))


def test_stronger_drift_is_less_similar_to_the_original(structured):
    from ltx_baseline.eval_features import anchor_similarity_curve
    sims = {lv: anchor_similarity_curve([simulate_drift(structured, lv)], structured)["per_frame_anchor_sim"][0]
            for lv in DRIFT_LEVELS}
    assert sims["mild"] > sims["medium"] > sims["strong"], sims
    assert sims["mild"] < 0.9999                                   # there is headroom to recover


def test_late_mean_uses_the_tail():
    assert late_mean([0] * 6 + [1] * 2, frac=0.25) == 1.0


def test_recovery_and_retention():
    assert recovery(0.9, 0.8) == pytest.approx(0.5)               # half the gap closed
    assert recovery(0.8, 0.8) == 0.0 and recovery(1.0, 0.8) == pytest.approx(1.0)
    assert recovery(0.7, 0.8) < 0                                  # worse than no memory
    assert np.isfinite(recovery(0.9, 1.0))                         # no headroom must not divide by zero
    assert motion_retention(2.0, 4.0) == 0.5


def test_pareto_front():
    pts = [(0.9, 0.2), (0.5, 0.9), (0.4, 0.4), (0.9, 0.2)]
    front = pareto_front(pts)
    assert 2 not in front and 1 in front and 0 in front


def test_paired_summary_counts_images_improved():
    rows = [{"image": i, "condition": c, "m": v} for i, (c, v) in
            [(0, ("none", 0.5)), (1, ("none", 0.6)), (2, ("none", 0.7)),
             (0, ("mem", 0.6)), (1, ("mem", 0.5)), (2, ("mem", 0.9))]]
    s = paired_summary(rows, baseline="none", metric="m")["mem"]
    assert s["n"] == 3 and s["improved"] == 2 and s["mean_delta"] == pytest.approx((0.1 - 0.1 + 0.2) / 3)


def test_paired_summary_margin_ignores_noise_level_gains():
    rows = [{"image": i, "condition": c, "m": v} for i, (c, v) in
            [(0, ("none", 0.5)), (1, ("none", 0.6)), (0, ("mem", 0.505)), (1, ("mem", 0.7))]]
    assert paired_summary(rows, "none", "m")["mem"]["improved"] == 2
    assert paired_summary(rows, "none", "m", margin=0.02)["mem"]["improved"] == 1


def test_choose_best_respects_the_motion_floor():
    rows = []
    for img in range(2):
        rows += [{"image": img, "condition": "frozen", "dino_recovery": 0.95, "motion_retention": 0.1},
                 {"image": img, "condition": "good", "dino_recovery": 0.4, "motion_retention": 0.9},
                 {"image": img, "condition": "meh", "dino_recovery": 0.1, "motion_retention": 1.0}]
    best, table = choose_best(rows, baseline="none", metric="dino_recovery", motion_floor=0.7)
    assert best == "good" and table["frozen"]["metric"] > table["good"]["metric"]
    assert choose_best(rows, "none", "dino_recovery", motion_floor=1.5)[0] is None


def test_dino_similarity_curve_identity_is_one(structured):
    pytest.importorskip("transformers")
    from ltx_baseline.eval_dino import dino_similarity_curve
    try:
        curve = dino_similarity_curve([structured, simulate_drift(structured, "strong")], structured)
    except Exception as e:                                         # offline CI
        pytest.skip(f"DINOv2 unavailable: {e}")
    assert curve[0] > 0.999 and curve[1] < curve[0]
