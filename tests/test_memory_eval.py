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


def test_choose_best_floor_is_per_image_not_per_mean():
    """The first real run's flaw: early@0.5 passed on the MEAN (astronaut 0.59, highway 1.61)."""
    rows = []
    for img, ret in (("astro", 0.59), ("hwy", 1.61)):
        rows.append({"image": img, "condition": "lopsided", "dino_recovery": 0.5, "motion_retention": ret})
        rows.append({"image": img, "condition": "steady", "dino_recovery": 0.2, "motion_retention": 0.9})
    best, table = choose_best(rows, "none", "dino_recovery", motion_floor=0.7)
    assert table["lopsided"]["retention"] > 1.0 and table["lopsided"]["min_retention"] == 0.59
    assert best == "steady"


def _row(unit, cond, res, dino, motion):
    return {"image": unit, "condition": cond, "res_anchor_late": res, "dino_anchor_late": dino, "motion": motion}


def test_finalize_rows_uses_each_units_own_baseline_and_matched_noise():
    from ltx_baseline.memory_eval import finalize_rows
    rows = [_row("u1", "none|n0.15", 0.5, 0.5, 1.0), _row("u1", "none|n0.3", 0.5, 0.6, 2.0),
            _row("u1", "mem|n0.15", 0.75, 0.75, 0.5), _row("u1", "mem|n0.3", 0.8, 0.8, 1.0),
            _row("u2", "none|n0.15", 0.2, 0.2, 1.0), _row("u2", "none|n0.3", 0.2, 0.2, 1.0),
            _row("u2", "mem|n0.15", 0.6, 0.6, 1.0), _row("u2", "mem|n0.3", 0.6, 0.6, 1.0)]
    metric = finalize_rows(rows, baseline_fn=lambda r: "none|n" + r["condition"].split("|n")[1])
    assert metric == "dino_recovery"
    by = {(r["image"], r["condition"]): r for r in rows}
    assert by[("u1", "mem|n0.15")]["dino_recovery"] == pytest.approx(0.5)          # (0.75-0.5)/(1-0.5)
    assert by[("u1", "mem|n0.3")]["dino_recovery"] == pytest.approx((0.8 - 0.6) / 0.4)  # matched to n0.3 baseline
    assert by[("u1", "mem|n0.3")]["motion_retention"] == pytest.approx(0.5)               # 1.0 / 2.0
    assert by[("u2", "none|n0.15")]["dino_recovery"] == 0.0
    with pytest.raises(KeyError):
        finalize_rows([_row("u3", "mem", 1, 1, 1)])


def test_finalize_rows_falls_back_to_resnet_when_dino_is_missing():
    from ltx_baseline.memory_eval import finalize_rows
    rows = [{"image": "u", "condition": "none", "res_anchor_late": 0.5, "motion": 1.0},
            {"image": "u", "condition": "m", "res_anchor_late": 0.75, "motion": 1.0}]
    assert finalize_rows(rows) == "res_recovery"


def test_qualifying_requires_every_unit_to_keep_motion():
    from ltx_baseline.memory_eval import qualifying
    rows = [{"image": i, "condition": "c", "dino_recovery": v, "motion_retention": r}
            for i, (v, r) in enumerate([(0.4, 0.95), (0.2, 0.65)])]
    q = qualifying(rows, "c", "dino_recovery", floor=0.7)
    assert not q["ok"] and q["min_retention"] == 0.65 and q["mean"] == pytest.approx(0.3)
    assert qualifying(rows, "c", "dino_recovery", floor=0.6)["ok"]
    assert qualifying(rows, "missing", "dino_recovery")["n"] == 0


def test_bootstrap_ci_is_honest_about_tiny_samples():
    from ltx_baseline.memory_eval import paired_bootstrap_ci
    m, lo, hi = paired_bootstrap_ci([0.3, 0.1])
    assert m == pytest.approx(0.2) and np.isnan(lo) and np.isnan(hi)               # 2 units: no interval claimed
    m, lo, hi = paired_bootstrap_ci([0.2, 0.25, 0.3, 0.22, 0.28])
    assert lo <= m <= hi and lo > 0
    m, lo, hi = paired_bootstrap_ci([-0.5, 0.5, -0.4, 0.45, 0.0])
    assert lo < 0 < hi                                                             # noise straddles zero


def test_hypervolume_staircase():
    from ltx_baseline.memory_eval import hypervolume
    ref = (0.0, 0.0)
    assert hypervolume([(1.0, 1.0)], ref) == pytest.approx(1.0)
    assert hypervolume([(1.0, 0.5), (0.5, 1.0)], ref) == pytest.approx(0.75)      # staircase, not a box
    assert hypervolume([(1.0, 0.5), (0.5, 1.0), (0.4, 0.4)], ref) == pytest.approx(0.75)   # dominated point adds 0
    assert hypervolume([(-1.0, 2.0)], ref) == 0.0                                  # outside the reference
    assert hypervolume([(1.0, 1.0)], ref) > hypervolume([(1.0, 0.5), (0.5, 1.0)], ref)


def test_dino_similarity_curve_identity_is_one(structured):
    pytest.importorskip("transformers")
    from ltx_baseline.eval_dino import dino_similarity_curve
    try:
        curve = dino_similarity_curve([structured, simulate_drift(structured, "strong")], structured)
    except Exception as e:                                         # offline CI
        pytest.skip(f"DINOv2 unavailable: {e}")
    assert curve[0] > 0.999 and curve[1] < curve[0]
