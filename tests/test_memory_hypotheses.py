"""The decision rules are the safeguard against reading a result after the fact, so they get their own tests:
each hypothesis must come out SUPPORTED, NOT SUPPORTED and INCONCLUSIVE on rows built to force it."""
import pytest

from ltx_baseline.memory_hypotheses import (INCONCLUSIVE, NOT_SUPPORTED, SUPPORTED, format_report, h1_release,
                                            h2_dynamic_damped, h3_static_boost, h4_beats_noise, h5_chains)

M = "dino_recovery"


def rel_rows(units, cond, rec, ret, window, placement="early", strength=1.0, group="release", **extra):
    return [{"group": group, "image": f"u{i}", "condition": cond, "window": window, "placement": placement,
             "strength": strength, "motion": 1.0, M: rec, "motion_retention": ret, **extra} for i in range(units)]


def test_h1_supported_when_early_only_keeps_motion_and_recovers():
    rows = (rel_rows(3, "full", 0.6, 0.3, [0.0, 1.0]) + rel_rows(3, "early50", 0.35, 0.9, [0.0, 0.5]))
    r = h1_release(rows, M)
    assert r["verdict"] == SUPPORTED and r["details"]["best"] == "early50"
    assert "all steps" in r["evidence"] and "0.30" in r["evidence"]          # contrast with the full-duration twin is reported


def test_h1_not_supported_if_one_unit_freezes_even_when_the_mean_is_fine():
    rows = rel_rows(2, "early50", 0.4, 1.2, [0.0, 0.5]) + [dict(rel_rows(1, "early50", 0.4, 0.5, [0.0, 0.5])[0], image="u9")]
    assert h1_release(rows, M)["verdict"] == NOT_SUPPORTED


def test_h1_not_supported_when_recovery_is_too_small_and_inconclusive_with_few_units():
    assert h1_release(rel_rows(3, "early50", 0.1, 1.0, [0.0, 0.5]), M)["verdict"] == NOT_SUPPORTED
    assert h1_release(rel_rows(2, "early50", 0.9, 1.0, [0.0, 0.5]), M)["verdict"] == INCONCLUSIVE


def test_h1_ignores_late_only_windows():
    assert h1_release(rel_rows(3, "late", 0.9, 1.0, [0.5, 1.0]), M)["verdict"] == NOT_SUPPORTED


def split_rows(cond, w_dc, w_ac, rec, ret, units=3, placement="future", strength=1.0, motion=1.0):
    return [{"group": "split", "image": f"u{i}", "condition": cond, "w_dc": w_dc, "w_ac": w_ac, "placement": placement,
             "strength": strength, M: rec, "motion_retention": ret, "motion": motion} for i in range(units)]


def test_h2_supported_and_not_supported():
    ok = split_rows("damp", 1.0, 0.25, 0.4, 0.85)
    assert h2_dynamic_damped(ok, M)["verdict"] == SUPPORTED
    still_frozen = split_rows("damp", 1.0, 0.25, 0.7, 0.2)
    assert h2_dynamic_damped(still_frozen, M)["verdict"] == NOT_SUPPORTED
    assert h2_dynamic_damped(split_rows("damp", 1.0, 0.25, 0.4, 0.85, units=2), M)["verdict"] == INCONCLUSIVE


def test_h2_does_not_count_plain_boosts():
    assert h2_dynamic_damped(split_rows("boost", 2.0, 1.0, 0.9, 1.0), M)["verdict"] == NOT_SUPPORTED


def test_h3_reads_the_gain_against_the_unguided_reference_and_requires_motion_kept():
    ref = split_rows("ref", 1.0, 1.0, 0.30, 1.0, placement="early", strength=0.5)
    good = split_rows("dc2", 2.0, 1.0, 0.45, 1.0, placement="early", strength=0.5)
    iso = split_rows("iso2", 2.0, 2.0, -0.2, 1.0, placement="early", strength=0.5)
    r = h3_static_boost(ref + good + iso, M, "ref")
    assert r["verdict"] == SUPPORTED and "isotropic control iso2: gain -0.50" in r["evidence"]
    assert h3_static_boost(ref + good, M, "ref")["verdict"] == SUPPORTED
    freezes = [dict(r, motion=0.5) for r in good]
    assert h3_static_boost(ref + freezes, M, "ref")["verdict"] == NOT_SUPPORTED
    tiny = split_rows("dc2", 2.0, 1.0, 0.32, 1.0, placement="early", strength=0.5)
    assert h3_static_boost(ref + tiny, M, "ref")["verdict"] == NOT_SUPPORTED
    assert h3_static_boost(good, M, "ref")["verdict"] == INCONCLUSIVE                      # reference missing


def noise_rows(noise, cond, rec, ret, units=3):
    return [{"group": "noise", "image": f"u{i}", "condition": f"{cond}|n{noise}", "noise": noise, "is_memory": True,
             M: rec, "motion_retention": ret} for i in range(units)]


def test_h4_needs_two_noise_levels_to_agree():
    rows = noise_rows(0.0, "mem", 0.3, 1.0) + noise_rows(0.15, "mem", 0.3, 1.0) + noise_rows(0.3, "mem", 0.05, 1.0)
    assert h4_beats_noise(rows, M)["verdict"] == SUPPORTED
    rows = noise_rows(0.0, "mem", 0.3, 1.0) + noise_rows(0.15, "mem", 0.05, 1.0) + noise_rows(0.3, "mem", 0.05, 1.0)
    assert h4_beats_noise(rows, M)["verdict"] == NOT_SUPPORTED
    frozen = noise_rows(0.0, "mem", 0.9, 0.2) + noise_rows(0.15, "mem", 0.9, 0.2)
    assert h4_beats_noise(frozen, M)["verdict"] == NOT_SUPPORTED


def chain(unit, variant, last, motion):
    return {"image": unit, "variant": variant, "kind": "chain", "dino_last": last, "motion": motion}


def test_h5_requires_matched_motion_and_a_majority():
    rows = []
    for u in ("a", "b", "c"):
        rows += [chain(u, "naive", 0.50, 1.0), chain(u, "ctrl", 0.60, 1.1), chain(u, "wild", 0.70, 2.0)]
    r = h5_chains(rows)
    assert r["verdict"] == SUPPORTED and r["details"]["best"] == "ctrl"                    # 'wild' wins on identity but moves 2x
    rows2 = [chain("a", "naive", 0.5, 1.0), chain("a", "ctrl", 0.52, 1.0), chain("b", "naive", 0.5, 1.0), chain("b", "ctrl", 0.7, 1.0)]
    assert h5_chains(rows2)["verdict"] == NOT_SUPPORTED                                    # 1 of 2 is not a majority
    assert h5_chains([chain("a", "naive", 0.5, 1.0), chain("a", "ctrl", 0.9, 1.0)])["verdict"] == INCONCLUSIVE


def test_report_formatting_lists_every_rule():
    rows = rel_rows(3, "early50", 0.35, 0.9, [0.0, 0.5])
    md = format_report([h1_release(rows, M), h5_chains([])])
    assert "H1" in md and "H5" in md and "Rules (fixed before the run)" in md
