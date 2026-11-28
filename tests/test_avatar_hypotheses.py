"""The avatar decision rules, forced to each verdict with hand-built rows."""
from ltx_baseline.avatar_hypotheses import (a1_pin_beats_paste, a2_required_pixels_only, a3_avatar_chains, b1_face_memory,
                                             b2_face_memory_chains)
from ltx_baseline.memory_hypotheses import INCONCLUSIVE, NOT_SUPPORTED, SUPPORTED


def clip(unit, variant, seam=1.0, changed=0.3, motion=1.0, bg=0.0):
    return {"image": unit, "variant": variant, "seam_ratio": seam, "changed_frac": changed, "region_motion": motion, "bg_drift_mean": bg}


def test_a1_supported_not_supported_and_inconclusive():
    units = ["a", "b", "c"]
    rows = [clip(u, "composite", seam=1.5) for u in units] + [clip(u, "pin", seam=1.1) for u in units]
    assert a1_pin_beats_paste(rows)["verdict"] == SUPPORTED
    worse = [clip(u, "composite", seam=1.5) for u in units] + [clip(u, "pin", seam=1.45) for u in units]
    assert a1_pin_beats_paste(worse)["verdict"] == NOT_SUPPORTED
    slow = [clip(u, "composite", seam=1.5) for u in units] + [clip(u, "pin", seam=1.1, motion=0.5) for u in units]
    assert a1_pin_beats_paste(slow)["verdict"] == NOT_SUPPORTED                    # one lost-motion unit is enough
    assert a1_pin_beats_paste(rows[:2] + rows[3:5])["verdict"] == INCONCLUSIVE      # 2 units
    clean = [clip(u, "composite", seam=1.01) for u in units] + [clip(u, "pin", seam=1.0) for u in units]
    assert a1_pin_beats_paste(clean)["verdict"] == INCONCLUSIVE                    # nothing to improve on


def test_a2_needs_fewer_changed_pixels_exact_background_and_kept_motion():
    units = ["a", "b", "c"]
    plain = [clip(u, "plain", changed=0.8, motion=1.0, bg=6.0) for u in units]
    good = [clip(u, "pin", changed=0.2, motion=0.9, bg=0.2) for u in units]
    assert a2_required_pixels_only(plain + good)["verdict"] == SUPPORTED
    leaky = [clip(u, "pin", changed=0.2, motion=0.9, bg=3.0) for u in units]
    assert a2_required_pixels_only(plain + leaky)["verdict"] == NOT_SUPPORTED
    frozen = [clip(u, "pin", changed=0.1, motion=0.1, bg=0.0) for u in units]
    assert a2_required_pixels_only(plain + frozen)["verdict"] == NOT_SUPPORTED     # exact background by freezing everything
    assert a2_required_pixels_only((plain + good)[1:4] + [])["verdict"] == INCONCLUSIVE


def chain(u, variant, ident, motion=1.0, bg=0.0):
    return {"image": u, "variant": variant, "kind": "chain", "dino_last": ident, "region_motion": motion, "bg_drift_end": bg}


def test_a3_requires_identity_gain_matched_motion_and_a_held_background():
    rows = []
    for u in ("a", "b"):
        rows += [chain(u, "naive", 0.50, 1.0, 20.0), chain(u, "avatar_pin", 0.62, 0.9, 1.0), chain(u, "frozen", 0.9, 0.2, 0.0),
                 chain(u, "leaky", 0.62, 0.9, 15.0)]
    r = a3_avatar_chains(rows)
    assert r["verdict"] == SUPPORTED and r["details"]["best"] == "avatar_pin"       # 'frozen' and 'leaky' do not qualify
    only_bad = [x for x in rows if x["variant"] in ("naive", "frozen", "leaky")]
    assert a3_avatar_chains(only_bad)["verdict"] == NOT_SUPPORTED
    assert a3_avatar_chains([x for x in rows if x["image"] == "a"])["verdict"] == INCONCLUSIVE


def face(u, variant, late, motion=1.0):
    return {"image": u, "variant": variant, "face_late": late, "face_last": late, "face_motion": motion, "kind": "chain"}


def test_b1_needs_face_identity_gain_with_the_face_still_moving():
    units = ["a", "b", "c", "d"]
    rows = []
    for u in units:
        rows += [face(u, "base", 0.80), face(u, "past1.0", 0.86, 0.9), face(u, "frozen", 0.95, 0.1), face(u, "weak", 0.81, 1.0)]
    r = b1_face_memory(rows)
    assert r["verdict"] == SUPPORTED and r["details"]["best"] == "past1.0"            # 'frozen' and 'weak' do not qualify
    assert b1_face_memory([x for x in rows if x["variant"] != "past1.0"])["verdict"] == NOT_SUPPORTED
    assert b1_face_memory([x for x in rows if x["image"] in ("a", "b")])["verdict"] == INCONCLUSIVE        # 2 units < 3


def test_b2_chains_need_two_units_and_a_bigger_gain():
    rows = []
    for u in ("a", "b"):
        rows += [face(u, "base", 0.60), face(u, "past1.0", 0.70, 0.9), face(u, "small", 0.62, 1.0)]
    r = b2_face_memory_chains(rows)
    assert r["verdict"] == SUPPORTED and r["details"]["best"] == "past1.0"
    assert b2_face_memory_chains([x for x in rows if x["variant"] != "past1.0"])["verdict"] == NOT_SUPPORTED
    assert b2_face_memory_chains([x for x in rows if x["image"] == "a"])["verdict"] == INCONCLUSIVE


def gchain(u, variant, dino, held, motion=1.0):
    return {"image": u, "variant": variant, "kind": "chain", "face_last": dino, "face_heldout": held, "face_motion": motion}


def test_c1_needs_dino_and_heldout_gain_with_motion_kept():
    from ltx_baseline.avatar_hypotheses import c1_gated_tracked_chains
    rows = []
    for u in ("a", "b", "c"):
        rows += [gchain(u, "fixed", 0.60, 0.80), gchain(u, "gated_tracked", 0.70, 0.84, 0.9), gchain(u, "overfit", 0.75, 0.79, 1.0),
                 gchain(u, "frozen", 0.9, 0.9, 0.1)]
    r = c1_gated_tracked_chains(rows)
    assert r["verdict"] == SUPPORTED and r["details"]["best"] == "gated_tracked"       # 'overfit' wins DINO only, 'frozen' loses motion
    assert c1_gated_tracked_chains([x for x in rows if x["variant"] in ("fixed", "overfit", "frozen")])["verdict"] == NOT_SUPPORTED
    assert c1_gated_tracked_chains([x for x in rows if x["image"] != "c"])["verdict"] == INCONCLUSIVE
