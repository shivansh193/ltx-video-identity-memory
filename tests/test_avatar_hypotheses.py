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


def _id_rows(spec):
    """spec: {identity: [(naive_late, naive_held, naive_motion), ...]} -> rows for naive, fixed and gated_tracked with per-variant deltas applied by the caller."""
    rows = []
    for name, chains in spec.items():
        for i, (v, vals) in enumerate(chains):
            rows.append(dict(image=f"{name}#g{i * 100}", img=name, variant=v, face_last=vals[0], face_heldout=vals[1], face_motion=vals[2]))
    return rows


def _two_ids(full_gain=0.3, held_gain=0.05, keep=0.8, second_gain=None):
    rows = []
    for name, g in (("p", full_gain), ("q", full_gain if second_gain is None else second_gain)):
        for c in range(3):
            u = f"{name}#g{c * 100}"
            rows.append(dict(image=u, img=name, variant="naive", face_last=0.5, face_heldout=0.85, face_motion=0.10))
            rows.append(dict(image=u, img=name, variant="gated_tracked", face_last=0.5 + g, face_heldout=0.85 + held_gain, face_motion=0.10 * keep))
    return rows


def test_d1_supported_when_every_identity_passes():
    from ltx_baseline.avatar_hypotheses import d1_new_identities_full
    assert d1_new_identities_full(_two_ids())["verdict"] == "SUPPORTED"


def test_d1_not_supported_when_one_identity_fails():
    from ltx_baseline.avatar_hypotheses import d1_new_identities_full
    assert d1_new_identities_full(_two_ids(second_gain=0.02))["verdict"] == "NOT SUPPORTED"


def test_d1_needs_the_held_out_metric_and_the_motion_floor():
    from ltx_baseline.avatar_hypotheses import d1_new_identities_full
    assert d1_new_identities_full(_two_ids(held_gain=0.0))["verdict"] == "NOT SUPPORTED"      # DINO gain alone is not enough
    assert d1_new_identities_full(_two_ids(keep=0.5))["verdict"] == "NOT SUPPORTED"           # a frozen face cannot win


def test_d1_inconclusive_with_a_single_identity_or_too_few_chains():
    from ltx_baseline.avatar_hypotheses import d1_new_identities_full
    one = [r for r in _two_ids() if r["img"] == "p"]
    assert d1_new_identities_full(one)["verdict"] == "INCONCLUSIVE"
    few = [r for r in _two_ids() if not r["image"].endswith(("#g100", "#g200"))]
    assert d1_new_identities_full(few)["verdict"] == "INCONCLUSIVE"


def test_d2_reads_the_memory_variant():
    from ltx_baseline.avatar_hypotheses import d2_new_identities_memory
    rows = [dict(r, variant="fixed") if r["variant"] == "gated_tracked" else r for r in _two_ids()]
    assert d2_new_identities_memory(rows)["verdict"] == "SUPPORTED"


def _e_rows(ad_id=0.0, ad_motion=1.0, restart_jump=3.0, n=6):
    rows = []
    for i in range(n):
        u = f"p{i // 3}#g{(i % 3) * 100}"
        rows.append(dict(image=u, img=f"p{i // 3}", variant="fixed", face_last=0.80, face_motion=0.10, jump_ratio=1.0))
        rows.append(dict(image=u, img=f"p{i // 3}", variant="adaptive", face_last=0.80 + ad_id, face_motion=0.10 * ad_motion, jump_ratio=1.0))
        rows.append(dict(image=u, img=f"p{i // 3}", variant="restart", face_last=0.88, face_motion=0.10, jump_ratio=restart_jump))
    return rows


def test_e1_supported_when_adaptive_matches_identity_and_keeps_motion():
    from ltx_baseline.avatar_hypotheses import e1_adaptive_vs_fixed
    assert e1_adaptive_vs_fixed(_e_rows(ad_id=-0.01, ad_motion=1.2))["verdict"] == "SUPPORTED"
    assert e1_adaptive_vs_fixed(_e_rows(ad_id=-0.08, ad_motion=1.2))["verdict"] == "NOT SUPPORTED"      # lost identity
    assert e1_adaptive_vs_fixed(_e_rows(ad_id=0.0, ad_motion=0.8))["verdict"] == "NOT SUPPORTED"        # lost motion
    assert e1_adaptive_vs_fixed(_e_rows(n=4))["verdict"] == "INCONCLUSIVE"


def test_e2_needs_a_visibly_worse_restart_seam_and_close_identity():
    from ltx_baseline.avatar_hypotheses import e2_adaptive_vs_restart
    assert e2_adaptive_vs_restart(_e_rows(ad_id=0.0, restart_jump=3.0))["verdict"] == "SUPPORTED"
    assert e2_adaptive_vs_restart(_e_rows(restart_jump=1.2))["verdict"] == "NOT SUPPORTED"
    assert e2_adaptive_vs_restart(_e_rows(ad_id=-0.15))["verdict"] == "NOT SUPPORTED"


def _long_rows(gain):
    rows = []
    for i in range(3):
        rows.append(dict(image=f"p{i}#g0", img=f"p{i}", variant="naive", kind="long", face_last=0.5))
        rows.append(dict(image=f"p{i}#g0", img=f"p{i}", variant="fixed", kind="long", face_last=0.5 + gain))
        rows.append(dict(image=f"p{i}#g0", img=f"p{i}", variant="adaptive", kind="long", face_last=0.5 + gain))
    return rows


def test_f1_f2_long_chain_rule():
    from ltx_baseline.avatar_hypotheses import f1_long_fixed, f2_long_adaptive
    assert f1_long_fixed(_long_rows(0.2))["verdict"] == "SUPPORTED"
    assert f2_long_adaptive(_long_rows(0.05))["verdict"] == "NOT SUPPORTED"
    assert f1_long_fixed(_long_rows(0.2)[:3])["verdict"] == "INCONCLUSIVE"


def _g_rows(afr_id=0.0, afr_motion=1.0, afr_vs_dino=0.0, n=6):
    rows = []
    for i in range(n):
        u = f"p{i // 3}#g{(i % 3) * 100}"
        rows.append(dict(image=u, variant="fixed", fr_last=0.70, face_motion=0.10))
        rows.append(dict(image=u, variant="adaptive", fr_last=0.70 + afr_id - afr_vs_dino, face_motion=0.10))
        rows.append(dict(image=u, variant="adaptive_fr", fr_last=0.70 + afr_id, face_motion=0.10 * afr_motion))
    return rows


def test_g1_needs_facenet_identity_close_to_fixed_and_motion_kept():
    from ltx_baseline.avatar_hypotheses import g1_fr_adaptive_vs_fixed
    assert g1_fr_adaptive_vs_fixed(_g_rows(afr_id=-0.01, afr_motion=1.2))["verdict"] == "SUPPORTED"
    assert g1_fr_adaptive_vs_fixed(_g_rows(afr_id=-0.10, afr_motion=1.2))["verdict"] == "NOT SUPPORTED"
    assert g1_fr_adaptive_vs_fixed(_g_rows(afr_id=0.0, afr_motion=0.8))["verdict"] == "NOT SUPPORTED"
    assert g1_fr_adaptive_vs_fixed(_g_rows(n=4))["verdict"] == "INCONCLUSIVE"
    no_fr = [{k: v for k, v in r.items() if k != "fr_last"} for r in _g_rows()]
    assert g1_fr_adaptive_vs_fixed(no_fr)["verdict"] == "INCONCLUSIVE"          # no FaceNet scores -> no verdict


def test_g2_needs_a_clear_gain_over_the_dino_driven_controller():
    from ltx_baseline.avatar_hypotheses import g2_fr_adaptive_vs_dino_adaptive
    assert g2_fr_adaptive_vs_dino_adaptive(_g_rows(afr_vs_dino=0.10))["verdict"] == "SUPPORTED"
    assert g2_fr_adaptive_vs_dino_adaptive(_g_rows(afr_vs_dino=0.02))["verdict"] == "NOT SUPPORTED"
