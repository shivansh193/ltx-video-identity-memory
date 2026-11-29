"""Pre-registered decision rules for the avatar notebook (fixed here, before any run).

  A1  Pin beats paste: pinning the unchanged region during denoising gives a less visible seam at the region boundary than pasting
      the reference back afterwards, without losing motion inside the region.
  A2  Required pixels only: the pinned clip changes far fewer pixels than the unconstrained clip, keeps the background exact, and
      keeps the motion inside the region.
  A3  Chains: avatar chaining (background held at the original every segment) ends a long clip with better identity than naive
      chaining, at matched motion inside the region, with a much smaller background drift.

  B1  Face + memory: with everything outside a face box pasted back to frame 0, a memory token raises the identity of the face itself
      (face-crop DINOv2) without freezing the face. B2: the same along a chain.
  C1  Tracked + gated: the face region follows the head and each segment keeps the best of N candidates by face identity (motion floor,
      head inside region); judged on a held-out identity metric as well, because selection optimises the DINO score itself.
  D1  New identities: on people the method was NOT developed on, the full method (background hold + memory token + tracking + best-of-N)
      ends a chain with better face identity than naive chaining; judged on DINOv2 AND the held-out ResNet18 metric, at kept motion.
  D2  The same for the memory token alone (background hold + memory token, no tracking, no selection): the cheap version.
  E1  Adaptive memory: the memory strength is set per segment from how far the hand-off face has drifted (adaptive_strength). It should keep the
      identity of always-on memory (within 0.03 on face-crop DINOv2) while keeping at least as much face motion, on a majority of chains.
  E2  Against the restart baseline (every segment restarted from the reference photo): the chained adaptive variant has a much less visible seam
      (restart's seam-jump ratio >= 1.5x its own) while its identity is within 0.10 of restart's, on a majority of chains.
  F1  Longer chains: after 24 s the memory variant still ends >= 0.10 above naive chaining on face-crop DINOv2, on a majority of identities. F2: the same for adaptive.
  G1  The same adaptive controller driven by a FaceNet (face-recognition) drift score instead of DINOv2: it keeps always-on memory's FaceNet identity
      (within 0.03) while keeping at least its face motion, on a majority of chains. G2: it ends >= 0.05 above the DINOv2-driven controller on FaceNet identity.
      Caveat fixed in advance: FaceNet is both the controller's signal and the judge here, so a pass is not independent evidence; DINOv2 is reported alongside.
Common rules: a unit is an (image, seed) pair (chain unit: an image); "keeps motion" means >= MOTION_FLOOR of the comparison clip's
motion inside the same region on EVERY unit; fewer than MIN_UNITS units -> INCONCLUSIVE whatever the numbers say.
Rows are plain dicts: image (unit id), variant, bg_drift_mean, changed_frac, region_motion, seam_ratio, dino_late (clips);
image, variant, dino_last, region_motion, bg_drift_end (chains)."""
from __future__ import annotations

import numpy as np

from .memory_hypotheses import INCONCLUSIVE, NOT_SUPPORTED, SUPPORTED, _result

MOTION_FLOOR = 0.7
MIN_UNITS, MIN_CHAIN_UNITS = 3, 2
A1_SEAM_REDUCTION, A1_MIN_EXCESS = 0.25, 0.05
A2_CHANGED_RATIO, A2_BG_DRIFT = 0.5, 1.0
A3_MIN_GAIN, A3_BG_RATIO = 0.05, 0.5


def _by(rows, variant):
    return {r["image"]: r for r in rows if r["variant"] == variant and "error" not in r}


def a1_pin_beats_paste(rows, pin="pin", paste="composite"):
    rule = (f"on a majority of units where pasting leaves a visible seam (seam ratio - 1 > {A1_MIN_EXCESS}), pinning cuts that excess by "
            f">= {int(A1_SEAM_REDUCTION * 100)}%, and keeps >= {MOTION_FLOOR} of the pasted clip's region motion on every unit")
    claim = "Pinning the background during denoising beats pasting it back afterwards"
    p, c = _by(rows, pin), _by(rows, paste)
    units = sorted(set(p) & set(c))
    if len(units) < MIN_UNITS:
        return _result("A1", claim, rule, INCONCLUSIVE, f"only {len(units)} unit(s) < {MIN_UNITS}")
    seam_units = [u for u in units if c[u]["seam_ratio"] - 1.0 > A1_MIN_EXCESS]
    if not seam_units:
        return _result("A1", claim, rule, INCONCLUSIVE, "pasting left no visible seam to improve on")
    wins = sum(int((p[u]["seam_ratio"] - 1.0) <= (1.0 - A1_SEAM_REDUCTION) * (c[u]["seam_ratio"] - 1.0)) for u in seam_units)
    keep = [p[u]["region_motion"] / max(c[u]["region_motion"], 1e-9) for u in units]
    ok = wins > len(seam_units) / 2 and min(keep) >= MOTION_FLOOR
    ev = (f"seam excess cut on {wins}/{len(seam_units)} units (mean paste {np.mean([c[u]['seam_ratio'] for u in seam_units]):.2f} -> pin "
          f"{np.mean([p[u]['seam_ratio'] for u in seam_units]):.2f}); worst-unit region motion vs paste {min(keep):.2f}")
    return _result("A1", claim, rule, SUPPORTED if ok else NOT_SUPPORTED, ev)


def a2_required_pixels_only(rows, pin="pin", plain="plain"):
    rule = (f"pinned clip changes <= {A2_CHANGED_RATIO}x the pixels the unconstrained clip changes on a majority of units, background drift "
            f"<= {A2_BG_DRIFT} (0-255) on every unit, region motion >= {MOTION_FLOOR} of the unconstrained clip on every unit")
    claim = "Only the required pixels change, and the motion inside them survives"
    p, c = _by(rows, pin), _by(rows, plain)
    units = sorted(set(p) & set(c))
    if len(units) < MIN_UNITS:
        return _result("A2", claim, rule, INCONCLUSIVE, f"only {len(units)} unit(s) < {MIN_UNITS}")
    ratio = [p[u]["changed_frac"] / max(c[u]["changed_frac"], 1e-9) for u in units]
    keep = [p[u]["region_motion"] / max(c[u]["region_motion"], 1e-9) for u in units]
    bg = [p[u]["bg_drift_mean"] for u in units]
    ok = sum(r <= A2_CHANGED_RATIO for r in ratio) > len(units) / 2 and max(bg) <= A2_BG_DRIFT and min(keep) >= MOTION_FLOOR
    ev = (f"changed pixels x{np.mean(ratio):.2f} of the unconstrained clip (<= {A2_CHANGED_RATIO}x on {sum(r <= A2_CHANGED_RATIO for r in ratio)}/"
          f"{len(units)}); worst-unit background drift {max(bg):.2f}; worst-unit region motion kept {min(keep):.2f}")
    return _result("A2", claim, rule, SUPPORTED if ok else NOT_SUPPORTED, ev)


B_MIN_GAIN, B_CHAIN_MIN_GAIN = 0.03, 0.05


def _gain_rows(rows, base, key_val, key_motion, min_gain, min_units):
    """Per memory variant: units where face identity beats `base` by >= min_gain AND face motion stays >= MOTION_FLOOR of base's."""
    b = _by(rows, base)
    out = {}
    for v in sorted({r["variant"] for r in rows if "error" not in r} - {base}):
        gains, keeps, passes = [], [], 0
        for u, r in _by(rows, v).items():
            if u not in b:
                continue
            gain, keep = r[key_val] - b[u][key_val], r[key_motion] / max(b[u][key_motion], 1e-9)
            gains.append(gain); keeps.append(keep)
            passes += int(gain >= min_gain and keep >= MOTION_FLOOR)
        if len(gains) >= min_units:
            out[v] = {"passes": passes, "n": len(gains), "gain": float(np.mean(gains)), "keep": float(np.mean(keeps))}
    return b, out


def b1_face_memory(rows, base="base"):
    rule = (f"with the background held outside the face box, a memory-token variant raises face-crop identity (late frames) by >= {B_MIN_GAIN} over "
            f"the no-memory clip while keeping >= {MOTION_FLOOR} of its face-region motion, on a majority of units (uncorrected over the variants tried)")
    claim = "Memory tokens fix the face identity once the problem is confined to the face"
    b, out = _gain_rows(rows, base, "face_late", "face_motion", B_MIN_GAIN, 1)
    if len(b) < MIN_UNITS or not out:
        return _result("B1", claim, rule, INCONCLUSIVE, f"only {len(b)} unit(s) < {MIN_UNITS}" if len(b) < MIN_UNITS else "no memory variant rows")
    winners = {v: d for v, d in out.items() if d["passes"] > d["n"] / 2}
    ev = "; ".join(f"{v}: {d['passes']}/{d['n']} units pass, face identity {d['gain']:+.3f}, face motion x{d['keep']:.2f}" for v, d in out.items())
    ev += f"  [{len(out)} variants tried, no multiple-comparison correction]"
    best = max(winners, key=lambda v: winners[v]["gain"]) if winners else None
    return _result("B1", claim, rule, SUPPORTED if winners else NOT_SUPPORTED, ev, best=best)


def b2_face_memory_chains(chain_rows, base="base"):
    rule = (f"in a chain, a memory-token variant ends >= {B_CHAIN_MIN_GAIN} above the no-memory chain on face-crop identity (late frames) with "
            f">= {MOTION_FLOOR} of its face motion, on a majority of chain units (and at least {MIN_CHAIN_UNITS} units)")
    claim = "Memory tokens stop the face identity drifting along a chain"
    rows = [r for r in chain_rows if r.get("kind", "chain") == "chain"]
    b, out = _gain_rows(rows, base, "face_last", "face_motion", B_CHAIN_MIN_GAIN, 1)
    if len(b) < MIN_CHAIN_UNITS or not out:
        return _result("B2", claim, rule, INCONCLUSIVE, f"only {len(b)} chain unit(s) < {MIN_CHAIN_UNITS}" if len(b) < MIN_CHAIN_UNITS else "no memory chain rows")
    winners = {v: d for v, d in out.items() if d["passes"] > d["n"] / 2}
    ev = "; ".join(f"{v}: {d['passes']}/{d['n']} units pass, face identity {d['gain']:+.3f}, face motion x{d['keep']:.2f}" for v, d in out.items())
    best = max(winners, key=lambda v: winners[v]["gain"]) if winners else None
    return _result("B2", claim, rule, SUPPORTED if winners else NOT_SUPPORTED, ev, best=best)


C_DINO_GAIN, C_HELDOUT_GAIN, MIN_C_UNITS = 0.05, 0.01, 3


def c1_gated_tracked_chains(chain_rows, base="fixed"):
    rule = (f"on >= {MIN_C_UNITS} chain units, a variant (head tracking and/or best-of-N face-identity selection) ends >= {C_DINO_GAIN} above the "
            f"`{base}` chain on face-crop DINOv2 (the metric selection used) AND >= {C_HELDOUT_GAIN} on a held-out identity metric the selection never saw "
            f"(ResNet18 face crop), with >= {MOTION_FLOOR} of its face motion, on a majority of units")
    claim = "Head tracking and identity-gated selection improve the chained face beyond a fixed box with memory"
    rows = [r for r in chain_rows if r.get("kind", "chain") == "chain" and "error" not in r]
    b = _by(rows, base)
    if len(b) < MIN_C_UNITS:
        return _result("C1", claim, rule, INCONCLUSIVE, f"only {len(b)} chain unit(s) < {MIN_C_UNITS}")
    out = {}
    for v in sorted({r["variant"] for r in rows} - {base}):
        gd, gh, ks, passes = [], [], [], 0
        for u, r in _by(rows, v).items():
            if u not in b:
                continue
            d, h = r["face_last"] - b[u]["face_last"], r["face_heldout"] - b[u]["face_heldout"]
            k = r["face_motion"] / max(b[u]["face_motion"], 1e-9)
            gd.append(d); gh.append(h); ks.append(k)
            passes += int(d >= C_DINO_GAIN and h >= C_HELDOUT_GAIN and k >= MOTION_FLOOR)
        if gd:
            out[v] = {"passes": passes, "n": len(gd), "dino": float(np.mean(gd)), "heldout": float(np.mean(gh)), "keep": float(np.mean(ks))}
    winners = {v: d for v, d in out.items() if d["passes"] > d["n"] / 2}
    ev = "; ".join(f"{v}: {d['passes']}/{d['n']} pass, DINO {d['dino']:+.3f}, held-out {d['heldout']:+.3f}, face motion x{d['keep']:.2f}" for v, d in out.items())
    best = max(winners, key=lambda v: winners[v]["dino"]) if winners else None
    return _result("C1", claim, rule, SUPPORTED if winners else NOT_SUPPORTED, ev or "no variant rows", best=best)


D_DINO_GAIN, D_HELDOUT_GAIN, MIN_IDENTITIES, MIN_ID_CHAINS = 0.10, 0.02, 2, 2


def _d_identities(rows, hid, claim, variant, base="naive"):
    rule = (f"on >= {MIN_IDENTITIES} identities not used to develop the method, `{variant}` ends a chain >= {D_DINO_GAIN} above `{base}` on face-crop DINOv2 "
            f"AND >= {D_HELDOUT_GAIN} on the held-out ResNet18 face-crop metric, with >= {MOTION_FLOOR} of its face motion; a chain passes on all three, an identity "
            f"passes when a majority of its chains (at least {MIN_ID_CHAINS}) pass, and the claim holds when a majority of identities pass")
    rows = [r for r in rows if "error" not in r]
    by_id = {}
    for r in rows:
        by_id.setdefault(r.get("img", r["image"].split("#")[0]), []).append(r)
    ids, passed, ev = [], 0, []
    for name, rs in sorted(by_id.items()):
        b, v = _by(rs, base), _by(rs, variant)
        chains = sorted(set(b) & set(v))
        if len(chains) < MIN_ID_CHAINS:
            continue
        ok = 0
        dd, hh, kk = [], [], []
        for u in chains:
            d, h = v[u]["face_last"] - b[u]["face_last"], v[u]["face_heldout"] - b[u]["face_heldout"]
            k = v[u]["face_motion"] / max(b[u]["face_motion"], 1e-9)
            dd.append(d); hh.append(h); kk.append(k)
            ok += int(d >= D_DINO_GAIN and h >= D_HELDOUT_GAIN and k >= MOTION_FLOOR)
        good = ok > len(chains) / 2
        ids.append(name); passed += int(good)
        ev.append(f"{name}: {ok}/{len(chains)} chains pass, DINO {np.mean(dd):+.3f}, held-out {np.mean(hh):+.3f}, face motion x{np.mean(kk):.2f}")
    if len(ids) < MIN_IDENTITIES:
        return _result(hid, claim, rule, INCONCLUSIVE, f"only {len(ids)} identity(ies) < {MIN_IDENTITIES}")
    return _result(hid, claim, rule, SUPPORTED if passed > len(ids) / 2 else NOT_SUPPORTED, "; ".join(ev))


def d1_new_identities_full(rows, variant="gated_tracked"):
    return _d_identities(rows, "D1", "The full method beats naive chaining on identities it was not developed on", variant)


def d2_new_identities_memory(rows, variant="fixed"):
    return _d_identities(rows, "D2", "The memory token alone beats naive chaining on identities it was not developed on", variant)


E_MIN_CHAINS, E_ID_TOL, E_RESTART_TOL, E_JUMP_RATIO = 6, 0.03, 0.10, 1.5
F_GAIN, F_MIN_IDENTITIES = 0.10, 2


def e1_adaptive_vs_fixed(rows, variant="adaptive", base="fixed"):
    rule = (f"on >= {E_MIN_CHAINS} chains, `{variant}` ends >= (`{base}` - {E_ID_TOL}) on face-crop DINOv2 AND keeps at least `{base}`'s face motion, "
            "on a majority of chains")
    claim = "Drift-driven memory strength keeps the identity of always-on memory without costing motion"
    rows = [r for r in rows if r.get("kind", "chain") == "chain" and "error" not in r]
    a, b = _by(rows, variant), _by(rows, base)
    units = sorted(set(a) & set(b))
    if len(units) < E_MIN_CHAINS:
        return _result("E1", claim, rule, INCONCLUSIVE, f"only {len(units)} chain(s) < {E_MIN_CHAINS}")
    ok = [u for u in units if a[u]["face_last"] >= b[u]["face_last"] - E_ID_TOL and a[u]["face_motion"] >= b[u]["face_motion"]]
    di = float(np.mean([a[u]["face_last"] - b[u]["face_last"] for u in units]))
    mo = float(np.mean([a[u]["face_motion"] / max(b[u]["face_motion"], 1e-9) for u in units]))
    ev = f"{len(ok)}/{len(units)} chains pass, identity {di:+.3f} vs {base}, face motion x{mo:.2f} vs {base}"
    return _result("E1", claim, rule, SUPPORTED if len(ok) > len(units) / 2 else NOT_SUPPORTED, ev)


def e2_adaptive_vs_restart(rows, variant="adaptive", base="restart"):
    rule = (f"on >= {E_MIN_CHAINS} chains, `{base}`'s seam-jump ratio is >= {E_JUMP_RATIO}x `{variant}`'s AND `{variant}` ends >= (`{base}` - {E_RESTART_TOL}) "
            "on face-crop DINOv2, on a majority of chains")
    claim = "Chaining with adaptive memory has a far smoother seam than restarting from the photo, at nearly the same identity"
    rows = [r for r in rows if r.get("kind", "chain") == "chain" and "error" not in r]
    a, b = _by(rows, variant), _by(rows, base)
    units = sorted(set(a) & set(b))
    if len(units) < E_MIN_CHAINS:
        return _result("E2", claim, rule, INCONCLUSIVE, f"only {len(units)} chain(s) < {E_MIN_CHAINS}")
    ok = [u for u in units if b[u]["jump_ratio"] >= E_JUMP_RATIO * a[u]["jump_ratio"] and a[u]["face_last"] >= b[u]["face_last"] - E_RESTART_TOL]
    jr = float(np.mean([b[u]["jump_ratio"] / max(a[u]["jump_ratio"], 1e-9) for u in units]))
    di = float(np.mean([a[u]["face_last"] - b[u]["face_last"] for u in units]))
    ev = f"{len(ok)}/{len(units)} chains pass, restart's seam jump x{jr:.2f} of {variant}'s, identity {di:+.3f} vs {base}"
    return _result("E2", claim, rule, SUPPORTED if len(ok) > len(units) / 2 else NOT_SUPPORTED, ev)


def f_long_chains(rows, variant, hid, base="naive"):
    rule = (f"on >= {F_MIN_IDENTITIES} identities, after a long chain `{variant}` ends >= {F_GAIN} above `{base}` on face-crop DINOv2, on a majority of identities")
    claim = f"The {variant} memory variant still holds the face after a long chain (well beyond 12 s)"
    rows = [r for r in rows if r.get("kind") == "long" and "error" not in r]
    a, b = _by(rows, variant), _by(rows, base)
    units = sorted(set(a) & set(b))
    if len(units) < F_MIN_IDENTITIES:
        return _result(hid, claim, rule, INCONCLUSIVE, f"only {len(units)} identity(ies) < {F_MIN_IDENTITIES}")
    ok = [u for u in units if a[u]["face_last"] - b[u]["face_last"] >= F_GAIN]
    ev = "; ".join(f"{u}: {a[u]['face_last'] - b[u]['face_last']:+.3f}" for u in units)
    return _result(hid, claim, rule, SUPPORTED if len(ok) > len(units) / 2 else NOT_SUPPORTED, f"{len(ok)}/{len(units)} identities pass ({ev})")


G_ID_TOL, G_GAIN, G_MIN_CHAINS = 0.03, 0.05, 6


def g1_fr_adaptive_vs_fixed(rows, variant="adaptive_fr", base="fixed"):
    rule = (f"on >= {G_MIN_CHAINS} chains, `{variant}` (strength driven by FaceNet drift) ends >= (`{base}` - {G_ID_TOL}) on FaceNet identity AND keeps at "
            f"least `{base}`'s face motion, on a majority of chains")
    claim = "Memory strength driven by a face-recognition score keeps the identity of always-on memory without costing motion"
    rows = [r for r in rows if r.get("kind", "chain") == "chain" and "error" not in r and "fr_last" in r]
    a, b = _by(rows, variant), _by(rows, base)
    units = sorted(set(a) & set(b))
    if len(units) < G_MIN_CHAINS:
        return _result("G1", claim, rule, INCONCLUSIVE, f"only {len(units)} chain(s) with FaceNet scores < {G_MIN_CHAINS}")
    ok = [u for u in units if a[u]["fr_last"] >= b[u]["fr_last"] - G_ID_TOL and a[u]["face_motion"] >= b[u]["face_motion"]]
    di = float(np.mean([a[u]["fr_last"] - b[u]["fr_last"] for u in units]))
    mo = float(np.mean([a[u]["face_motion"] / max(b[u]["face_motion"], 1e-9) for u in units]))
    ev = f"{len(ok)}/{len(units)} chains pass, FaceNet identity {di:+.3f} vs {base}, face motion x{mo:.2f} vs {base}"
    return _result("G1", claim, rule, SUPPORTED if len(ok) > len(units) / 2 else NOT_SUPPORTED, ev)


def g2_fr_adaptive_vs_dino_adaptive(rows, variant="adaptive_fr", base="adaptive"):
    rule = (f"on >= {G_MIN_CHAINS} chains, `{variant}` ends >= (`{base}` + {G_GAIN}) on FaceNet identity, on a majority of chains "
            f"(`{base}` is the same controller driven by DINOv2 drift)")
    claim = "Driving adaptive memory with a face-recognition score beats driving it with DINOv2"
    rows = [r for r in rows if r.get("kind", "chain") == "chain" and "error" not in r and "fr_last" in r]
    a, b = _by(rows, variant), _by(rows, base)
    units = sorted(set(a) & set(b))
    if len(units) < G_MIN_CHAINS:
        return _result("G2", claim, rule, INCONCLUSIVE, f"only {len(units)} chain(s) with FaceNet scores < {G_MIN_CHAINS}")
    ok = [u for u in units if a[u]["fr_last"] >= b[u]["fr_last"] + G_GAIN]
    di = float(np.mean([a[u]["fr_last"] - b[u]["fr_last"] for u in units]))
    ev = f"{len(ok)}/{len(units)} chains pass, FaceNet identity {di:+.3f} vs {base}"
    return _result("G2", claim, rule, SUPPORTED if len(ok) > len(units) / 2 else NOT_SUPPORTED, ev)


def f1_long_fixed(rows):
    return f_long_chains(rows, "fixed", "F1")


def f2_long_adaptive(rows):
    return f_long_chains(rows, "adaptive", "F2")


def a3_avatar_chains(chain_rows):
    rule = (f"an avatar chain ends >= {A3_MIN_GAIN} above naive chaining on identity, with region motion >= {MOTION_FLOOR} of naive's and "
            f"final background drift <= {A3_BG_RATIO}x naive's, on a majority of chain units")
    claim = "Avatar chaining beats naive chaining on identity at matched motion, with a held background"
    rows = [r for r in chain_rows if r.get("kind", "chain") == "chain" and "error" not in r]
    naive = _by(rows, "naive")
    variants = sorted({r["variant"] for r in rows} - {"naive"})
    if len(naive) < MIN_CHAIN_UNITS:
        return _result("A3", claim, rule, INCONCLUSIVE, f"only {len(naive)} chain unit(s) < {MIN_CHAIN_UNITS}")
    out = {}
    for v in variants:
        passes, gains, keeps, bgs = 0, [], [], []
        for u, r in _by(rows, v).items():
            if u not in naive:
                continue
            n = naive[u]
            gain, keep = r["dino_last"] - n["dino_last"], r["region_motion"] / max(n["region_motion"], 1e-9)
            bg = r["bg_drift_end"] / max(n["bg_drift_end"], 1e-9)
            gains.append(gain); keeps.append(keep); bgs.append(bg)
            passes += int(gain >= A3_MIN_GAIN and keep >= MOTION_FLOOR and bg <= A3_BG_RATIO)
        if gains:
            out[v] = {"passes": passes, "n": len(gains), "gain": float(np.mean(gains)), "keep": float(np.mean(keeps)), "bg": float(np.mean(bgs))}
    winners = {v: d for v, d in out.items() if d["passes"] > d["n"] / 2}
    ev = "; ".join(f"{v}: {d['passes']}/{d['n']} units pass, gain {d['gain']:+.3f}, region motion x{d['keep']:.2f}, bg drift x{d['bg']:.2f}"
                   for v, d in out.items()) or "no avatar chain rows"
    best = max(winners, key=lambda v: winners[v]["gain"]) if winners else None
    return _result("A3", claim, rule, SUPPORTED if winners else NOT_SUPPORTED, ev, best=best)
