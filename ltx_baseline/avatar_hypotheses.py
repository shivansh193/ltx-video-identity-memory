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
