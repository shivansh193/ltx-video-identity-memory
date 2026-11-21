"""Pre-registered decision rules for the memory research notebook.

The rules are fixed HERE, before any run, so a result cannot be reinterpreted afterwards. Each
hypothesis maps rows produced by the notebook to SUPPORTED / NOT SUPPORTED / INCONCLUSIVE:

  H1  Release: memory shown only in the early denoising steps keeps identity WITHOUT freezing.
  H2  Dynamic-damped memory: damping the temporal-varying part of a freezing placement restores
      motion while keeping identity.
  H3  Static-boosted memory: amplifying only the static part of an already motion-preserving
      placement improves identity at little motion cost (ordinary guidance did not: first run).
  H4  Not just conditioning noise: memory beats the pipeline's own noise knob at matched noise.
  H5  Feedback beats open-loop: a closed-loop or bank policy ends a chain with better identity than
      naive chaining at matched motion.

Common rules: identity = DINOv2 recovery (ResNet if DINOv2 is unavailable); "keeps motion" means >=
MOTION_FLOOR of baseline on EVERY unit (an (image, seed) pair), never on average; fewer than
MIN_UNITS units -> INCONCLUSIVE, whatever the numbers say; a pilot cannot support a hypothesis.

Rows are plain dicts (see the notebook); the fields read here are documented per function.
"""
from __future__ import annotations

import numpy as np

from .memory_eval import paired_bootstrap_ci, qualifying

MOTION_FLOOR = 0.7
MIN_UNITS = 3
H1_MIN_RECOVERY = 0.25
H2_MIN_RECOVERY = 0.25
H3_MIN_GAIN, H3_MIN_MOTION_KEEP = 0.10, 0.90
H4_MIN_RECOVERY = 0.15
H5_MIN_GAIN, H5_MOTION_BAND = 0.05, (0.8, 1.25)

SUPPORTED, NOT_SUPPORTED, INCONCLUSIVE = "SUPPORTED", "NOT SUPPORTED", "INCONCLUSIVE"


def _units(rows):
    return {r["image"] for r in rows}


def _by_condition(rows):
    out = {}
    for r in rows:
        out.setdefault(r["condition"], []).append(r)
    return out


def _result(hid, claim, rule, verdict, evidence, **details):
    return {"id": hid, "claim": claim, "rule": rule, "verdict": verdict, "evidence": evidence, "details": details}


def _fmt(q):
    return f"recovery {q['mean']:+.2f}, worst-unit motion {q['min_retention']:.2f}"


def h1_release(rows, metric, floor=MOTION_FLOOR):
    """rows: group 'release' with fields condition, window=[a, b], placement, strength (+ metric, motion_retention)."""
    rule = f"some early-only window (starts at 0, ends < 1) keeps >= {floor:.0%} motion on every unit and recovery >= {H1_MIN_RECOVERY}"
    claim = "Early-only memory keeps identity without freezing"
    rows = [r for r in rows if r.get("group") == "release"]
    mem = [r for r in rows if r.get("window") is not None]
    if len(_units(rows)) < MIN_UNITS:
        return _result("H1", claim, rule, INCONCLUSIVE, f"only {len(_units(rows))} unit(s) < {MIN_UNITS}")
    by = _by_condition(mem)
    scored = {c: qualifying(rs, c, metric, floor) for c, rs in by.items()}
    early = {c: q for c, q in scored.items() if by[c][0]["window"][0] == 0.0 and by[c][0]["window"][1] < 1.0}
    full = {c: q for c, q in scored.items() if by[c][0]["window"] == [0.0, 1.0]}
    ok = {c: q for c, q in early.items() if q["ok"] and q["mean"] >= H1_MIN_RECOVERY}
    if ok:
        best = max(ok, key=lambda c: ok[c]["mean"])
        ev = f"{best}: {_fmt(ok[best])}"
        pair = [c for c in full if by[c][0]["placement"] == by[best][0]["placement"] and by[c][0]["strength"] == by[best][0]["strength"]]
        if pair:
            ev += f"; same placement/strength shown for all steps: {_fmt(full[pair[0]])}"
        return _result("H1", claim, rule, SUPPORTED, ev, best=best)
    top = max(early, key=lambda c: early[c]["mean"], default=None)
    return _result("H1", claim, rule, NOT_SUPPORTED, "no early-only window qualifies" + (f"; closest {top}: {_fmt(early[top])}" if top else ""))


def h2_dynamic_damped(rows, metric, floor=MOTION_FLOOR):
    """rows: group 'split' with fields condition, w_dc, w_ac, placement, strength. Candidates: w_ac < 1 <= w_dc
    on a placement that froze the clip when unguided."""
    rule = f"some config with w_ac < 1 <= w_dc keeps >= {floor:.0%} motion on every unit and recovery >= {H2_MIN_RECOVERY}"
    claim = "Damping the dynamic part of a freezing memory restores motion and keeps identity"
    rows = [r for r in rows if r.get("group") == "split"]
    if len(_units(rows)) < MIN_UNITS:
        return _result("H2", claim, rule, INCONCLUSIVE, f"only {len(_units(rows))} unit(s) < {MIN_UNITS}")
    by = _by_condition(rows)
    cand = {c: qualifying(rs, c, metric, floor) for c, rs in by.items()
            if rs[0]["w_ac"] < 1.0 <= rs[0]["w_dc"]}
    ok = {c: q for c, q in cand.items() if q["ok"] and q["mean"] >= H2_MIN_RECOVERY}
    if ok:
        best = max(ok, key=lambda c: ok[c]["mean"])
        return _result("H2", claim, rule, SUPPORTED, f"{best}: {_fmt(ok[best])}", best=best)
    top = max(cand, key=lambda c: cand[c]["mean"], default=None)
    return _result("H2", claim, rule, NOT_SUPPORTED, "no damped config qualifies" + (f"; closest {top}: {_fmt(cand[top])}" if top else ""))


def h3_static_boost(rows, metric, ref_condition):
    """rows: group 'split'; `ref_condition` = the unguided (w_dc = w_ac = 1) row of the motion-preserving base config."""
    rule = (f"some w_dc > 1, w_ac = 1 config gains >= {H3_MIN_GAIN} recovery over the unguided base while keeping "
            f">= {H3_MIN_MOTION_KEEP:.0%} of its motion (paired by unit)")
    claim = "Amplifying only the static part of memory improves identity cheaply"
    rows = [r for r in rows if r.get("group") == "split"]
    if len(_units(rows)) < MIN_UNITS:
        return _result("H3", claim, rule, INCONCLUSIVE, f"only {len(_units(rows))} unit(s) < {MIN_UNITS}")
    by = _by_condition(rows)
    ref = {r["image"]: r for r in by.get(ref_condition, [])}
    if not ref:
        return _result("H3", claim, rule, INCONCLUSIVE, f"reference condition {ref_condition!r} missing")
    best, best_gain = None, -np.inf
    for c, rs in by.items():
        if not (rs[0]["w_ac"] == 1.0 and rs[0]["w_dc"] > 1.0 and rs[0]["placement"] == by[ref_condition][0]["placement"]
                and rs[0]["strength"] == by[ref_condition][0]["strength"]):
            continue
        gains = [r[metric] - ref[r["image"]][metric] for r in rs if r["image"] in ref]
        keep = [r["motion"] / max(ref[r["image"]]["motion"], 1e-9) for r in rs if r["image"] in ref]
        mean, lo, hi = paired_bootstrap_ci(gains)
        if mean > best_gain:
            best, best_gain, best_info = c, mean, (lo, hi, float(np.mean(keep)), float(min(keep)))
    if best is None:
        return _result("H3", claim, rule, INCONCLUSIVE, "no w_dc > 1, w_ac = 1 condition on the reference base")
    lo, hi, keep_mean, keep_min = best_info
    ok = best_gain >= H3_MIN_GAIN and keep_min >= H3_MIN_MOTION_KEEP
    ev = f"{best}: gain {best_gain:+.2f} (90% CI {lo:+.2f}..{hi:+.2f}), motion kept vs base {keep_mean:.2f} (worst {keep_min:.2f})"
    # informational control (not part of the rule): ordinary isotropic guidance on the same base
    for c, rs in by.items():
        if rs[0]["w_dc"] == rs[0]["w_ac"] > 1.0 and rs[0].get("placement") == by[ref_condition][0]["placement"] \
                and rs[0].get("strength") == by[ref_condition][0]["strength"]:
            g = [r[metric] - ref[r["image"]][metric] for r in rs if r["image"] in ref]
            ev += f"; isotropic control {c}: gain {np.mean(g):+.2f}"
            break
    return _result("H3", claim, rule, SUPPORTED if ok else NOT_SUPPORTED, ev, best=best)


def h4_beats_noise(rows, metric, floor=MOTION_FLOOR):
    """rows: group 'noise' (recovery already computed against the matched-noise 'none' row): fields condition,
    noise, is_memory."""
    rule = (f"at >= 2 noise levels some memory setting keeps >= {floor:.0%} motion on every unit with recovery "
            f">= {H4_MIN_RECOVERY} against the same noise level without memory")
    claim = "Memory helps beyond what the conditioning-noise knob already does"
    rows = [r for r in rows if r.get("group") == "noise" and r.get("is_memory")]
    if len(_units(rows)) < MIN_UNITS:
        return _result("H4", claim, rule, INCONCLUSIVE, f"only {len(_units(rows))} unit(s) < {MIN_UNITS}")
    levels = sorted({r["noise"] for r in rows})
    per_level = {}
    for n in levels:
        sub = [r for r in rows if r["noise"] == n]
        by = _by_condition(sub)
        qs = {c: qualifying(rs, c, metric, floor) for c, rs in by.items()}
        good = {c: q for c, q in qs.items() if q["ok"] and q["mean"] >= H4_MIN_RECOVERY}
        per_level[n] = max(good, key=lambda c: good[c]["mean"]) if good else None
    passed = [n for n, c in per_level.items() if c]
    ev = "; ".join(f"noise {n}: " + (c if c else "none qualifies") for n, c in per_level.items())
    return _result("H4", claim, rule, SUPPORTED if len(passed) >= 2 else NOT_SUPPORTED, ev, per_level=per_level)


def h5_chains(chain_rows, metric_key="dino_last", fallback_key="res_last"):
    """chain_rows: fields image (unit id), variant, kind == 'chain', <metric_key>, motion."""
    rule = (f"a variant ends >= {H5_MIN_GAIN} above naive chaining on identity at motion within "
            f"{H5_MOTION_BAND[0]}-{H5_MOTION_BAND[1]}x of naive, on a majority of units")
    claim = "Feedback-driven memory policies beat naive chaining at matched motion"
    rows = [r for r in chain_rows if r.get("kind", "chain") == "chain" and "error" not in r]
    key = metric_key if rows and all(metric_key in r for r in rows) else fallback_key
    units = _units(rows)
    if len(units) < 2:
        return _result("H5", claim, rule, INCONCLUSIVE, f"only {len(units)} chain unit(s) < 2")
    naive = {r["image"]: r for r in rows if r["variant"] == "naive"}
    if not naive:
        return _result("H5", claim, rule, INCONCLUSIVE, "no 'naive' chain rows")
    out, best = {}, None
    for v in sorted({r["variant"] for r in rows} - {"naive"}):
        passes, gains, ratios = 0, [], []
        for r in (x for x in rows if x["variant"] == v and x["image"] in naive):
            n = naive[r["image"]]
            g, ratio = r[key] - n[key], r["motion"] / max(n["motion"], 1e-9)
            gains.append(g); ratios.append(ratio)
            passes += int(g >= H5_MIN_GAIN and H5_MOTION_BAND[0] <= ratio <= H5_MOTION_BAND[1])
        if gains:
            out[v] = {"passes": passes, "n": len(gains), "mean_gain": float(np.mean(gains)), "mean_motion_ratio": float(np.mean(ratios))}
    winners = {v: d for v, d in out.items() if d["passes"] > d["n"] / 2}
    ev = "; ".join(f"{v}: {d['passes']}/{d['n']} units pass, gain {d['mean_gain']:+.3f}, motion x{d['mean_motion_ratio']:.2f}" for v, d in out.items())
    if winners:
        best = max(winners, key=lambda v: winners[v]["mean_gain"])
    return _result("H5", claim, rule, SUPPORTED if winners else NOT_SUPPORTED, ev or "no non-naive variants", best=best, metric=key)


def format_report(report: list[dict]) -> str:
    lines = ["| # | Claim | Verdict | Evidence |", "| --- | --- | --- | --- |"]
    for h in report:
        lines.append(f"| {h['id']} | {h['claim']} | **{h['verdict']}** | {h['evidence']} |")
    lines.append("")
    lines.append("Rules (fixed before the run):")
    lines += [f"- {h['id']}: {h['rule']}" for h in report]
    return "\n".join(lines)
