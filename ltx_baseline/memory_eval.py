"""Evaluation for the memory study.

Design choices (each exists to block a specific way of fooling ourselves):

* Drift-recovery PROBE. The handoff frame is a *simulated-degraded* copy B of the clean anchor A
  (blur + desaturation + brightness/contrast loss + a small shift). Without memory the clip
  should follow B; if memory tokens work it moves back toward A. This isolates "does the model use
  the memory token" from everything else, at the cost of one segment per condition.
* Two feature spaces: ResNet18 (also what the verifier of the first notebook used) and DINOv2 (a
  different family). Claims should hold on both.
* A motion floor. A clip that simply freezes on the anchor scores perfect similarity, so every
  recovery number is reported next to motion retention, and the "best" config must keep motion.
* Normalised recovery: (sim_cond - sim_base) / (1 - sim_base) -- 0 = no better than no memory,
  1 = fully back to the anchor. Comparable across images with different headroom.
* Paired by image: with only a handful of images, report mean paired delta and k/N images improved,
  not p-values.
"""
from __future__ import annotations

import colorsys  # noqa: F401  (documented dependency of hue handling below)

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

DRIFT_LEVELS = {
    "mild":   dict(blur=1.5, color=0.80, bright=0.92, contrast=0.92, hue=0.02, shift=1),
    "medium": dict(blur=3.0, color=0.55, bright=0.85, contrast=0.80, hue=0.04, shift=3),
    "strong": dict(blur=5.0, color=0.35, bright=0.75, contrast=0.65, hue=0.08, shift=6),
}


def _hue_shift(img: Image.Image, delta: float) -> Image.Image:
    hsv = np.asarray(img.convert("HSV")).copy()
    hsv[..., 0] = (hsv[..., 0].astype(np.int32) + int(round(delta * 255))) % 256
    return Image.fromarray(hsv, "HSV").convert("RGB")


def simulate_drift(img: Image.Image, level: str = "medium") -> Image.Image:
    """Deterministic stand-in for the quality loss a chained segment inherits."""
    p = DRIFT_LEVELS[level]
    out = img.convert("RGB").filter(ImageFilter.GaussianBlur(p["blur"]))
    out = ImageEnhance.Color(out).enhance(p["color"])
    out = ImageEnhance.Brightness(out).enhance(p["bright"])
    out = ImageEnhance.Contrast(out).enhance(p["contrast"])
    out = _hue_shift(out, p["hue"])
    arr = np.roll(np.asarray(out), shift=(p["shift"], p["shift"]), axis=(0, 1))
    return Image.fromarray(arr)


def late_mean(series, frac: float = 0.25) -> float:
    n = max(1, int(round(len(series) * frac)))
    return float(np.mean(series[-n:]))


def probe_summary(frames, anchor, handoff, with_dino: bool = True) -> dict:
    """Metrics for one probe clip. `late` = mean over the last 25 % of frames (frame 0 is the pinned
    handoff, so early frames say nothing about memory)."""
    from .eval_features import anchor_similarity_curve
    from .metrics import temporal_consistency_score

    flow = temporal_consistency_score(frames)
    a = anchor_similarity_curve(frames, anchor)["per_frame_anchor_sim"]
    b = anchor_similarity_curve(frames, handoff)["per_frame_anchor_sim"]
    out = {"motion": flow["flow_mag_mean"], "flow_cv": flow["flow_cv"],
           "res_anchor_late": late_mean(a), "res_handoff_late": late_mean(b),
           "res_anchor_curve": a, "res_handoff_curve": b}
    if with_dino:
        try:
            from .eval_dino import dino_similarity_curve
            da, db = dino_similarity_curve(frames, anchor), dino_similarity_curve(frames, handoff)
            out.update(dino_anchor_late=late_mean(da), dino_handoff_late=late_mean(db), dino_anchor_curve=da)
        except Exception as e:  # noqa: BLE001 - optional held-out metric
            out["dino_error"] = f"{type(e).__name__}: {e}"
    return out


def recovery(sim_cond: float, sim_base: float, ceiling: float = 1.0, eps: float = 1e-6) -> float:
    return (sim_cond - sim_base) / max(ceiling - sim_base, eps)


def motion_retention(m_cond: float, m_base: float, eps: float = 1e-6) -> float:
    return m_cond / max(m_base, eps)


def pareto_front(points: list[tuple[float, float]]) -> list[int]:
    """Indices of points not dominated when maximising both coordinates."""
    keep = []
    for i, (x, y) in enumerate(points):
        if not any((x2 >= x and y2 >= y) and (x2 > x or y2 > y) for j, (x2, y2) in enumerate(points) if j != i):
            keep.append(i)
    return keep


def paired_summary(rows: list[dict], baseline: str, metric: str, margin: float = 0.0) -> dict[str, dict]:
    """rows: [{'image', 'condition', <metric>}]. Per condition: mean paired delta vs `baseline` across
    images and how many images improved by more than `margin` (so noise-level gains are not counted)."""
    by = {}
    for r in rows:
        by.setdefault(r["condition"], {})[r["image"]] = r[metric]
    base = by[baseline]
    out = {}
    for cond, vals in by.items():
        if cond == baseline:
            continue
        deltas = [vals[i] - base[i] for i in vals if i in base]
        if deltas:
            out[cond] = {"mean_delta": float(np.mean(deltas)), "improved": int(sum(d > margin for d in deltas)),
                         "n": len(deltas)}
    return out


def choose_best(rows: list[dict], baseline: str, metric: str = "dino_recovery",
                motion_floor: float = 0.7) -> tuple[str | None, dict]:
    """Best non-baseline condition by mean `metric` over images among those that keep >= motion_floor
    of the baseline's motion on EVERY image (a mean would let one image hide a failure -- the first
    real run's `early@0.5` passed on the mean with astronaut at 0.59). Returns (name or None, table);
    the table carries both the mean and the worst-image retention."""
    conds = {}
    for r in rows:
        conds.setdefault(r["condition"], []).append(r)
    table = {c: {"metric": float(np.mean([x[metric] for x in rs])),
                 "retention": float(np.mean([x["motion_retention"] for x in rs])),
                 "min_retention": float(np.min([x["motion_retention"] for x in rs]))}
             for c, rs in conds.items() if c != baseline}
    ok = {c: v for c, v in table.items() if v["min_retention"] >= motion_floor}
    if not ok:
        return None, table
    return max(ok, key=lambda c: ok[c]["metric"]), table


# ----------------------------------------------------------------------------------------------
# Research-notebook evaluation: units, matched baselines, pre-registered decision rules.
# A "unit" is one (image, seed) pair; rows carry unit id in r["image"] so the paired helpers above
# work unchanged, plus r["img"] / r["seed"] for display.
# ----------------------------------------------------------------------------------------------

def finalize_rows(rows: list[dict], baseline_fn=None, with_dino: bool = True) -> str:
    """Add res_recovery / dino_recovery / motion_retention to every row, each relative to ITS
    unit's baseline row. `baseline_fn(row) -> condition name of the matching baseline` (default
    'none'; the noise factorial passes a function that matches the conditioning-noise level).
    Returns the metric to select on ('dino_recovery' if every row has it, else 'res_recovery')."""
    baseline_fn = baseline_fn or (lambda r: "none")
    base = {(r["image"], r["condition"]): r for r in rows}
    for r in rows:
        b = base.get((r["image"], baseline_fn(r)))
        if b is None:
            raise KeyError(f"no baseline row {baseline_fn(r)!r} for unit {r['image']!r}")
        r["res_recovery"] = recovery(r["res_anchor_late"], b["res_anchor_late"])
        r["motion_retention"] = motion_retention(r["motion"], b["motion"])
        if with_dino and "dino_anchor_late" in r and "dino_anchor_late" in b:
            r["dino_recovery"] = recovery(r["dino_anchor_late"], b["dino_anchor_late"])
    return "dino_recovery" if with_dino and all("dino_recovery" in r for r in rows) else "res_recovery"


def qualifying(rows: list[dict], condition: str, metric: str, floor: float = 0.7) -> dict:
    """Does `condition` keep >= floor of baseline motion on EVERY unit? Also mean/min of `metric`."""
    rs = [r for r in rows if r["condition"] == condition]
    if not rs:
        return {"n": 0, "ok": False, "mean": float("nan"), "min": float("nan"), "min_retention": float("nan")}
    ret = [r["motion_retention"] for r in rs]
    vals = [r[metric] for r in rs]
    return {"n": len(rs), "ok": bool(min(ret) >= floor), "mean": float(np.mean(vals)), "min": float(np.min(vals)),
            "min_retention": float(min(ret)), "mean_retention": float(np.mean(ret))}


def paired_bootstrap_ci(deltas, n_boot: int = 2000, alpha: float = 0.10, seed: int = 0) -> tuple[float, float, float]:
    """(mean, lo, hi) of paired deltas by percentile bootstrap over units. With < 3 units the interval
    is meaningless, so (mean, nan, nan) is returned instead of a falsely tight one."""
    d = np.asarray(list(deltas), dtype=float)
    if d.size == 0:
        return float("nan"), float("nan"), float("nan")
    if d.size < 3:
        return float(d.mean()), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = rng.choice(d, size=(n_boot, d.size), replace=True).mean(axis=1)
    return float(d.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def hypervolume(points: list[tuple[float, float]], ref: tuple[float, float]) -> float:
    """2-D hypervolume (area dominated by the Pareto front above the reference point) when maximising
    both coordinates -- a single number for 'how good is this method's whole identity/motion trade-off
    curve', so methods with different operating points can be compared."""
    pts = [p for p in points if p[0] > ref[0] and p[1] > ref[1]]
    xs = sorted({p[0] for p in pts}, reverse=True)
    area = 0.0
    for k, x in enumerate(xs):
        best_y = max(p[1] for p in pts if p[0] >= x)           # staircase height at this x
        x_next = xs[k + 1] if k + 1 < len(xs) else ref[0]
        area += (x - x_next) * (best_y - ref[1])
    return float(area)
