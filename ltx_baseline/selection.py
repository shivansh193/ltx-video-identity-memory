"""Motion-gated consistency verifier for test-time selection (best-of-N over seeds).

Video-T1 (ICCV 2025) frames test-time scaling as search with verifiers. Our metrics are cheap
label-free verifiers, but a naive "most consistent wins" rule is gamed by FROZEN clips (zero
motion -> perfect smoothness, appearance similarity ~1). So selection is two-stage:

  1. motion gate  - drop candidates that move much less than the best-moving one
                    (relative, so it is unit-free) or below an absolute floor;
  2. consistency  - rank survivors on rank-normalised metrics (scale-free): high appearance
                    similarity floor (feat_sim_min), low motion jitter (flow_cv), and -- for
                    chained long video -- low identity drift (anchor_sim_min).

Selecting with metric A and reporting metric A is circular, so the notebook also reports a
*held-out* metric (DINOv2 subject consistency) and exports a blind human-rating sheet.
"""
from __future__ import annotations

import csv
import math
import random
from dataclasses import dataclass, field


@dataclass
class Candidate:
    index: int
    seed: int
    metrics: dict
    meta: dict = field(default_factory=dict)


DEFAULT_HIGHER_BETTER = ("feat_sim_min",)
DEFAULT_LOWER_BETTER = ("flow_cv",)


def motion_gate(cands: list[Candidate], frac: float = 0.5, abs_floor: float = 0.05,
                motion_key: str = "flow_mag_mean") -> list[bool]:
    """Keep candidates whose motion >= frac * (best motion) and >= abs_floor (px/step)."""
    motions = [c.metrics.get(motion_key, 0.0) for c in cands]
    best = max(motions) if motions else 0.0
    thresh = max(abs_floor, frac * best)
    keep = [m >= thresh for m in motions]
    if not any(keep):           # everything frozen: fall back to the most-moving candidate
        keep = [m == best for m in motions]
    return keep


def _avg_ranks(values: list[float], higher_better: bool) -> list[float]:
    """Rank 1 = best; ties share the average rank. Larger rank-score is better (returned)."""
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i], reverse=higher_better)
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        r = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = r
        i = j + 1
    return [n - r + 1 for r in ranks]      # best -> n


def score_candidates(cands: list[Candidate], *, higher_better=DEFAULT_HIGHER_BETTER,
                     lower_better=DEFAULT_LOWER_BETTER, gate_frac: float = 0.5,
                     abs_floor: float = 0.05) -> list[float]:
    """Mean rank-score over the metrics among gated survivors; gated-out candidates get -inf."""
    keep = motion_gate(cands, frac=gate_frac, abs_floor=abs_floor)
    idx = [i for i, k in enumerate(keep) if k]
    scores = [-math.inf] * len(cands)
    if len(idx) == 1:
        scores[idx[0]] = 0.0
        return scores
    per_metric = []
    for key in higher_better:
        per_metric.append(_avg_ranks([cands[i].metrics.get(key, 0.0) for i in idx], True))
    for key in lower_better:
        per_metric.append(_avg_ranks([cands[i].metrics.get(key, 0.0) for i in idx], False))
    for pos, i in enumerate(idx):
        scores[i] = sum(m[pos] for m in per_metric) / len(per_metric)
    return scores


def select_best(cands: list[Candidate], **kw) -> tuple[int, list[float]]:
    """Returns (position of the winner in `cands`, all scores)."""
    scores = score_candidates(cands, **kw)
    best = max(range(len(cands)), key=lambda i: (scores[i], -i))
    return best, scores


def summarize_selection(cands: list[Candidate], chosen: int, metric: str) -> dict:
    """Selected vs mean vs random-expected vs worst for one metric (higher/lower unspecified)."""
    vals = [c.metrics.get(metric, float("nan")) for c in cands]
    return {"metric": metric, "selected": vals[chosen], "mean_of_candidates": sum(vals) / len(vals),
            "min": min(vals), "max": max(vals)}


def write_blind_rating_sheet(path, pairs: list[tuple[str, str]], seed: int = 0) -> list[dict]:
    """pairs = [(path_selected, path_baseline), ...]. Randomises A/B order; writes a CSV with an
    empty `preferred` column (A/B/tie) plus a separate key file revealing the assignment, so a
    human can rate without knowing which clip the verifier picked."""
    rng = random.Random(seed)
    rows, key = [], []
    for n, (sel, base) in enumerate(pairs):
        swap = rng.random() < 0.5
        a, b = (base, sel) if swap else (sel, base)
        rows.append({"pair": n, "clip_A": a, "clip_B": b, "preferred": "", "notes": ""})
        key.append({"pair": n, "A_is": "baseline" if swap else "selected"})
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["pair", "clip_A", "clip_B", "preferred", "notes"])
        w.writeheader()
        w.writerows(rows)
    key_path = str(path).replace(".csv", "_KEY.csv")
    with open(key_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["pair", "A_is"])
        w.writeheader()
        w.writerows(key)
    return key
