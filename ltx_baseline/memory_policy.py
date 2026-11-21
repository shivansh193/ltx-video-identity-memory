"""Memory POLICIES for chained image-to-video: what to remember, how strongly, and when to adapt.

Pure python / numpy (no torch, no diffusers): the generator, the embedder and the metrics are
injected, so every policy is unit-testable with fakes and the same code drives the notebook.

Three ideas, all training-free:

1. KeyframeBank -- a port of the HippoVoice memory model (decay.py / scorer.py) to video keyframes.
   Kept from HippoVoice: Ebbinghaus decay whose rate is divided by a salience weight (important
   memories fade more slowly, not just start higher), a recall boost per retrieval, forget and
   compress thresholds, and "consolidation preserves age". Changed for video:
     * "emotional intensity" becomes IDENTITY informativeness (similarity to the original image);
     * compression merges near-duplicate keyframes instead of summarising text;
     * NEW -- benefit-gated reinforcement: HippoVoice boosts a memory every time it is retrieved,
       which rewards popularity. Here a retrieved keyframe is reinforced only if the segment made
       with it did not lose identity, and is penalised if it did (feedback from the generation
       itself, which a text memory does not have).
     * strength IS salience: the noise-level `strength` of the memory token is a monotone function
       of the entry's current salience (D2 done the hippocampal way).
   Honest caveat carried over from HippoVoice's own README: a keep-everything baseline can win on
   small benchmarks, so `keepall` is run as the control, not omitted.

2. MemoryController -- a drift-triggered PI controller on memory strength. The first segment (no
   accumulated drift) sets the identity level to hold; strength rises when later segments fall
   below it, relaxes when they do not (memory only when needed), and backs off when motion
   collapses (the failure the first real run exposed).

3. run_policy_chain -- one loop for every policy, so policies differ ONLY in the items they ask the
   generator to condition on.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

ROLE_MULTIPLIER = {"anchor": 1.8, "keyframe": 1.0}          # HippoVoice: EMOTION_MULTIPLIERS
RECALL_BOOST = 0.3                                          # HippoVoice: +0.3 per recall
FORGET_THRESHOLD, COMPRESS_THRESHOLD = 0.08, 0.25           # HippoVoice constants


def cosine(a: np.ndarray, b: np.ndarray, eps: float = 1e-9) -> float:
    a, b = np.asarray(a, dtype=float).ravel(), np.asarray(b, dtype=float).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + eps))


@dataclass
class BankEntry:
    uid: int
    image: Any
    embedding: np.ndarray
    turn_created: int
    base_weight: float
    identity: float                  # in [0, 1]: similarity to the original image
    role: str = "keyframe"
    protected: bool = False          # the original image is never forgotten
    recall_count: int = 0
    benefit: float = 0.0             # EMA of the identity change seen when this entry was used


def salience(entry: BankEntry, now: int, decay_lambda: float) -> float:
    """HippoVoice's compute_salience with identity in place of emotion intensity:
    base x salience_weight x recall_boost x exp(-(lambda / salience_weight) * age)."""
    weight = ROLE_MULTIPLIER.get(entry.role, 1.0) * (1.0 + entry.identity)
    lam_eff = decay_lambda / weight
    age = max(0, now - entry.turn_created)
    return entry.base_weight * weight * (1.0 + RECALL_BOOST * entry.recall_count) * math.exp(-lam_eff * age)


def strength_from_salience(sal: float, s_min: float = 0.3, s_max: float = 1.0, sal_ref: float = 3.0) -> float:
    """Monotone map salience -> memory-token strength, saturating at sal_ref."""
    return float(s_min + (s_max - s_min) * min(1.0, max(0.0, sal) / sal_ref))


class KeyframeBank:
    def __init__(self, capacity: int = 6, decay_lambda: float = 0.5, forget_threshold: float = FORGET_THRESHOLD,
                 dup_threshold: float = 0.97, penalty: float = 0.8, benefit_tol: float = 0.01):
        self.capacity, self.decay_lambda = capacity, decay_lambda
        self.forget_threshold, self.dup_threshold = forget_threshold, dup_threshold
        self.penalty, self.benefit_tol = penalty, benefit_tol
        self.entries: list[BankEntry] = []
        self._uid = 0
        self.log: list[dict] = []

    # -- writing ---------------------------------------------------------------------------
    def candidate_weight(self, identity: float, sharp_rel: float, embedding: np.ndarray) -> float:
        """Encoding-time importance: informative about identity, sharp, and not a duplicate."""
        novelty = 1.0 - max((cosine(embedding, e.embedding) for e in self.entries), default=0.0)
        return float(0.4 * identity + 0.3 * sharp_rel + 0.3 * max(0.0, novelty))

    def add(self, image, embedding, now: int, identity: float, sharp_rel: float = 1.0, role: str = "keyframe",
            protected: bool = False) -> BankEntry:
        w = 1.0 if protected else self.candidate_weight(identity, sharp_rel, embedding) * 2.0   # x2: centre on ~1
        e = BankEntry(self._uid, image, np.asarray(embedding, dtype=float), now, w, float(np.clip(identity, 0, 1)),
                      role=role, protected=protected)
        self._uid += 1
        self.entries.append(e)
        return e

    # -- reading ---------------------------------------------------------------------------
    def sal(self, e: BankEntry, now: int) -> float:
        return salience(e, now, self.decay_lambda)

    def retrieve(self, now: int, query: np.ndarray | None, k: int, relevance_weight: float = 0.3,
                 diversity: float = 0.5, exclude_roles: tuple[str, ...] = ()) -> list[BankEntry]:
        """Top-k by salience x (1 - rw + rw * relevance), with an MMR-style penalty so the k picks differ."""
        pool = [e for e in self.entries if e.role not in exclude_roles]
        chosen: list[BankEntry] = []
        while pool and len(chosen) < k:
            def score(e):
                rel = 1.0 if query is None else max(0.0, cosine(query, e.embedding))
                s = self.sal(e, now) * (1.0 - relevance_weight + relevance_weight * rel)
                if chosen:
                    s *= 1.0 - diversity * max(cosine(e.embedding, c.embedding) for c in chosen)
                return s
            best = max(pool, key=score)
            chosen.append(best)
            pool.remove(best)
        return chosen

    # -- feedback --------------------------------------------------------------------------
    def reinforce(self, used: list[BankEntry], identity_change: float) -> None:
        """Benefit-gated reinforcement (the change from HippoVoice). identity_change = identity of the
        segment made with these entries minus the previous segment's."""
        for e in used:
            e.benefit = 0.5 * e.benefit + 0.5 * identity_change
            if identity_change >= -self.benefit_tol:
                e.recall_count += 1
            else:
                e.base_weight *= self.penalty
            self.log.append({"uid": e.uid, "change": round(float(identity_change), 4), "recall": e.recall_count})

    def forget_cycle(self, now: int) -> dict:
        """Forget the faded, merge near-duplicates (keep the more salient, carry its recall count, and
        preserve the older age), enforce capacity. The protected original is never removed."""
        out = {"forgotten": 0, "merged": 0, "evicted": 0}
        keep = []
        for e in self.entries:
            if not e.protected and self.sal(e, now) < self.forget_threshold:
                out["forgotten"] += 1
            else:
                keep.append(e)
        merged: list[BankEntry] = []
        for e in sorted(keep, key=lambda x: -self.sal(x, now)):
            twin = next((m for m in merged if not (m.protected and e.protected)
                         and cosine(m.embedding, e.embedding) > self.dup_threshold), None)
            if twin is None:
                merged.append(e)
                continue
            if e.protected and not twin.protected:      # the original image must survive any merge
                twin, e = e, twin
                merged[merged.index(e)] = twin
            twin.recall_count += e.recall_count
            twin.turn_created = min(twin.turn_created, e.turn_created)
            out["merged"] += 1
        while len(merged) > self.capacity:
            victim = min((m for m in merged if not m.protected), key=lambda m: self.sal(m, now), default=None)
            if victim is None:
                break
            merged.remove(victim)
            out["evicted"] += 1
        self.entries = merged
        return out


@dataclass
class MemoryController:
    """Drift-triggered PI control of memory strength (see module docstring)."""
    s0: float = 0.5
    s_min: float = 0.2
    s_max: float = 1.0
    kp: float = 1.5
    ki: float = 0.5
    tol: float = 0.02
    motion_floor: float = 0.7
    backoff: float = 0.25
    ref: float | None = None
    integral: float = 0.0
    s: float = field(init=False)

    def __post_init__(self):
        self.s = self.s0

    def update(self, sim: float, motion_ratio: float | None = None) -> float:
        if self.ref is None:                      # first segment: the identity level to hold
            self.ref = sim
            return self.s
        if motion_ratio is not None and motion_ratio < self.motion_floor:
            # memory is freezing the clip: let go, whatever identity says (a frozen clip scores well on
            # identity, a collapsed one scores badly -- neither is a reason to push harder). The integral
            # is not advanced, so there is no wind-up while frozen.
            self.s = float(np.clip(self.s - self.backoff, self.s_min, self.s_max))
            return self.s
        err = (self.ref - self.tol) - sim         # > 0 when identity fell below the target
        self.integral = float(np.clip(self.integral + err, -1.0, 1.0))
        self.s = float(np.clip(self.s + self.kp * err + self.ki * self.integral, self.s_min, self.s_max))
        return self.s


# ----------------------------------------------------------------------------------------------
# one chain loop for every policy
# ----------------------------------------------------------------------------------------------
@dataclass
class ChainVariant:
    kind: str                                   # naive | anchor_fixed | anchor_prev | controller | hippo | keepall
    s: float = 0.5                              # base strength for the fixed kinds
    positions: tuple[str, ...] = ("early", "past")
    k: int = 1                                  # non-anchor memory items (hippo / keepall)
    tau: float = 1.5                            # decay for anchor_prev
    name: str = ""

    def label(self) -> str:
        return self.name or self.kind


def run_policy_chain(variant: ChainVariant, *, gen_fn: Callable, embed_fn: Callable, sim_fn: Callable,
                     motion_fn: Callable, anchor, n_segments: int, seed: int = 0,
                     sharp_fn: Callable | None = None, bank_kwargs: dict | None = None,
                     controller: MemoryController | None = None) -> dict:
    """gen_fn(handoff, items, seed, segment) -> frames, where items = [(image, position_name, strength)].
    sim_fn(frames, anchor) -> late identity similarity in [0, 1]; motion_fn(frames) -> mean flow.
    Returns {'segments': [frames...], 'records': [...], 'bank': summary}."""
    sharp_fn = sharp_fn or (lambda im: 1.0)
    pos = list(variant.positions)
    anchor_emb = np.asarray(embed_fn(anchor), dtype=float)
    bank = KeyframeBank(**(bank_kwargs or {})) if variant.kind in ("hippo", "keepall") else None
    if bank is not None:
        bank.add(anchor, anchor_emb, 0, identity=1.0, role="anchor", protected=True)
    ctrl = controller or (MemoryController(s0=variant.s) if variant.kind == "controller" else None)

    handoff, prev_frame = anchor, None
    segments, records = [], []
    prev_sim, motion_ref, recent_kf = None, None, []
    for s in range(n_segments):
        used: list[BankEntry] = []
        items: list[tuple[Any, str, float]] = []
        kind = variant.kind
        if kind == "anchor_fixed":
            items = [(anchor, pos[0], variant.s)]
        elif kind == "anchor_prev":
            items = [(anchor, pos[0], variant.s)]
            if prev_frame is not None:
                items.append((prev_frame, pos[1 % len(pos)], variant.s * math.exp(-1.0 / variant.tau)))
        elif kind == "controller":
            items = [(anchor, pos[0], ctrl.s)]
        elif kind == "hippo":
            q = np.asarray(embed_fn(handoff), dtype=float)
            a = next(e for e in bank.entries if e.role == "anchor")
            items = [(a.image, pos[0], strength_from_salience(bank.sal(a, s), s_min=0.5))]
            used = bank.retrieve(s, q, variant.k, exclude_roles=("anchor",))
            for j, e in enumerate(used):
                items.append((e.image, pos[(1 + j) % len(pos)], strength_from_salience(bank.sal(e, s))))
        elif kind == "keepall":
            items = [(anchor, pos[0], variant.s)]
            for j, im in enumerate(recent_kf[-variant.k:]):
                items.append((im, pos[(1 + j) % len(pos)], variant.s))
        elif kind != "naive":
            raise ValueError(f"unknown policy {kind!r}")

        frames = gen_fn(handoff, items, seed + s, s)
        sim, mot = float(sim_fn(frames, anchor)), float(motion_fn(frames))
        if motion_ref is None:
            motion_ref = max(mot, 1e-9)
        rec = {"segment": s, "sim": sim, "motion": mot, "motion_ratio": mot / motion_ref,
               "items": [(p, round(st, 3)) for _, p, st in items]}

        if ctrl is not None:
            rec["next_strength"] = ctrl.update(sim, rec["motion_ratio"])
        if bank is not None:
            if used and prev_sim is not None:
                bank.reinforce(used, sim - prev_sim)
            mid = frames[len(frames) // 2]
            cands = [mid, frames[-1]]
            sharps = [float(sharp_fn(c)) for c in cands]
            top = max(max(sharps), 1e-9)
            for c, sh in zip(cands, sharps):
                emb = np.asarray(embed_fn(c), dtype=float)
                ident = max(0.0, cosine(emb, anchor_emb))
                bank.add(c, emb, s + 1, identity=ident, sharp_rel=sh / top)
            rec["bank"] = bank.forget_cycle(s + 1) | {"size": len(bank.entries)}
        recent_kf = (recent_kf + [frames[len(frames) // 2]])[-4:]
        prev_frame, prev_sim = frames[len(frames) // 2], sim
        handoff = frames[-1]
        segments.append(frames)
        records.append(rec)
    summary = None if bank is None else [{"uid": e.uid, "role": e.role, "recall": e.recall_count,
                                          "identity": round(e.identity, 3), "age": n_segments - e.turn_created}
                                         for e in bank.entries]
    return {"segments": segments, "records": records, "bank": summary}
