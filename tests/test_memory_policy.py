"""Policy layer: pure python, tested with fakes. The point is to pin the behaviour that makes each
policy what it claims to be (decay, benefit-gated reinforcement, forgetting, controller response),
independent of any video model."""
import math

import numpy as np
import pytest

from ltx_baseline.memory_policy import (ChainVariant, KeyframeBank, MemoryController, cosine, run_policy_chain,
                                        salience, strength_from_salience)


def unit(*v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def make_bank(**kw):
    return KeyframeBank(**kw)


# ------------------------------------------------------------------ salience (ported from HippoVoice)
def test_salience_decays_with_age_and_important_memories_decay_slower():
    b = make_bank(decay_lambda=0.5)
    weak = b.add("w", unit(1, 0), now=0, identity=0.1)
    strong = b.add("s", unit(0, 1), now=0, identity=0.9)
    for e in (weak, strong):
        e.base_weight = 1.0                                       # equalise the start, isolate the decay rate
    r_weak = salience(weak, 4, 0.5) / salience(weak, 0, 0.5)
    r_strong = salience(strong, 4, 0.5) / salience(strong, 0, 0.5)
    assert 0 < r_weak < r_strong < 1                              # same age, the informative one retains more


def test_recall_boost_and_role_multiplier():
    b = make_bank()
    e = b.add("x", unit(1, 0), 0, identity=0.5)
    s0 = salience(e, 2, 0.5)
    e.recall_count = 2
    assert salience(e, 2, 0.5) == pytest.approx(s0 * 1.6)
    a = b.add("a", unit(0, 1), 0, identity=0.5, role="anchor", protected=True)
    k = b.add("k", unit(1, 1), 0, identity=0.5, role="keyframe")
    a.base_weight = k.base_weight = 1.0
    assert salience(a, 0, 0.5) > salience(k, 0, 0.5)


def test_strength_from_salience_is_monotone_and_bounded():
    xs = [strength_from_salience(s) for s in (-1, 0, 0.5, 1, 2, 10)]
    assert xs == sorted(xs) and xs[0] == xs[1] == 0.3 and xs[-1] == 1.0


# ------------------------------------------------------------------ retrieval
def test_retrieval_prefers_salient_relevant_and_diverse():
    b = make_bank(decay_lambda=0.0)
    e1 = b.add("a", unit(1, 0, 0), 0, identity=0.9)
    e2 = b.add("dup", unit(1, 0.01, 0), 0, identity=0.9)         # near-duplicate of e1
    e3 = b.add("other", unit(0, 1, 0), 0, identity=0.9)
    for e in (e1, e2, e3):
        e.base_weight = 1.0
    picks = b.retrieve(now=0, query=unit(1, 0, 0), k=2, relevance_weight=0.0, diversity=0.9)
    assert {p.image for p in picks} != {"a", "dup"}               # diversity keeps the duplicate out
    assert picks[0].image in ("a", "dup")


def test_retrieval_can_exclude_the_anchor():
    b = make_bank()
    b.add("anchor", unit(1, 0), 0, identity=1.0, role="anchor", protected=True)
    b.add("kf", unit(0, 1), 0, identity=0.5)
    assert [e.image for e in b.retrieve(0, None, 5, exclude_roles=("anchor",))] == ["kf"]


# ------------------------------------------------------------------ benefit-gated reinforcement (our change)
def test_reinforcement_is_gated_by_benefit_not_by_use():
    b = make_bank(penalty=0.5)
    good = b.add("g", unit(1, 0), 0, identity=0.5)
    bad = b.add("b", unit(0, 1), 0, identity=0.5)
    w_bad = bad.base_weight
    b.reinforce([good], identity_change=+0.05)
    b.reinforce([bad], identity_change=-0.10)
    assert good.recall_count == 1 and good.benefit > 0
    assert bad.recall_count == 0 and bad.base_weight == pytest.approx(w_bad * 0.5) and bad.benefit < 0
    b.reinforce([good], identity_change=-0.005)                   # within tolerance: still counts as useful
    assert good.recall_count == 2


# ------------------------------------------------------------------ forgetting / consolidation
def test_forgetting_removes_the_faded_but_never_the_protected_anchor():
    b = make_bank(decay_lambda=2.0, forget_threshold=0.5)
    b.add("anchor", unit(1, 0), 0, identity=1.0, role="anchor", protected=True)
    faded = b.add("old", unit(0, 1), 0, identity=0.0)
    faded.base_weight = 0.2
    out = b.forget_cycle(now=10)
    assert out["forgotten"] == 1 and [e.image for e in b.entries] == ["anchor"]


def test_duplicates_merge_keeping_the_more_salient_and_preserving_age():
    b = make_bank(dup_threshold=0.95)
    keep = b.add("keep", unit(1, 0), 3, identity=0.9)
    dup = b.add("dup", unit(1, 0.001), 1, identity=0.9)
    keep.base_weight, dup.base_weight = 2.0, 1.0
    dup.recall_count = 2
    out = b.forget_cycle(now=3)
    assert out["merged"] == 1 and [e.image for e in b.entries] == ["keep"]
    assert b.entries[0].turn_created == 1 and b.entries[0].recall_count == 2        # consolidation preserves age


def test_a_near_duplicate_never_swallows_the_protected_original():
    b = make_bank(dup_threshold=0.95)
    a = b.add("anchor", unit(1, 0), 0, identity=1.0, role="anchor", protected=True)
    a.base_weight = 0.1                                           # make the duplicate MORE salient than the anchor
    k = b.add("kf", unit(1, 0.001), 0, identity=1.0)
    k.base_weight, k.recall_count = 5.0, 3
    b.forget_cycle(now=0)
    assert [e.image for e in b.entries] == ["anchor"] and b.entries[0].protected
    assert b.entries[0].recall_count == 3                         # it inherits the duplicate's history


def test_capacity_evicts_the_least_salient_unprotected():
    b = make_bank(capacity=2, decay_lambda=0.0)
    b.add("anchor", unit(1, 0, 0), 0, identity=1.0, role="anchor", protected=True)
    for i, w in enumerate((1.5, 0.5, 1.0)):
        e = b.add(f"k{i}", unit(0, math.cos(i + 1), math.sin(i + 1)), 0, identity=0.5)
        e.base_weight = w
    b.forget_cycle(0)
    assert len(b.entries) == 2 and {e.image for e in b.entries} == {"anchor", "k0"}


# ------------------------------------------------------------------ controller
def test_controller_raises_strength_when_identity_falls_and_relaxes_when_it_holds():
    c = MemoryController(s0=0.5)
    assert c.update(sim=0.80) == 0.5 and c.ref == 0.80          # first segment sets the target
    s_drop = c.update(sim=0.60)
    assert s_drop > 0.5                                          # identity fell -> more memory
    c2 = MemoryController(s0=0.8)
    c2.update(0.80)
    assert c2.update(sim=0.90) < 0.8                             # better than needed -> less memory


def test_controller_backs_off_when_motion_collapses_and_stays_in_bounds():
    c = MemoryController(s0=0.9, motion_floor=0.7, backoff=0.4)
    c.update(0.8)
    frozen = c.update(sim=0.5, motion_ratio=0.2)                 # identity low AND motion dead
    assert frozen == pytest.approx(0.5) and c.integral == 0.0    # backs off, no integral wind-up
    normal = MemoryController(s0=0.9)
    normal.update(0.8)
    assert normal.update(sim=0.5, motion_ratio=1.0) > frozen     # same identity error, healthy motion: pushes harder
    for _ in range(20):
        c.update(0.0, 1.0)
    assert c.s_min <= c.s <= c.s_max


# ------------------------------------------------------------------ chain runner with fakes
class FakeWorld:
    """Frames are small vectors; identity decays each segment unless a memory item pulls it back."""

    def __init__(self):
        self.calls = []

    def gen(self, handoff, items, seed, segment):
        self.calls.append((segment, [(p, round(s, 3)) for _, p, s in items]))
        h = np.array(handoff, dtype=float)
        return [h] * 5 + [h * (0.9 if not items else 0.97)]

    @staticmethod
    def embed(x):
        return np.asarray(x, dtype=float)

    @staticmethod
    def sim(frames, anchor):
        return float(np.clip(cosine(frames[-1], anchor), 0, 1))

    @staticmethod
    def motion(frames):
        return 1.0


def _run(kind, n=4, **kw):
    w = FakeWorld()
    anchor = unit(1, 0.2, 0.0)
    out = run_policy_chain(ChainVariant(kind, **kw), gen_fn=w.gen, embed_fn=w.embed, sim_fn=w.sim, motion_fn=w.motion,
                           anchor=anchor, n_segments=n)
    return w, out


def test_every_policy_runs_and_differs_only_in_items():
    items_by_kind = {}
    for kind in ("naive", "anchor_fixed", "anchor_prev", "controller", "hippo", "keepall"):
        w, out = _run(kind)
        assert len(out["segments"]) == 4 and len(out["records"]) == 4
        items_by_kind[kind] = [c[1] for c in w.calls]
    assert all(it == [] for it in items_by_kind["naive"])
    assert all(len(it) == 1 for it in items_by_kind["anchor_fixed"])
    assert [len(it) for it in items_by_kind["anchor_prev"]] == [1, 2, 2, 2]       # prev frame exists from segment 1
    assert [len(it) for it in items_by_kind["keepall"]] == [1, 2, 2, 2]


def test_hippo_bank_grows_then_forgets_and_keeps_the_anchor():
    w, out = _run("hippo", n=6, k=1)
    assert out["bank"] is not None and any(e["role"] == "anchor" for e in out["bank"])
    assert all("bank" in r for r in out["records"])
    assert max(r["bank"]["size"] for r in out["records"]) <= 6                     # capacity respected


def test_controller_variant_changes_strength_over_segments():
    w, out = _run("controller", n=5)
    strengths = [it[0][1] for _, it in w.calls]
    assert len(set(strengths)) > 1                                                  # it actually adapts


def test_unknown_policy_is_rejected():
    with pytest.raises(ValueError):
        _run("nope")
