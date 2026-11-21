# --- Research knobs (extends the memory-study config above) ----------------------------------------
# RUN_PARTS can be injected before this cell (scripts/kaggle_push.py does that) to run one part per session.
RUN_PARTS = set(globals().get("RUN_PARTS", {"release", "split", "noise", "chains"}))
SEEDS_RESEARCH = [42, 123] if not (QUICK or SMOKE_TEST) else [42]
N_UNIT_IMAGES = len(IMAGE_NAMES)            # units = images x seeds; >= 3 units are needed before any hypothesis can be SUPPORTED
N_CHAIN_UNIT_IMAGES = 2

# R1 release schedule: (placement, strength) x windows of denoising steps in which memory is visible
RELEASE_PLACEMENTS = [("early", 1.0), ("past", 1.0), ("future", 1.0)]
RELEASE_WINDOWS = [(0.0, 0.25), (0.0, 0.5), (0.0, 0.75), (0.5, 1.0)]       # + the full window (0, 1) as the control

# R2 two-knob guidance
SPLIT_FROZEN_BASES = [("future", 1.0), ("end", 1.0)]                       # the placements that froze the clip in run 1
SPLIT_DAMP = [(1.0, 0.5), (1.0, 0.0), (2.0, 0.5), (2.0, 0.0)]              # (w_dc, w_ac) with w_ac < 1
SPLIT_STATIC_BASE = ("early", 0.5)                                         # the placement that kept motion in run 1
SPLIT_BOOST = [(2.0, 1.0), (3.0, 1.0)]                                     # w_ac = 1, w_dc > 1
SPLIT_ISO = [(2.0, 2.0)]                                                   # ordinary memory guidance (hurt in run 1): the control for the split

# R3 memory x conditioning noise
NOISE_LEVELS = [0.0, 0.15, 0.3]
NOISE_MEMORY = [("early", 0.5), ("past", 1.0)]

# R4 chains
CHAIN_POSITIONS = ("early", "past")
CHAIN_KINDS = ["naive", "anchor_fixed", "anchor_prev", "keepall", "controller", "hippo"]
CHAIN_BASE_STRENGTH = 0.5
CHAIN_MODULATED = {                                                         # declared up front, not picked after seeing results
    "anchor_fixed+release50": dict(kind="anchor_fixed", mod=dict(window=(0.0, 0.5))),
    "anchor_fixed+damp": dict(kind="anchor_fixed", mod=dict(w_dc=1.0, w_ac=0.5)),
}

if QUICK:
    RELEASE_PLACEMENTS, RELEASE_WINDOWS = [("early", 1.0), ("future", 1.0)], [(0.0, 0.5)]
    SPLIT_DAMP, SPLIT_BOOST, NOISE_MEMORY = [(1.0, 0.0), (2.0, 0.5)], [(2.0, 1.0)], [("early", 0.5)]
    CHAIN_KINDS, N_CHAIN_UNIT_IMAGES = ["naive", "anchor_fixed", "controller", "hippo"], 1
    CHAIN_MODULATED = {"anchor_fixed+release50": CHAIN_MODULATED["anchor_fixed+release50"]}

if SMOKE_TEST:
    RELEASE_PLACEMENTS, RELEASE_WINDOWS = [("early", 1.0)], [(0.0, 0.5)]
    SPLIT_FROZEN_BASES, SPLIT_DAMP, SPLIT_BOOST, SPLIT_ISO = [("future", 1.0)], [(1.0, 0.0)], [(2.0, 1.0)], [(2.0, 2.0)]
    NOISE_LEVELS, NOISE_MEMORY = [0.0, 0.15], [("early", 0.5)]
    N_UNIT_IMAGES, N_CHAIN_UNIT_IMAGES = 3, 2
    CHAIN_KINDS = ["naive", "anchor_fixed", "controller", "hippo", "keepall", "anchor_prev"]
    CHAIN_MODULATED = {"anchor_fixed+release50": CHAIN_MODULATED["anchor_fixed+release50"],
                       "anchor_fixed+damp": CHAIN_MODULATED["anchor_fixed+damp"]}

SEC_PER_PROBE, SEC_PER_GUIDED, SEC_PER_CHAIN = 25, 32, 105          # estimates for a T4; never timed
print("parts:", sorted(RUN_PARTS), "| seeds:", SEEDS_RESEARCH, "| images:", IMAGE_NAMES[:N_UNIT_IMAGES])
