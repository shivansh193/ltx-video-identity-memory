# --- Configuration -------------------------------------------------------------------
from pathlib import Path
import torch

SMOKE_TEST = bool(globals().get("SMOKE_TEST", False))     # True: tiny random CPU pipeline, whole notebook in minutes
QUICK = bool(globals().get("QUICK", False))               # True: ~half-size real run
SEED = 42
ACTIVE_MODEL = globals().get("ACTIVE_MODEL", "2b_distilled")

REPO_LTX1 = "Lightricks/LTX-Video"
MODEL_CONFIGS = {   # LTX-Video only: the condition pipeline / memory primitives studied here are LTX-Video's
    "2b_distilled": dict(family="ltx1", label="ltxv-2b-0.9.8-distilled", repo=REPO_LTX1,
                         checkpoint="ltxv-2b-0.9.8-distilled.safetensors", expected_params_b=1.9,
                         dtype="float16", steps=8, guidance=1.0, hw=(320, 512)),
    "13b_distilled": dict(family="ltx1", label="ltxv-13b-0.9.8-distilled", repo=REPO_LTX1,
                          checkpoint="ltxv-13b-0.9.8-distilled.safetensors", expected_params_b=13.0,
                          dtype="float16", steps=8, guidance=1.0, hw=(320, 512)),
}
MODEL_CFG = MODEL_CONFIGS[ACTIVE_MODEL]
FAMILY = MODEL_CFG["family"]
DTYPE = getattr(torch, MODEL_CFG["dtype"])
NUM_STEPS, GUIDANCE = MODEL_CFG["steps"], MODEL_CFG["guidance"]
BASE_H, BASE_W = MODEL_CFG["hw"]
FPS = 24

# ---- study knobs ----
IMAGE_NAMES = ["astronaut", "highway", "penguin"]
N_PROBE_IMAGES, N_CHAIN_IMAGES = 2, 1
PROBE_SECONDS = 2.0                 # one probe segment
PLACEMENT_OFFSET = 12               # frames: 'past' = -12, 'future' = N+12
GRID_STRENGTHS = [0.5, 1.0]
REFINE_STRENGTHS = [0.2, 0.35, 0.5, 0.7, 0.85, 1.0]    # D2: finer sweep at the best placement
COND_NOISE_SWEEP = [0.0, 0.15, 0.3]                    # 0.15 = LTXConditionPipeline default (the anti-copy baseline)
DEFAULT_COND_NOISE = 0.15
GUIDANCE_WEIGHTS = [2.0, 4.0]       # D3: memory-guidance weights (1.0 = off)
GUIDED_TOPK = 2
CHAIN_SEGMENTS, CHAIN_SEG_SECONDS = 4, 3.0
PI_FACTORS = [1.0, 1.5]             # D6: time-axis compression for single-pass long clips (1.0 = native)
DRIFT_LEVEL = "medium"
MOTION_FLOOR = 0.7
RUN = {"probe": True, "guidance": True, "chain": True, "single_pass": True}

if QUICK:
    N_PROBE_IMAGES, GRID_STRENGTHS, REFINE_STRENGTHS = 1, [1.0], [0.5, 1.0]
    GUIDANCE_WEIGHTS, GUIDED_TOPK, CHAIN_SEGMENTS = [2.0], 1, 3

if SMOKE_TEST:
    ACTIVE_MODEL, MODEL_CFG, FAMILY, DTYPE = "smoke_tiny", dict(label="tiny-random", family="ltx1", expected_params_b=0.0), "ltx1", torch.float32
    NUM_STEPS, GUIDANCE, BASE_H, BASE_W, FPS = 3, 1.0, 64, 64, 8
    N_PROBE_IMAGES, N_CHAIN_IMAGES = 1, 1
    GRID_STRENGTHS, REFINE_STRENGTHS, COND_NOISE_SWEEP = [1.0], [0.5, 1.0], [0.0, 0.15]
    GUIDANCE_WEIGHTS, GUIDED_TOPK, CHAIN_SEGMENTS, CHAIN_SEG_SECONDS, PI_FACTORS = [2.0], 1, 2, 2.0, [1.0, 2.0]

OUT_DIR = Path("memory_outputs_smoke" if SMOKE_TEST else "memory_outputs")
OUT_DIR.mkdir(exist_ok=True)

from ltx_baseline.metrics import snap_dim, snap_frames
def frames_for(seconds):
    return snap_frames(seconds, fps=FPS)

print(f"model={ACTIVE_MODEL}  steps={NUM_STEPS} cfg={GUIDANCE}  {BASE_W}x{BASE_H}@{FPS}fps  smoke={SMOKE_TEST} quick={QUICK}")
print(f"probe segment: {frames_for(PROBE_SECONDS)} frames | chain: {CHAIN_SEGMENTS} x {frames_for(CHAIN_SEG_SECONDS)} frames "
      f"= {frames_for(CHAIN_SEG_SECONDS) + (CHAIN_SEGMENTS - 1) * (frames_for(CHAIN_SEG_SECONDS) - 1)} total")
