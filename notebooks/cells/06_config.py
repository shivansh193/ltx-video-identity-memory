# --- 2a. Configuration -----------------------------------------------------------
# Everything an experiment can vary lives here.
from pathlib import Path
import torch

# True -> run the WHOLE notebook on a tiny random CPU pipeline in minutes (validates env + cells).
SMOKE_TEST = bool(globals().get("SMOKE_TEST", False))

SEED  = 42
SEEDS = [42, 123, 7]

# One line picks the model. Defaults to the validated Kaggle-T4 path.
ACTIVE_MODEL = globals().get("ACTIVE_MODEL", "2b_distilled")

REPO_LTX1 = "Lightricks/LTX-Video"
MODEL_CONFIGS = {
    # --- LTX-Video (T5, LTXImageToVideoPipeline); weights verified on the Hub, 2B run on a T4 ---
    "2b_distilled": dict(
        family="ltx1", label="ltxv-2b-0.9.8-distilled", repo=REPO_LTX1,
        checkpoint="ltxv-2b-0.9.8-distilled.safetensors", expected_params_b=1.9,
        dtype="float16", steps=8, guidance=1.0, hw=(320, 512),
        note="validated on Kaggle T4 (runs 1-2)"),
    "13b_distilled": dict(
        family="ltx1", label="ltxv-13b-0.9.8-distilled", repo=REPO_LTX1,
        checkpoint="ltxv-13b-0.9.8-distilled.safetensors", expected_params_b=13.0,
        dtype="float16", steps=8, guidance=1.0, hw=(320, 512),
        note="load path verified offline (key mapping); needs ~A100 40GB+; NOT run"),
    "13b_dev": dict(
        family="ltx1", label="ltxv-13b-0.9.8-dev", repo=REPO_LTX1,
        checkpoint="ltxv-13b-0.9.8-dev.safetensors", expected_params_b=13.0,
        dtype="float16", steps=40, guidance=3.0, hw=(320, 512),
        note="NON-distilled: needs many steps + CFG (40 / 3.0 is our guess, tune it); needs ~A100 40GB+; NOT run"),
    # --- LTX-2 19B (Gemma 3 text encoder, audio+video, bf16). College-GPU path; NOT run on weights ---
    "ltx2_19b_distilled": dict(
        family="ltx2", label="ltx-2-19b-distilled", repo="rootonchair/LTX-2-19b-distilled",
        expected_params_b=19.0, dtype="bfloat16", steps=8, guidance=1.0, hw=(512, 768),
        ltx2_distilled=True, offload="sequential",
        note="diffusers docs' distilled example repo (community-hosted); sigmas=DISTILLED_SIGMA_VALUES"),
    "ltx2_19b_dev": dict(
        family="ltx2", label="ltx-2-19b-dev", repo="Lightricks/LTX-2",
        expected_params_b=19.0, dtype="bfloat16", steps=30, guidance=3.0, hw=(512, 768),
        ltx2_distilled=False, offload="sequential",
        note="official repo, diffusers format; docs' recommended 30 steps / CFG 3.0"),
}
MODEL_CFG = MODEL_CONFIGS[ACTIVE_MODEL]
FAMILY = MODEL_CFG["family"]
DTYPE = getattr(torch, MODEL_CFG["dtype"])
NUM_STEPS, GUIDANCE = MODEL_CFG["steps"], MODEL_CFG["guidance"]
BASE_H, BASE_W = MODEL_CFG["hw"]
FPS = 24

# Experiment 3 compares ACTIVE_MODEL with its pair (needs both to fit one session -> big GPU only)
COMPARISON_PAIR = {"2b_distilled": "13b_distilled", "13b_distilled": "2b_distilled",
                   "13b_dev": "2b_distilled", "ltx2_19b_distilled": "2b_distilled",
                   "ltx2_19b_dev": "ltx2_19b_distilled"}

RUN_EXPERIMENTS = {
    "exp1_prompt_sweep": True, "exp2_duration": True,
    "exp3_distilled_vs_full": False,      # loads a second multi-GB model: big GPU only
    "exp4_prompt_expansion": True, "exp5_motion_recovery": True, "exp6_variance_guidance": True,
    "exp7_best_of_n": True, "exp8_chaining": True,
}
# The training-free interventions hook LTX-Video internals; they are skipped (with a message) on LTX-2.
INTERVENTIONS_AVAILABLE = FAMILY == "ltx1"

# --- intervention hyper-parameters (untuned guesses: Exp5/6 are the sweeps that tune them) ---
LPC_SCHEDULE = dict(sigma0=12.0, frac=0.4)    # blur radius at step 0 (px @ generation res); anneal over 40 % of steps
TVG_LAMBDAS = [0.0, 0.02, 0.05]               # guidance strength; 0.0 = unguided control
TVG_STEPS = 3                                 # guide only the first K denoising steps
BEST_OF_N = 4
CHAIN_SEGMENTS, CHAIN_SEGMENT_SECONDS, CHAIN_CANDIDATES = 3, 2.0, 2
EXP5_SEEDS = SEEDS[:2]
DURATIONS = [("short_3s", 3.0), ("long_8s", 8.0)]

if SMOKE_TEST:
    ACTIVE_MODEL, MODEL_CFG, FAMILY, DTYPE = "smoke_tiny", dict(label="tiny-random", family="ltx1", expected_params_b=0.0), "ltx1", torch.float32
    NUM_STEPS, GUIDANCE, BASE_H, BASE_W, FPS = 3, 1.0, 64, 64, 8
    SEEDS, EXP5_SEEDS = [1, 2], [1]
    TVG_LAMBDAS, BEST_OF_N, CHAIN_SEGMENTS, CHAIN_CANDIDATES = [0.0, 0.05], 2, 2, 2
    RUN_EXPERIMENTS["exp3_distilled_vs_full"] = False
    INTERVENTIONS_AVAILABLE = True

OUT_DIR = Path("outputs_smoke" if SMOKE_TEST else "outputs")
OUT_DIR.mkdir(exist_ok=True)

from ltx_baseline.metrics import snap_dim, snap_frames
def frames_for(seconds):
    return snap_frames(seconds, fps=FPS)

print(f"ACTIVE_MODEL={ACTIVE_MODEL!r}  family={FAMILY}  dtype={DTYPE}  steps={NUM_STEPS}  cfg={GUIDANCE}")
print(f"resolution {BASE_W}x{BASE_H} @ {FPS} fps | frames: " + str({s: frames_for(s) for s in (2, 3, 8)}))
print("note:", MODEL_CFG.get("note", "SMOKE_TEST (tiny random weights, CPU)"))
