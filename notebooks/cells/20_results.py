# --- Results: write results.json -----------------------------------------------------------
import platform, sys
from datetime import datetime, timezone


def _ver(name):
    try:
        return __import__(name).__version__
    except Exception:  # noqa: BLE001
        return None


def _json_safe(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


results = {
    "meta": {
        "created_utc": datetime.now(timezone.utc).isoformat(), "smoke_test": SMOKE_TEST,
        "active_model": ACTIVE_MODEL, "requested_model": MODEL_CFG["label"], "family": FAMILY,
        "resolved_source": RESOLVED_SOURCE, "transformer_params_billion": round(N_TX_PARAMS / 1e9, 4) if N_TX_PARAMS else None,
        "identity_ok": IDENTITY_OK, "dtype": str(DTYPE), "gpu": torch.cuda.get_device_name(0) if CUDA else None,
        "seed": SEED, "seeds": SEEDS, "fps": FPS, "steps": NUM_STEPS, "guidance": GUIDANCE,
        "resolution": f"{IMG_W}x{IMG_H}", "run_experiments": RUN_EXPERIMENTS,
        "lpc_schedule": LPC_SCHEDULE, "tvg_lambdas": TVG_LAMBDAS, "tvg_steps": TVG_STEPS,
        "best_of_n": BEST_OF_N, "chain": [CHAIN_SEGMENTS, CHAIN_SEGMENT_SECONDS, CHAIN_CANDIDATES],
        "flow_units": "pixels/step at 256x160", "feature_metric": "resnet18 cosine; held-out: dinov2-small",
        "versions": {"python": sys.version.split()[0], "torch": _ver("torch"), "diffusers": _ver("diffusers"),
                     "transformers": _ver("transformers"), "torchvision": _ver("torchvision")},
    },
    "experiment_1_prompt_quality": exp1_records,
    "experiment_2_temporal_consistency": exp2_records,
    "experiment_3_distilled_vs_full": exp3_records,
    "experiment_4_prompt_expansion": exp4_records,
    "experiment_5_motion_recovery": exp5_records,
    "experiment_6_variance_guidance": exp6_records,
    "experiment_7_best_of_n": exp7_records,
    "experiment_8_chaining": exp8_records,
}
RESULTS_PATH = "results_smoke.json" if SMOKE_TEST else "results.json"
with open(RESULTS_PATH, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, default=_json_safe)
print(f"wrote {RESULTS_PATH}: " + ", ".join(f"{k.split('_', 2)[1]}={len(v)}" for k, v in results.items() if k.startswith("experiment")))
