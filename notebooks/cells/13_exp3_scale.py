# --- Experiment 3: distilled vs full, same clip ---------------------------------------
# Runs one clip on ACTIVE_MODEL, frees it, loads its pair, runs the identical clip, frees that,
# reloads ACTIVE_MODEL so later cells still work. Each model uses ITS OWN recommended
# steps/guidance (a non-distilled model at 8 steps / CFG 1 would be a strawman). Big GPU only.
exp3_records = []


def _use_settings(cfg):
    global NUM_STEPS, GUIDANCE, FAMILY, LTX2_SIGMAS
    NUM_STEPS, GUIDANCE, FAMILY = cfg["steps"], cfg["guidance"], cfg["family"]
    LTX2_SIGMAS = None
    if cfg["family"] == "ltx2" and cfg.get("ltx2_distilled"):
        from diffusers.pipelines.ltx2.utils import DISTILLED_SIGMA_VALUES
        LTX2_SIGMAS = DISTILLED_SIGMA_VALUES


def _exp3_clip(key, cfg, n_params, ok):
    frames, secs = timed_generate(cond_image, PROMPTS["medium"], SEED, frames_for(3.0))
    m = slim(clip_metrics(frames, cond_image))
    return {"experiment": "3_distilled_vs_full", "model_key": key, "model_label": cfg["label"],
            "transformer_params_billion": round(n_params / 1e9, 3), "identity_ok": ok,
            "steps": cfg["steps"], "guidance": cfg["guidance"], "generation_time_sec": round(secs, 2),
            "output_path": save_clip(frames, f"exp3_{key}"), **m}


if RUN_EXPERIMENTS["exp3_distilled_vs_full"] and not SMOKE_TEST:
    other_key = COMPARISON_PAIR[ACTIVE_MODEL]; other_cfg = MODEL_CONFIGS[other_key]
    exp3_records.append(_exp3_clip(ACTIVE_MODEL, MODEL_CFG, N_TX_PARAMS, IDENTITY_OK))
    del pipe; cleanup()
    try:
        pipe, _src, _n, _ok = load_model(other_cfg); pipe.set_progress_bar_config(disable=True)
        _use_settings(other_cfg)
        exp3_records.append(_exp3_clip(other_key, other_cfg, _n, _ok))
    finally:
        try:
            del pipe
        except NameError:
            pass
        cleanup()
        pipe, RESOLVED_SOURCE, N_TX_PARAMS, IDENTITY_OK = load_model(MODEL_CFG); pipe.set_progress_bar_config(disable=True)
        _use_settings(MODEL_CFG)
    for r in exp3_records:
        print(f"  {r['model_key']:20} {r['transformer_params_billion']:6.2f}B  {r['generation_time_sec']:7.1f}s  "
              f"motion {r['flow_mag_mean']:.3f}px  flow_cv {r['flow_cv']:.3f}  feat_min {r['feat_sim_min']:.3f}")
else:
    print("exp3 disabled (needs a big GPU; set RUN_EXPERIMENTS['exp3_distilled_vs_full'] = True there)")
