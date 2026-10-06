# --- Experiment 6: temporal-variance guidance (FlowMo-inspired) ----------------------------
# lambda = 0 is the unguided control (same code path, no-op). Guidance touches only the first
# TVG_STEPS denoising steps. Because a frozen clip also has low variance, read the result together
# with motion: a win is steadier motion (lower flow_cv) at similar-or-higher motion energy, with
# feat_sim_min / anchor_sim_min not dropping. Guidance failures fall back to the unguided step.
from ltx_baseline.interventions import TemporalVarianceGuidance

exp6_records = []
if RUN_EXPERIMENTS["exp6_variance_guidance"] and INTERVENTIONS_AVAILABLE:
    n = frames_for(3.0)
    for seed in EXP5_SEEDS:
        for lam in TVG_LAMBDAS:
            with TemporalVarianceGuidance(pipe, lam=lam, n_steps=TVG_STEPS) as tvg:
                try:
                    frames, secs = timed_generate(cond_image, EXP2_PROMPT, seed, n)
                except torch.cuda.OutOfMemoryError:
                    cleanup(); print(f"  OOM at lambda={lam} (guidance needs a backward pass)"); continue
            st = tvg.stats
            rec = {"experiment": "6_variance_guidance", "lambda": lam, "seed": seed, "guided_steps": st["guided_steps"],
                   "skipped_steps": st["skipped"], "guidance_errors": st["errors"][:2],
                   "loss_before": st["loss_before"], "loss_after": st["loss_after"],
                   "generation_time_sec": round(secs, 2), "degenerate": looks_degenerate(frames),
                   "output_path": save_clip(frames, f"exp6_lam{lam}_seed{seed}") if seed == EXP5_SEEDS[0] else None,
                   **slim(clip_metrics(frames, cond_image))}
            exp6_records.append(rec)
    print(f"{'lambda':>7} {'guided':>6} {'motion px':>10} {'flow_cv':>8} {'feat_min':>9} {'anchor_min':>10} {'sec':>6}")
    for lam in TVG_LAMBDAS:
        rs = [r for r in exp6_records if r["lambda"] == lam]
        if rs:
            m = mean_over(rs, ["flow_mag_mean", "flow_cv", "feat_sim_min", "anchor_sim_min", "generation_time_sec"])
            print(f"{lam:7.3f} {int(np.mean([r['guided_steps'] for r in rs])):6d} {m['flow_mag_mean']:10.3f} {m['flow_cv']:8.3f} "
                  f"{m['feat_sim_min']:9.3f} {m['anchor_sim_min']:10.3f} {m['generation_time_sec']:6.1f}")
    errs = [r["guidance_errors"] for r in exp6_records if r["guidance_errors"]]
    if errs:
        print("guidance fell back on some steps:", errs[0])
else:
    print("exp6 disabled or interventions unavailable for this model family")
