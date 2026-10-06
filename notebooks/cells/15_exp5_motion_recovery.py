# --- Experiment 5: motion recovery -------------------------------------------------------
# 2x2 over {original, low-pass-scheduled condition} x {raw prompt, motion-aware prompt}, on the two
# calm prompts (the 'medium' one is the exact prompt that froze in run 2), 2 seeds. Same seed =>
# same noise in every cell of the grid. Success = MORE motion with identity NOT worse.
from ltx_baseline.interventions import LowPassConditioning, LowPassSchedule
from ltx_baseline.prompt_expansion import motion_aware_expand

exp5_records = []
if RUN_EXPERIMENTS["exp5_motion_recovery"] and INTERVENTIONS_AVAILABLE:
    n = frames_for(2.0)
    for pname in ("short", "medium"):
        for seed in EXP5_SEEDS:
            for cond in ("baseline", "lpc", "motion_prompt", "lpc+motion_prompt"):
                prompt = motion_aware_expand(PROMPTS[pname]) if "motion_prompt" in cond else PROMPTS[pname]
                gen = make_generator(seed, GEN_DEVICE)
                kw, note = {}, None
                if cond.startswith("lpc"):
                    try:
                        lpc = LowPassConditioning.prepare(
                            pipe, cond_image, height=IMG_H, width=IMG_W, num_frames=n, num_steps=NUM_STEPS,
                            generator=gen, device=EXEC_DEVICE, schedule=LowPassSchedule(**LPC_SCHEDULE))
                        kw = dict(latents=lpc.latents, callback=lpc.callback)
                    except Exception as e:  # noqa: BLE001 - never lose a run to an intervention bug
                        note = f"LPC failed, ran baseline: {type(e).__name__}: {e}"; print("  ", note)
                        gen = make_generator(seed, GEN_DEVICE)
                frames, secs = timed_generate(cond_image, prompt, seed, n, generator=gen, **kw)
                rec = {"experiment": "5_motion_recovery", "base_prompt": pname, "condition": cond, "seed": seed,
                       "generation_time_sec": round(secs, 2), "note": note, "degenerate": looks_degenerate(frames),
                       "output_path": save_clip(frames, f"exp5_{pname}_{cond.replace('+', '_')}_seed{seed}") if seed == EXP5_SEEDS[0] else None,
                       **slim(clip_metrics(frames, cond_image))}
                exp5_records.append(rec)
    keys = ["flow_mag_mean", "flow_cv", "feat_sim_min", "anchor_sim_min"]
    base = mean_over([r for r in exp5_records if r["condition"] == "baseline"], keys)
    print(f"{'condition':20} {'motion px':>10} {'x baseline':>10} {'flow_cv':>8} {'feat_min':>9} {'anchor_min':>10}")
    for cond in ("baseline", "lpc", "motion_prompt", "lpc+motion_prompt"):
        m = mean_over([r for r in exp5_records if r["condition"] == cond], keys)
        print(f"{cond:20} {m['flow_mag_mean']:10.3f} {m['flow_mag_mean'] / max(base['flow_mag_mean'], 1e-9):10.2f} "
              f"{m['flow_cv']:8.3f} {m['feat_sim_min']:9.3f} {m['anchor_sim_min']:10.3f}")
else:
    print("exp5 disabled or interventions unavailable for this model family")
