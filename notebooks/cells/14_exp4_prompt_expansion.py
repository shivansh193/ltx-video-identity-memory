# --- Experiment 4: prompt expansion ----------------------------------------------------
# raw 5-word prompt vs template expansion vs MOTION-AWARE expansion vs hand-written long prompt.
# The template expander can pick "a static locked-off frame" -- the motion-aware one never asks
# for stillness and guarantees an active motion + camera clause (see ltx_baseline/prompt_expansion.py).
from ltx_baseline.prompt_expansion import expand_prompt, has_motion_cue, motion_aware_expand

exp4_records = []
if RUN_EXPERIMENTS["exp4_prompt_expansion"]:
    short = PROMPTS["short"]
    variants = {"raw_short": short, "template_expanded": expand_prompt(short),
                "motion_aware_expanded": motion_aware_expand(short), "hand_written_long": PROMPTS["long"]}
    for k, v in variants.items():
        print(f"[{k:22}] {len(v.split()):3d} words | motion cue: {has_motion_cue(v)!s:5} | {v[:78]}...")
    n = frames_for(2.0)
    for label, prompt in variants.items():
        for seed in SEEDS[:2]:
            frames, secs = timed_generate(cond_image, prompt, seed, n)
            rec = {"experiment": "4_prompt_expansion", "variant": label, "seed": seed, "prompt": prompt,
                   "prompt_word_count": len(prompt.split()), "generation_time_sec": round(secs, 2),
                   "degenerate": looks_degenerate(frames),
                   "output_path": save_clip(frames, f"exp4_{label}_seed{seed}") if seed == SEEDS[0] else None,
                   **slim(clip_metrics(frames, cond_image))}
            exp4_records.append(rec)
    print()
    for label in variants:
        rs = [r for r in exp4_records if r["variant"] == label]
        print(f"  {label:22} motion {np.mean([r['flow_mag_mean'] for r in rs]):.3f}px  "
              f"flow_cv {np.mean([r['flow_cv'] for r in rs]):.3f}  feat_min {np.mean([r['feat_sim_min'] for r in rs]):.3f}")
else:
    print("exp4 disabled")
