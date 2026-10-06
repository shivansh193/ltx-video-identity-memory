# --- Experiment 1: prompt-length sweep -----------------------------------------------
# Same image, same frame count; each prompt repeated across SEEDS so a prompt effect can be told
# apart from seed noise. An untimed warmup call first: the first pipe() in a process pays a
# one-time ~25 s tax that otherwise lands on whichever prompt runs first (run-1 confound).
# Besides time we now also record MOTION and appearance stability per clip, because the more
# interesting question is whether prompt detail changes what the model *does*, not what it costs.
exp1_records = []
if RUN_EXPERIMENTS["exp1_prompt_sweep"]:
    EXP1_FRAMES = frames_for(2.0)
    print("warmup (untimed) ...")
    timed_generate(cond_image, "warmup", SEED, 9, steps=2)
    for name, prompt in PROMPTS.items():
        for seed in SEEDS:
            frames, secs = timed_generate(cond_image, prompt, seed, EXP1_FRAMES)
            path = save_clip(frames, f"exp1_{name}_seed{seed}") if seed == SEEDS[0] else None
            rec = {"experiment": "1_prompt_quality", "prompt_label": name, "prompt_word_count": len(prompt.split()),
                   "seed": seed, "num_frames": EXP1_FRAMES, "resolution": f"{IMG_W}x{IMG_H}",
                   "generation_time_sec": round(secs, 2), "degenerate": looks_degenerate(frames),
                   "output_path": path, **slim(clip_metrics(frames, cond_image))}
            exp1_records.append(rec)
            print(f"[{name:6} seed={seed:>4}] {rec['prompt_word_count']:3d} words {secs:6.2f}s  "
                  f"motion={rec['flow_mag_mean']:.3f}px  feat_min={rec['feat_sim_min']:.3f}"
                  + ("  DEGENERATE" if rec["degenerate"] else ""))
    print()
    for name in PROMPTS:
        rs = [r for r in exp1_records if r["prompt_label"] == name]
        t = [r["generation_time_sec"] for r in rs]; m = [r["flow_mag_mean"] for r in rs]
        print(f"  {name:6}: time {np.mean(t):6.2f}s +/- {np.std(t):.2f}   motion {np.mean(m):.3f} +/- {np.std(m):.3f} px/step")
else:
    print("exp1 disabled")
