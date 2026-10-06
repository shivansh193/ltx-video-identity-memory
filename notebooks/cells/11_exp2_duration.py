# --- Experiment 2: duration stress test (3 s vs 8 s) ------------------------------------
# Same prompt/image/seed/resolution -> duration is the only variable. High-motion prompt (the calm
# one froze in run 2). Scored with flow (pixel motion), consecutive-frame appearance similarity,
# and similarity to the *anchor* image (identity drift -- invisible to consecutive-frame metrics).
exp2_records = []
if RUN_EXPERIMENTS["exp2_duration"]:
    for label, secs_target in DURATIONS:
        n = frames_for(secs_target)
        try:
            frames, secs = timed_generate(cond_image, EXP2_PROMPT, SEED, n)
        except torch.cuda.OutOfMemoryError:
            cleanup(); print(f"  OOM on {label} ({n} frames) -> recorded, skipping"); exp2_records.append({"experiment": "2_temporal_consistency", "duration_label": label, "error": "OOM", "num_frames": n}); continue
        m = clip_metrics(frames, cond_image)
        rec = {"experiment": "2_temporal_consistency", "duration_label": label, "num_frames": n,
               "video_length_sec": round(n / FPS, 3), "resolution": f"{IMG_W}x{IMG_H}", "seed": SEED,
               "generation_time_sec": round(secs, 2), "degenerate": looks_degenerate(frames),
               "output_path": save_clip(frames, f"exp2_{label}"), **m}
        exp2_records.append(rec)
        print(f"[{label:9}] {rec['video_length_sec']:.2f}s  gen {secs:6.1f}s | motion {m['flow_mag_mean']:.3f}px  "
              f"flow_cv {m['flow_cv']:.3f} | feat_min {m['feat_sim_min']:.3f} | anchor_last {m['anchor_sim_last']:.3f}")
    ok = [r for r in exp2_records if "error" not in r]
    if len(ok) == 2:
        a, b = ok
        print(f"\nlong/short: flow_cv x{b['flow_cv'] / max(a['flow_cv'], 1e-9):.2f} | "
              f"anchor_sim_last {a['anchor_sim_last']:.3f} -> {b['anchor_sim_last']:.3f} "
              f"(drop = identity drift) | feat_sim_min {a['feat_sim_min']:.3f} -> {b['feat_sim_min']:.3f}")
else:
    print("exp2 disabled")
