# --- R3: memory x conditioning noise ----------------------------------------------------------------
# `image_cond_noise_scale` (pipeline default 0.15) noises the pinned conditioning latents every step and is the strongest
# simple alternative to memory. Each memory run is compared with the no-memory run AT THE SAME noise level.
metric_noise = "res_recovery"
if "noise" in RUN_PARTS:
    plan(len(UNITS) * len(NOISE_LEVELS) * (1 + len(NOISE_MEMORY)), SEC_PER_PROBE, "R3 noise factorial")
    for img, seed in UNITS:
        for n in NOISE_LEVELS:
            run_cell("noise", img, seed, f"none|n{n}", [], noise=n, meta=dict(is_memory=False))
            for pos, s in NOISE_MEMORY:
                run_cell("noise", img, seed, f"{pos}@{s}|n{n}", mem_items(img, pos, s), noise=n,
                         meta=dict(placement=pos, strength=s, is_memory=True))
    metric_noise = finalize_rows(rows["noise"], baseline_fn=lambda r: f"none|n{r['noise']}")
    print(f"R3 memory x noise (selection metric {metric_noise}; recovery is vs. no memory at the same noise)")
    show(summary_table("noise", metric_noise))
else:
    print("R3 skipped (not in RUN_PARTS)")
