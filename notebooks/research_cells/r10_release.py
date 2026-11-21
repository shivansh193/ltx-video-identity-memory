# --- R1: release schedule ---------------------------------------------------------------------------
# Memory is visible to the model only inside a window of denoising steps. The full window (0, 1) is the control: the
# same memory shown at every step, which is what the first real run measured.
metric_release = "res_recovery"
if "release" in RUN_PARTS:
    wins = [(0.0, 1.0)] + list(RELEASE_WINDOWS)
    plan(len(UNITS) * (1 + len(RELEASE_PLACEMENTS) * len(wins)), SEC_PER_PROBE, "R1 release")
    for img, seed in UNITS:
        run_cell("release", img, seed, "none", [])
        for pos, s in RELEASE_PLACEMENTS:
            for win in wins:
                run_cell("release", img, seed, f"{pos}@{s}|win{win[0]:.2f}-{win[1]:.2f}", mem_items(img, pos, s),
                         window=win, meta=dict(placement=pos, strength=s))
    metric_release = finalize_rows(rows["release"])
    print(f"R1 release schedule (selection metric {metric_release}; units = image x seed = {len(UNITS)})")
    show(summary_table("release", metric_release))
    bad = [r for r in rows["release"] if r.get("modulator_errors")]
    if bad:
        print("modulator fell back on some steps:", bad[0]["modulator_errors"])
else:
    print("R1 skipped (not in RUN_PARTS)")
