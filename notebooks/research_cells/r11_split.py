# --- R2: two-knob memory guidance -------------------------------------------------------------------
# v = v_without + w_dc * DC(delta) + w_ac * AC(delta). Two experiments share one table:
#   (a) the placements that froze the clip in run 1: keep the static pull (w_dc >= 1), damp the dynamic pull (w_ac < 1);
#   (b) the placement that kept motion: boost only the static pull (w_dc > 1, w_ac = 1);
#   (c) the control: ordinary isotropic guidance (w_dc = w_ac = 2), which hurt identity in run 1.
# Each base also runs unguided (w = 1, 1) as its reference. Cost: one extra forward pass per step.
metric_split = "res_recovery"
SPLIT_REF_STATIC = f"{SPLIT_STATIC_BASE[0]}@{SPLIT_STATIC_BASE[1]}|dc1.0|ac1.0"
if "split" in RUN_PARTS:
    n_cfg = len(SPLIT_FROZEN_BASES) * (1 + len(SPLIT_DAMP)) + 1 + len(SPLIT_BOOST) + len(SPLIT_ISO)
    plan(len(UNITS) * (1 + n_cfg), SEC_PER_GUIDED, "R2 split guidance")

    def split_cell(img, seed, base, w_dc, w_ac):
        pos, s = base
        run_cell("split", img, seed, f"{pos}@{s}|dc{w_dc}|ac{w_ac}", mem_items(img, pos, s), w_dc=w_dc, w_ac=w_ac,
                 meta=dict(placement=pos, strength=s))

    for img, seed in UNITS:
        run_cell("split", img, seed, "none", [])
        for base in SPLIT_FROZEN_BASES:
            split_cell(img, seed, base, 1.0, 1.0)
            for w_dc, w_ac in SPLIT_DAMP:
                split_cell(img, seed, base, w_dc, w_ac)
        split_cell(img, seed, SPLIT_STATIC_BASE, 1.0, 1.0)
        for w_dc, w_ac in SPLIT_BOOST + SPLIT_ISO:
            split_cell(img, seed, SPLIT_STATIC_BASE, w_dc, w_ac)
    metric_split = finalize_rows(rows["split"])
    print(f"R2 two-knob guidance (selection metric {metric_split})")
    show(summary_table("split", metric_split))
    bad = [r for r in rows["split"] if r.get("modulator_errors")]
    if bad:
        print("modulator fell back on some steps:", bad[0]["modulator_errors"])
else:
    print("R2 skipped (not in RUN_PARTS)")
