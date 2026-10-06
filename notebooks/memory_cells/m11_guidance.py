# --- D3: memory guidance --------------------------------------------------------------------
# v = v_without + w * (v_with - v_without), applied on the top probe configurations. w = 1 is the unguided run (already in
# probe_rows); w > 1 amplifies the memory, w < 1 damps it. Costs one extra forward pass per step.
guided_rows = []
guided_best_w = None
if RUN["guidance"] and probe_ranked:
    for cname in probe_ranked[:GUIDED_TOPK]:
        pname, s = _COND.match(cname).groups()
        for img_name in PROBE_IMAGES:
            items = [MemoryItem(anchors[img_name], PROBE_P[pname], float(s))]
            for w in GUIDANCE_WEIGHTS:
                with MemoryGuidance(cpipe, n_extra=n_extra(items), weight=w) as mg:
                    frames, secs = gen(drifted[img_name], items, prompts[img_name], SEED, PROBE_N)
                m = probe_summary(frames, anchors[img_name], drifted[img_name], with_dino=True)
                m.update(image=img_name, condition=f"{cname}+MG{w}", seconds=round(secs, 2), n_extra=n_extra(items),
                         noise=DEFAULT_COND_NOISE, guided_steps=mg.stats["guided_steps"], guidance_errors=mg.stats["errors"][:2])
                guided_rows.append(m)
                probe_frames[(img_name, m["condition"])] = frames
    finalize(probe_rows + guided_rows)
    import pandas as pd
    df = pd.DataFrame(probe_rows + guided_rows)
    keep = [c for c in df.condition.unique() if c == "none" or any(c == b or c.startswith(b + "+MG") for b in probe_ranked[:GUIDED_TOPK])]
    cols = [SELECT_METRIC, "motion_retention", "seconds"]
    agg = df[df.condition.isin(keep)].groupby("condition", sort=False)[cols].mean().round(3)
    print(f"memory guidance on top-{GUIDED_TOPK} configs (selection metric {SELECT_METRIC}):")
    display(agg) if "display" in globals() else print(agg)
    ok = [r for r in guided_rows if r["motion_retention"] >= MOTION_FLOOR]
    if ok:
        best_row = max(ok, key=lambda r: r[SELECT_METRIC])
        guided_best_w = float(best_row["condition"].split("+MG")[1])
        print("best guided weight:", guided_best_w, "on", best_row["condition"].split("+MG")[0])
    errs = [r["guidance_errors"] for r in guided_rows if r["guidance_errors"]]
    if errs:
        print("guidance fell back on some steps:", errs[0])
else:
    print("guidance disabled or no memory config to guide")
