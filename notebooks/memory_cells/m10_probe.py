# --- D1 x D2: drift-recovery probe ---------------------------------------------------------
# One segment per condition. Handoff frame = B (a degraded copy of anchor A) pinned at frame 0; the memory token, when
# present, is the clean anchor A at placement P with strength s. If LTX uses out-of-window memory, the clip drifts back
# toward A (recovery > 0) without freezing (motion retention stays high). Controls: no memory, and the pipeline's own
# anti-copy noise (image_cond_noise_scale) at 0 / 0.15 (default) / 0.3.
import re
from ltx_baseline.eval_features import anchor_similarity_curve

PROBE_N = frames_for(PROBE_SECONDS)
PROBE_P = placements(PROBE_N, PLACEMENT_OFFSET)
probe_rows, probe_frames, drifted = [], {}, {}
PROBE_IMAGES = IMAGE_NAMES[:N_PROBE_IMAGES]
_COND = re.compile(r"mem\[(\w+)\]@([\d.]+)")


def finalize(rows):
    """Add recovery / motion-retention relative to each image's 'none'. Returns the metric used for selection."""
    base = {r["image"]: r for r in rows if r["condition"] == "none"}
    for r in rows:
        b = base[r["image"]]
        r["res_recovery"] = recovery(r["res_anchor_late"], b["res_anchor_late"])
        r["motion_retention"] = motion_retention(r["motion"], b["motion"])
        if "dino_anchor_late" in r and "dino_anchor_late" in b:
            r["dino_recovery"] = recovery(r["dino_anchor_late"], b["dino_anchor_late"])
    return "dino_recovery" if all("dino_recovery" in r for r in rows) else "res_recovery"


def run_probe(img_name, cname, items, noise=DEFAULT_COND_NOISE):
    if any(r["image"] == img_name and r["condition"] == cname for r in probe_rows):
        return
    A, B = anchors[img_name], drifted[img_name]
    frames, secs = gen(B, items, prompts[img_name], SEED, PROBE_N, noise=noise)
    m = probe_summary(frames, A, B, with_dino=True)
    m.update(image=img_name, condition=cname, seconds=round(secs, 2), n_extra=n_extra(items), noise=noise)
    probe_rows.append(m)
    probe_frames[(img_name, cname)] = frames
    if img_name == PROBE_IMAGES[0]:
        m["output_path"] = save_clip(frames, f"probe_{img_name}_{cname.replace('[', '_').replace(']', '').replace('@', '_')}")


SELECT_METRIC, probe_best, probe_ranked = "res_recovery", None, []
if RUN["probe"]:
    for img_name in PROBE_IMAGES:
        A = anchors[img_name]
        drifted[img_name] = simulate_drift(A, DRIFT_LEVEL)
        head = anchor_similarity_curve([drifted[img_name]], A)["per_frame_anchor_sim"][0]
        print(f"[{img_name}] drifted handoff B vs anchor A: ResNet sim {head:.3f}  (headroom to recover: {1 - head:.3f})")
        run_probe(img_name, "none", [])
        for ns in COND_NOISE_SWEEP:
            if ns != DEFAULT_COND_NOISE:
                run_probe(img_name, f"none_noise{ns}", [], noise=ns)
        for pname, idx in PROBE_P.items():
            for s in GRID_STRENGTHS:
                run_probe(img_name, f"mem[{pname}]@{s}", [MemoryItem(anchors[img_name], idx, s)])
    SELECT_METRIC = finalize(probe_rows)

    mem_rows = [r for r in probe_rows if r["condition"].startswith("mem[")]
    probe_best, _ = choose_best(mem_rows, "none", SELECT_METRIC, MOTION_FLOOR)
    if probe_best:        # D2 refinement: finer strength sweep at the best placement
        p_star = _COND.match(probe_best).group(1)
        print(f"\nbest grid placement: {p_star!r} -> refining strength in {REFINE_STRENGTHS}")
        for img_name in PROBE_IMAGES:
            for s in REFINE_STRENGTHS:
                run_probe(img_name, f"mem[{p_star}]@{s}", [MemoryItem(anchors[img_name], PROBE_P[p_star], s)])
        SELECT_METRIC = finalize(probe_rows)
        mem_rows = [r for r in probe_rows if r["condition"].startswith("mem[")]
        probe_best, table = choose_best(mem_rows, "none", SELECT_METRIC, MOTION_FLOOR)
        probe_ranked = [c for c, v in sorted(table.items(), key=lambda kv: -kv[1]["metric"]) if v["min_retention"] >= MOTION_FLOOR]
    else:
        _, table = choose_best(mem_rows, "none", SELECT_METRIC, 0.0)
        probe_ranked = []
        print("\nNO memory configuration kept >= %.0f%% of baseline motion ON EVERY IMAGE -> memory did not help under this protocol." % (MOTION_FLOOR * 100))

    import pandas as pd
    df = pd.DataFrame(probe_rows)
    agg = df.groupby("condition", sort=False)[[SELECT_METRIC, "res_recovery", "motion_retention", "dino_handoff_late" if "dino_handoff_late" in df else "res_handoff_late", "seconds"]].mean().round(3)
    imp = paired_summary(probe_rows, "none", SELECT_METRIC, margin=0.02)
    agg["improved"] = [f"{imp[c]['improved']}/{imp[c]['n']}" if c in imp else "-" for c in agg.index]
    print(f"\nselection metric: {SELECT_METRIC}  (mean over {len(PROBE_IMAGES)} image(s); motion floor {MOTION_FLOOR})")
    display(agg) if "display" in globals() else print(agg)
    print("best memory config:", probe_best, "| ranked:", probe_ranked[:GUIDED_TOPK])
else:
    print("probe disabled")
