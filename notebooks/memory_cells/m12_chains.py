# --- Chains with REAL drift + D6 control (single pass, native vs interpolated time axis) -------------------
# Each segment is conditioned on the previous segment's last frame (pinned at 0). Variants differ only in memory:
#   none                 handoff only (naive chaining)
#   anchor               + the original image as a memory token at the best (placement, strength) from the probe
#   anchor+prev (fixed)  + a frame from the previous segment ("short-term"), same strength
#   anchor+prev (exp)    + the same, strength decayed with age (D2 age policy)
#   anchor guided        anchor memory with memory guidance (D3), if it helped in the probe
# D6: one single-pass clip of the same total length with native positions and with time-axis compression.
from ltx_baseline.eval_dino import dino_similarity_curve
from ltx_baseline.memory_eval import late_mean
from ltx_baseline.metrics import temporal_consistency_score

# fall back (and say so) if the probe found no memory config worth keeping
memory_helps_probe = probe_best is not None
cfg_name = probe_best or (f"mem[past]@1.0")
CFG_P, CFG_S = (lambda g: (g[0], float(g[1])))(_COND.match(cfg_name).groups())
SEG_N = frames_for(CHAIN_SEG_SECONDS)
TOTAL_N = SEG_N + (CHAIN_SEGMENTS - 1) * (SEG_N - 1)
SEG_P = placements(SEG_N, PLACEMENT_OFFSET)
PREV_IDX = -PLACEMENT_OFFSET if CFG_P != "past" else -2 * PLACEMENT_OFFSET
VARIANTS = {
    "none": dict(anchor=False, prev=None, w=1.0),
    "anchor": dict(anchor=True, prev=None, w=1.0),
    "anchor+prev (fixed)": dict(anchor=True, prev="fixed", w=1.0),
    "anchor+prev (exp)": dict(anchor=True, prev="exp", w=1.0),
}
if guided_best_w:
    VARIANTS["anchor guided"] = dict(anchor=True, prev=None, w=guided_best_w)


def long_metrics(frames, A, bounds):
    flow = temporal_consistency_score(frames)
    res = anchor_similarity_curve(frames, A)["per_frame_anchor_sim"]
    out = {"num_frames": len(frames), "motion": flow["flow_mag_mean"], "flow_cv": flow["flow_cv"],
           "seam_ratio": boundary_jump_ratio(flow["per_step_flow_mag"], bounds) if len(bounds) > 1 else None,
           "res_curve": res, "res_last": late_mean(res), "res_min": float(min(res))}
    try:
        d = dino_similarity_curve(frames, A)
        out.update(dino_curve=d, dino_last=late_mean(d), dino_min=float(min(d)))
    except Exception as e:  # noqa: BLE001
        out["dino_error"] = f"{type(e).__name__}: {e}"
    return out


def run_chain(img_name, vname, v):
    A, prompt = anchors[img_name], prompts[img_name]
    handoff, prev_frame, all_frames, bounds, secs_total = A, None, [], [], 0.0
    for s in range(CHAIN_SEGMENTS):
        items = []
        if v["anchor"]:
            items.append(MemoryItem(A, SEG_P[CFG_P], CFG_S))
        if v["prev"] and prev_frame is not None:
            items.append(MemoryItem(prev_frame, PREV_IDX, strength_policy(v["prev"], CFG_S, age=1.0)))
        if v["w"] != 1.0 and items:
            with MemoryGuidance(cpipe, n_extra=n_extra(items), weight=v["w"]):
                seg, secs = gen(handoff, items, prompt, SEED + s, SEG_N)
        else:
            seg, secs = gen(handoff, items, prompt, SEED + s, SEG_N)
        secs_total += secs
        bounds.append(len(all_frames))
        all_frames.extend(seg if s == 0 else seg[1:])
        handoff, prev_frame = seg[-1], seg[len(seg) // 2]
    return all_frames, bounds, secs_total


chain_rows, chain_frames = [], {}
CHAIN_IMAGES = IMAGE_NAMES[:N_CHAIN_IMAGES]
if RUN["chain"]:
    print(f"memory config used in chains: {cfg_name}  (probe found memory helpful: {memory_helps_probe}); "
          f"total {TOTAL_N} frames = {TOTAL_N / FPS:.1f}s; prev-memory coordinate {PREV_IDX}")
    for img_name in CHAIN_IMAGES:
        for vname, v in VARIANTS.items():
            try:
                frames, bounds, secs = run_chain(img_name, vname, v)
            except torch.cuda.OutOfMemoryError:
                cleanup(); chain_rows.append({"image": img_name, "variant": vname, "error": "OOM"}); continue
            row = {"image": img_name, "variant": vname, "kind": "chain", "seconds": round(secs, 1), "boundaries": bounds,
                   **long_metrics(frames, anchors[img_name], bounds)}
            chain_rows.append(row); chain_frames[(img_name, vname)] = frames
            print(f"[{img_name}] {vname:22} anchor-sim(last) res {row['res_last']:.3f}"
                  + (f" dino {row['dino_last']:.3f}" if "dino_last" in row else "")
                  + f" | motion {row['motion']:.2f}px | seam x{row['seam_ratio']:.2f} | {secs:.0f}s")
if RUN["single_pass"]:
    for img_name in CHAIN_IMAGES:
        for alpha in PI_FACTORS:
            vname = f"single-pass x{alpha}"
            try:
                frames, secs = gen(anchors[img_name], [], prompts[img_name], SEED, TOTAL_N, scale=alpha)
            except torch.cuda.OutOfMemoryError:
                cleanup(); chain_rows.append({"image": img_name, "variant": vname, "error": "OOM"}); continue
            row = {"image": img_name, "variant": vname, "kind": "single", "seconds": round(secs, 1), "boundaries": [0],
                   **long_metrics(frames, anchors[img_name], [0])}
            chain_rows.append(row); chain_frames[(img_name, vname)] = frames
            print(f"[{img_name}] {vname:22} anchor-sim(last) res {row['res_last']:.3f}"
                  + (f" dino {row['dino_last']:.3f}" if "dino_last" in row else "") + f" | motion {row['motion']:.2f}px | {secs:.0f}s")
