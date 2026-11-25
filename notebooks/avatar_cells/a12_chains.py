# --- Chains: naive vs avatar (paste) vs avatar (pin) --------------------------------------------------------------
# Every segment starts from the previous segment's last frame. The avatar variants then do, per segment: draft -> change mask against the
# hand-off -> (paste | pinned regeneration + paste) of everything outside the mask back to the hand-off. By induction the background
# never leaves the original image. All three chains are scored against the SAME region: the union of the avatar masks.
from ltx_baseline.longvideo import boundary_jump_ratio

chain_paths = {}


def run_chain(img, kind):
    A, prompt = anchors[img], prompts[img]
    handoff, frames_all, bounds, masks, secs_total = A, [], [], [], 0.0
    for s in range(AV_CHAIN_SEGMENTS):
        seed_s = SEED + s
        draft, secs = gen(handoff, [], prompt, seed_s, CHAIN_SEG_N)
        secs_total += secs
        if kind == "naive":
            seg = draft
        else:
            m = auto_mask(draft, handoff, tag=f"{img} seg{s}")
            masks.append(m)
            if kind == "avatar_composite":
                seg = composite(draft, handoff, m)
            else:
                pinned, secs2 = gen_pinned(handoff, handoff, m, prompt, seed_s, CHAIN_SEG_N)
                secs_total += secs2
                seg = composite(pinned, handoff, m)
        bounds.append(len(frames_all))
        frames_all.extend(seg if s == 0 else seg[1:])
        handoff = seg[-1]
    progress(f"[chains] {img} {kind} ({len(frames_all)} frames)", secs_total)
    return frames_all, bounds, masks, secs_total


if "chains" in AV_RUN:
    plan(len(AV_CHAIN_IMAGES) * AV_CHAIN_SEGMENTS * 4, SEC_PER_CHAIN_SEG, "chains")
    for img in AV_CHAIN_IMAGES:
        A = anchors[img]
        runs = {k: run_chain(img, k) for k in ("naive", "avatar_composite", "avatar_pin")}
        union = np.max([m for k in ("avatar_composite", "avatar_pin") for m in runs[k][2]], axis=0)
        print(f"   [{img}] chain region (union of every segment mask): {mask_area(union):.1%} of the frame")
        for kind, (frames, bounds, _masks, secs) in runs.items():
            flow = temporal_consistency_score(frames)
            curve = identity_curve(frames, A)
            row = avatar_metrics(frames, A, union, region=union)
            row.update(image=img, variant=kind, kind="chain", seconds=secs, num_frames=len(frames), motion=flow["flow_mag_mean"],
                       dino_last=late_mean(curve), identity_min=float(min(curve)), identity_curve=curve,
                       identity_key="dino" if USE_DINO else "resnet", bg_curve=background_curve(frames, A, union),
                       seam_jump=boundary_jump_ratio(flow["per_step_flow_mag"], bounds) if len(bounds) > 1 else None)
            av_chain_rows.append(row)
            chain_paths[(img, kind)] = save_clip(frames, f"chain_{len(chain_paths):03d}")
            print(f"[{img}] {kind:17} identity(last) {row['dino_last']:.3f} | region motion {row['region_motion']:.2f} | "
                  f"bg drift end {row['bg_drift_end']:.2f}")
        del runs
        cleanup()
else:
    print("chains skipped (not in RUN_PARTS)")
