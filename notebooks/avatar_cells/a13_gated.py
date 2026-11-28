# --- Tracked + gated face chains ---------------------------------------------------------------------------------
# The face-memory run (part facemem) showed memory keeps the face closer along a 12 s chain, but the head can leave the fixed box and the
# per-segment draw of the dice still decides how far the face wanders. Two additions, both training-free, both per segment:
#   tracked : the region = reference face box grown to include where the head is on the hand-off frame (track_box)
#   gated   : AV_GATE_N candidates (different seeds); keep the one with the best face-crop DINOv2 identity among those whose face
#             still moves (>= 70% of the median candidate's flow) and whose head is still inside the region (select_gated)
# Selection optimises DINOv2 on the face crop, so the verdict (C1) ALSO needs a held-out metric the selection never sees (ResNet18 on the
# same crop) and the clips go to a blind human A/B. All variants use the early1.0 memory token except `base`.
from ltx_baseline.avatar import face_inside, masked_flow, select_gated, track_box

gt_rows, gt_paths, nv_rows = [], {}, []
GT_VARIANTS = {"base": dict(mem=False, tracked=False, n=1), "fixed": dict(mem=True, tracked=False, n=1),
               "tracked": dict(mem=True, tracked=True, n=1), "gated": dict(mem=True, tracked=False, n=AV_GATE_N),
               "gated_tracked": dict(mem=True, tracked=True, n=AV_GATE_N)}


def heldout_curve(crops, ref_crop):
    return anchor_similarity_curve(crops, ref_crop)["per_frame_anchor_sim"]


def det_identity(frames, A, stride=3):
    """Identity where the face actually is: detect the face on late frames, crop it, DINOv2 vs the detected face of frame 0.
    -> (mean similarity over detected frames or None, share of the sampled frames with a detection)."""
    ref_det = face_box(A, margin=0.6)
    late = frames[int(len(frames) * 0.75)::stride]
    boxes = [face_box(f, margin=0.6) for f in late]
    crops = [face_crop(f, b) for f, b in zip(late, boxes) if b is not None]
    if ref_det is None or not crops or not USE_DINO:
        return None, len(crops) / max(len(late), 1)
    return float(np.mean(dino_similarity_curve(crops, face_crop(A, ref_det)))), len(crops) / max(len(late), 1)


def run_gated_chain(off, cfg, A, prompt, box_ref, m_ref):
    handoff, frames_all, bounds, masks, log, secs_total = A, [], [], [], [], 0.0
    ref_crop = face_crop(A, box_ref)
    for s in range(AV_CHAIN_SEGMENTS):
        box_s = track_box(handoff, box_ref) if cfg["tracked"] else box_ref
        m_s = box_mask(IMG_H, IMG_W, box_s, feather=9)
        masks.append(m_s)
        cands = []
        for k in range(cfg["n"]):
            items = mem_items(A, CHAIN_SEG_N, "early", 1.0) if cfg["mem"] else []
            draft, secs = gen(handoff, items, prompt, SEED + off + s + 1000 * k, CHAIN_SEG_N)       # k = 0 reproduces the `fixed` chain's seed
            secs_total += secs
            seg = composite(draft, A, m_s)
            curve = identity_curve([face_crop(f, box_ref) for f in seg], ref_crop)
            cands.append(dict(seg=seg, ident=late_mean(curve), motion=masked_flow(seg, m_s), inside=face_inside(seg[-1], m_s)))
            del draft
        idx, gated = select_gated(cands) if cfg["n"] > 1 else (0, True)
        log.append({"segment": s, "chosen": idx, "gated": gated, "box": [round(float(v), 1) for v in box_s],
                    "ident": [round(c["ident"], 3) for c in cands], "motion": [round(c["motion"], 3) for c in cands],
                    "inside": [c["inside"] for c in cands]})
        seg = cands[idx]["seg"]
        bounds.append(len(frames_all))
        frames_all.extend(seg if s == 0 else seg[1:])
        handoff = seg[-1]
        del cands
        cleanup()
    return frames_all, masks, log, secs_total


if "gated" in AV_RUN:
    img = AV_FACE_IMAGE
    A, prompt = anchors[img], prompts[img]
    box_ref, m_ref = face_region(img)
    plan(len(AV_GATED_OFFSETS) * AV_CHAIN_SEGMENTS * sum(c["n"] for c in GT_VARIANTS.values()), SEC_PER_CHAIN_SEG, "gated chains")
    for off in AV_GATED_OFFSETS:
        cu = f"{img}#g{off}"
        runs = {v: run_gated_chain(off, cfg, A, prompt, box_ref, m_ref) for v, cfg in GT_VARIANTS.items()}
        union = np.max([m for _, ms, _, _ in runs.values() for m in ms], axis=0)               # one common region for the flow metric
        for vname, (frames, masks, log, secs) in runs.items():
            own = np.max(masks, axis=0)
            row = avatar_metrics(frames, A, own, region=union)
            crops = [face_crop(f, box_ref) for f in frames]
            curve = identity_curve(crops, face_crop(A, box_ref))
            held = heldout_curve(crops, face_crop(A, box_ref))
            det, det_rate = det_identity(frames, A)
            row.update(image=cu, img=img, variant=vname, kind="chain", seconds=secs, num_frames=len(frames), face_curve=curve,
                       face_last=late_mean(curve), face_min=float(min(curve)), face_heldout=late_mean(held), face_motion=row["region_motion"],
                       face_det_identity=det, face_det_rate=det_rate, selection=log, identity_key="dino" if USE_DINO else "resnet")
            gt_rows.append(row)
            gt_paths[(cu, vname)] = save_clip(frames, f"gated_{len(gt_paths):03d}")
            progress(f"[gated] {cu} {vname}: face DINO {row['face_last']:.3f} held-out {row['face_heldout']:.3f} motion {row['face_motion']:.3f} "
                     f"det-identity {det if det is None else round(det, 3)} (detected {det_rate:.0%})", secs)
        del runs
        cleanup()
    gdf = pd.DataFrame(gt_rows)
    show(gdf.pivot_table(index="variant", values=["face_last", "face_heldout", "face_min", "face_motion", "face_det_rate", "bg_drift_mean"],
                         aggfunc="mean", sort=False).round(3))
else:
    print("gated skipped (not in RUN_PARTS)")


# --- Naive baseline chains scored with the SAME face-crop metrics (part "naive"): the starting point, no paste, no memory ------------
if "naive" in AV_RUN:
    img = AV_FACE_IMAGE
    A, prompt = anchors[img], prompts[img]
    box_ref, m_ref = face_region(img)
    plan(len(AV_GATED_OFFSETS) * AV_CHAIN_SEGMENTS, SEC_PER_CHAIN_SEG, "naive chains")
    for off in AV_GATED_OFFSETS:
        cu = f"{img}#g{off}"
        handoff, frames_all, secs_total = A, [], 0.0
        for s in range(AV_CHAIN_SEGMENTS):
            seg, secs = gen(handoff, [], prompt, SEED + off + s, CHAIN_SEG_N)                   # same seeds as the gated chains' k = 0 draw
            secs_total += secs
            frames_all.extend(seg if s == 0 else seg[1:])
            handoff = seg[-1]
        crops = [face_crop(f, box_ref) for f in frames_all]
        curve = identity_curve(crops, face_crop(A, box_ref))
        held = heldout_curve(crops, face_crop(A, box_ref))
        whole = identity_curve(frames_all, A)
        det, det_rate = det_identity(frames_all, A)
        row = avatar_metrics(frames_all, A, m_ref, region=m_ref)
        row.update(image=cu, img=img, variant="naive", kind="chain", seconds=secs_total, num_frames=len(frames_all), face_curve=curve,
                   face_last=late_mean(curve), face_min=float(min(curve)), face_heldout=late_mean(held), face_motion=row["region_motion"],
                   whole_last=late_mean(whole), face_det_identity=det, face_det_rate=det_rate, identity_key="dino" if USE_DINO else "resnet")
        nv_rows.append(row)
        gt_paths[(cu, "naive")] = save_clip(frames_all, f"naive_{len(gt_paths):03d}")
        progress(f"[naive] {cu}: face DINO {row['face_last']:.3f} held-out {row['face_heldout']:.3f} motion {row['face_motion']:.3f} "
                 f"bg drift end {row['bg_drift_end']:.1f}", secs_total)
        del frames_all
        cleanup()
else:
    print("naive skipped (not in RUN_PARTS)")
