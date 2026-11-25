# --- Face-only + memory tokens -------------------------------------------------------------------------------------
# Run 2 showed that holding the background fixes the scene drift but not the face: inside the region that is allowed to change the
# identity still drifts (face-crop DINOv2 about the same as the unconstrained clip). Here the region is an explicit face box, everything
# outside it is pasted back to frame 0, and memory tokens (frame 0 re-injected as an extra token) try to hold the face itself.
# Scored on the face crop: identity (DINOv2 of the crop vs the crop of frame 0) and optical flow inside the box (so a frozen face cannot win).
fm_rows, fm_chain_rows, fm_paths, fm_last = [], [], {}, {}


def face_crop(img, box):
    return img.crop(tuple(int(round(v)) for v in box))


def face_region(img):
    A = anchors[img]
    box = face_box(A)
    if box is None:
        if not SMOKE_TEST:
            raise RuntimeError(f"no face found in {img!r}: the face-memory test needs an explicit face box")
        W, H = A.size
        box = (0.3 * W, 0.2 * H, 0.7 * W, 0.8 * H)             # the synthetic smoke scene has no face
    return box, box_mask(IMG_H, IMG_W, box, feather=9)


def face_row(frames, A, box, m_face):
    crops = [face_crop(f, box) for f in frames]
    curve = identity_curve(crops, face_crop(A, box))
    row = avatar_metrics(frames, A, m_face, region=m_face)
    row.update(face_curve=curve, face_late=late_mean(curve), face_last=late_mean(curve), face_min=float(min(curve)),
               face_motion=row["region_motion"], identity_key="dino" if USE_DINO else "resnet")
    return row


def mem_items(A, n_frames, kind, strength):
    return [] if kind is None else [MemoryItem(A, placements(n_frames)[kind], strength, f"{kind}{strength}")]


FM_CLIP_VARIANTS = {"base": (None, 0.0), "past1.0": ("past", 1.0), "past0.5": ("past", 0.5), "early1.0": ("early", 1.0), "early0.5": ("early", 0.5)}
FM_CHAIN_VARIANTS = {"base": (None, 0.0), "past1.0": ("past", 1.0), "early1.0": ("early", 1.0)}

if "facemem" in AV_RUN:
    img = AV_FACE_IMAGE
    A, prompt = anchors[img], prompts[img]
    box, m_face = face_region(img)
    print(f"face box {[int(round(v)) for v in box]} ({mask_area(m_face):.0%} of the frame); everything else is pasted back to frame 0")
    plan(len(AV_FACE_SEEDS) * len(FM_CLIP_VARIANTS), SEC_PER_CLIP, "face clips")
    for seed in AV_FACE_SEEDS:
        u = uid(img, seed)
        for vname, (kind, strength) in FM_CLIP_VARIANTS.items():
            items = mem_items(A, CLIP_N, kind, strength)
            frames, secs = gen(A, items, prompt, seed, CLIP_N)
            frames = composite(frames, A, m_face)
            row = face_row(frames, A, box, m_face)
            row.update(image=u, img=img, seed=seed, variant=vname, n_extra=n_extra(items), seconds=secs, kind="clip")
            fm_rows.append(row)
            fm_paths[(u, vname)] = save_clip(frames, f"face_{len(fm_paths):03d}")
            fm_last[(u, vname)] = frames[-1]
            progress(f"[face clips] {u} {vname}: face identity {row['face_late']:.3f} motion {row['face_motion']:.3f}", secs)
            del frames
        cleanup()
    fdf = pd.DataFrame(fm_rows)
    show(fdf.pivot_table(index="variant", values=["face_late", "face_min", "face_motion", "bg_drift_mean"], aggfunc="mean", sort=False).round(3))

    plan(len(AV_FACE_CHAIN_OFFSETS) * len(FM_CHAIN_VARIANTS) * AV_CHAIN_SEGMENTS, SEC_PER_CHAIN_SEG, "face chains")
    for off in AV_FACE_CHAIN_OFFSETS:
        cu = f"{img}#c{off}"
        for vname, (kind, strength) in FM_CHAIN_VARIANTS.items():
            handoff, frames_all, bounds, secs_total = A, [], [], 0.0
            for s in range(AV_CHAIN_SEGMENTS):
                draft, secs = gen(handoff, mem_items(A, CHAIN_SEG_N, kind, strength), prompt, SEED + off + s, CHAIN_SEG_N)
                secs_total += secs
                seg = composite(draft, A, m_face)
                bounds.append(len(frames_all))
                frames_all.extend(seg if s == 0 else seg[1:])
                handoff = seg[-1]
            row = face_row(frames_all, A, box, m_face)
            row.update(image=cu, img=img, variant=vname, kind="chain", seconds=secs_total, num_frames=len(frames_all))
            fm_chain_rows.append(row)
            fm_paths[(cu, vname)] = save_clip(frames_all, f"facechain_{len(fm_paths):03d}")
            fm_last[(cu, vname)] = frames_all[-1]
            progress(f"[face chains] {cu} {vname}: face identity (late) {row['face_last']:.3f} motion {row['face_motion']:.3f}", secs_total)
            del frames_all
            cleanup()
    cdf = pd.DataFrame(fm_chain_rows)
    show(cdf.pivot_table(index="variant", values=["face_last", "face_min", "face_motion", "bg_drift_mean"], aggfunc="mean", sort=False).round(3))
else:
    print("facemem skipped (not in RUN_PARTS)")
