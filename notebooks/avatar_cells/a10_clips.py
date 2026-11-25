# --- Single clips: plain vs paste vs pin (and a face box) ---------------------------------------------------------
# For every (image, seed): generate the unconstrained clip, derive the change mask from it, then build the variants. All variants are
# scored against the SAME region (the plain clip's change mask) so region motion is comparable.
if "clips" in AV_RUN:
    plan(len(AV_UNITS) * 3, SEC_PER_PIN, "clips")
    montage = {}
    for img, seed in AV_UNITS:
        u, A, prompt = uid(img, seed), anchors[img], prompts[img]
        plain, s0 = gen(A, [], prompt, seed, CLIP_N)
        progress(f"[clips] {u} plain", s0)
        m_auto = auto_mask(plain, A, tag=u)
        av_masks[u] = m_auto
        area = mask_area(m_auto)
        flag = "  <- covers most of the frame: the camera/background moved, this is not an avatar clip" if area > 0.6 else ""
        print(f"   change mask: {area:.1%} of the frame{flag}")
        variants = {"plain": (plain, m_auto)}
        variants["composite"] = (composite(plain, A, m_auto), m_auto)
        pin_only, s1 = gen_pinned(A, A, m_auto, prompt, seed, CLIP_N)
        progress(f"[clips] {u} pin", s1)
        variants["pin_only"] = (pin_only, m_auto)
        variants["pin"] = (composite(pin_only, A, m_auto), m_auto)
        box = face_box(A)
        if box is not None:
            m_face = box_mask(IMG_H, IMG_W, box, feather=9)
            face_only, s2 = gen_pinned(A, A, m_face, prompt, seed, CLIP_N)
            progress(f"[clips] {u} face_pin", s2)
            variants["face_pin"] = (composite(face_only, A, m_face), m_face)
        for vname, (frames, mask) in variants.items():
            m = avatar_metrics(frames, A, mask, region=m_auto)
            m["dino_late"] = late_mean(identity_curve(frames, A))             # DINOv2 (ResNet18 if unavailable, see identity_key)
            m.update(image=u, img=img, seed=seed, variant=vname, identity_key="dino" if USE_DINO else "resnet")
            av_rows.append(m)
            clip_paths[(u, vname)] = save_clip(frames, f"clip_{len(clip_paths):03d}")
        montage[u] = {k: v[0][-1] for k, v in variants.items()}
        del variants, plain, pin_only
        cleanup()
    df = pd.DataFrame(av_rows)
    cols = ["image", "variant", "bg_drift_mean", "bg_drift_end", "changed_frac", "region_motion", "seam_ratio", "mask_area", "dino_late"]
    show(df[cols].round(3))
    ratio = df.pivot_table(index="variant", values=["region_motion", "changed_frac", "bg_drift_mean", "seam_ratio", "dino_late"], aggfunc="mean").round(3)
    print("\nmeans over units:")
    show(ratio)
else:
    print("clips skipped (not in RUN_PARTS)")
