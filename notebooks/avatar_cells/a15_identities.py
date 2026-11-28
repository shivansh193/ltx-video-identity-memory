# --- New identities (part "idents") --------------------------------------------------------------------------------
# Everything so far used ONE face. Here the same four chains (naive / base / fixed / gated_tracked, same per-segment seeds) run on people the
# method was never developed on, and the pre-registered D1 / D2 judge them. Same region for every variant of a chain (the union of the masks),
# so face motion is compared like for like. Not a new method: a replication.
import io

id_rows, id_paths = [], {}
ID_VARIANTS = {v: GT_VARIANTS[v] for v in ("base", "fixed", "gated_tracked")}


def _fetch_image(urls):
    import requests
    last = None
    for u in urls:
        try:
            r = requests.get(u, headers={"User-Agent": "ltx-identity-replication/1.0 (research notebook)"}, timeout=90)
            r.raise_for_status()
            return Image.open(io.BytesIO(r.content)).convert("RGB")
        except Exception as e:  # noqa: BLE001 - try the next source
            last = e
    raise RuntimeError(f"could not fetch the identity image from any of {urls}: {last}")


def load_identity(name):
    if SMOKE_TEST:                                                       # no network in the smoke run: a synthetic still per identity
        return synth_scene(IMG_H, IMG_W, {"idA": (150, 120, 200), "idB": (90, 170, 130)}.get(name, (120, 120, 120)))
    return crop_resize(_fetch_image(AV_IDENT_URLS[name]), IMG_W, IMG_H, AV_IDENT_CROP_TOP[name])


def run_naive_chain(off, A, prompt):
    handoff, frames_all, secs_total = A, [], 0.0
    for s in range(AV_CHAIN_SEGMENTS):
        seg, secs = gen(handoff, [], prompt, SEED + off + s, CHAIN_SEG_N)          # same seed as the other variants' first candidate
        secs_total += secs
        frames_all.extend(seg if s == 0 else seg[1:])
        handoff = seg[-1]
    return frames_all, [], [], secs_total


if "idents" in AV_RUN:
    for _name in AV_IDENT_NAMES:
        anchors[_name] = load_identity(_name)
        prompts[_name] = AV_PROMPTS[_name]
    print("identity anchors:", {n: anchors[n].size for n in AV_IDENT_NAMES})
    plan(len(AV_IDENT_NAMES) * len(AV_IDENT_OFFSETS) * AV_CHAIN_SEGMENTS * (1 + sum(c["n"] for c in ID_VARIANTS.values())), SEC_PER_CHAIN_SEG, "identity chains")
    for img in AV_IDENT_NAMES:
        A, prompt = anchors[img], prompts[img]
        box_ref, m_ref = face_region(img)
        for off in AV_IDENT_OFFSETS:
            cu = f"{img}#g{off}"
            runs = {"naive": run_naive_chain(off, A, prompt)}
            runs.update({v: run_gated_chain(off, cfg, A, prompt, box_ref, m_ref) for v, cfg in ID_VARIANTS.items()})
            union = np.max([m_ref] + [m for _, ms, _, _ in runs.values() for m in ms], axis=0)      # one common region for the flow metric
            for vname, (frames, masks, log, secs) in runs.items():
                own = np.max(masks, axis=0) if masks else m_ref
                row = avatar_metrics(frames, A, own, region=union)
                crops = [face_crop(f, box_ref) for f in frames]
                curve = identity_curve(crops, face_crop(A, box_ref))
                held = heldout_curve(crops, face_crop(A, box_ref))
                det, det_rate = det_identity(frames, A)
                row.update(image=cu, img=img, variant=vname, kind="chain", seconds=secs, num_frames=len(frames), face_curve=curve,
                           face_last=late_mean(curve), face_min=float(min(curve)), face_heldout=late_mean(held), face_motion=row["region_motion"],
                           face_det_identity=det, face_det_rate=det_rate, selection=log, identity_key="dino" if USE_DINO else "resnet")
                id_rows.append(row)
                id_paths[(cu, vname)] = save_clip(frames, f"ident_{len(id_paths):03d}")
                progress(f"[idents] {cu} {vname}: face DINO {row['face_last']:.3f} held-out {row['face_heldout']:.3f} motion {row['face_motion']:.3f} "
                         f"worst {row['face_min']:.3f}", secs)
            del runs
            cleanup()
    idf = pd.DataFrame(id_rows)
    show(idf.pivot_table(index=["img", "variant"], values=["face_last", "face_heldout", "face_min", "face_motion", "bg_drift_mean"],
                         aggfunc="mean", sort=False).round(3))
else:
    print("idents skipped (not in RUN_PARTS)")
