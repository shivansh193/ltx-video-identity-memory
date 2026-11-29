# --- Verdicts, plots, blind A/B sheet, report ---------------------------------------------------------------------
import matplotlib
if SMOKE_TEST:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

report = [a1_pin_beats_paste(av_rows), a2_required_pixels_only(av_rows), a3_avatar_chains(av_chain_rows)]
if fm_rows or fm_chain_rows or "facemem" in AV_RUN:
    report += [b1_face_memory(fm_rows), b2_face_memory_chains(fm_chain_rows)]
if gt_rows or "gated" in AV_RUN:
    report += [c1_gated_tracked_chains(gt_rows)]
if id_rows or "idents" in AV_RUN:
    report += [d1_new_identities_full(id_rows), d2_new_identities_memory(id_rows)]
if ad_rows or "adapt" in AV_RUN:
    report += [e1_adaptive_vs_fixed(ad_rows), e2_adaptive_vs_restart(ad_rows)]
if lg_rows or "long" in AV_RUN:
    report += [f1_long_fixed(lg_rows), f2_long_adaptive(lg_rows)]
if afr_rows or "adaptfr" in AV_RUN:
    report += [g1_fr_adaptive_vs_fixed(afr_rows), g2_fr_adaptive_vs_dino_adaptive(afr_rows)]
print("=== VERDICTS (rules fixed before the run; ltx_baseline/avatar_hypotheses.py) ===")
for h in report:
    print(f"{h['id']}  {h['verdict']:<14} {h['claim']}\n      {h['evidence']}")
n_units, n_chain = len({r["image"] for r in av_rows}), len({r["image"] for r in av_chain_rows})
n_gt = len({r["image"] for r in gt_rows})
n_id = len({r["img"] for r in id_rows})
n_fm, n_fmc = len({r["image"] for r in fm_rows}), len({r["image"] for r in fm_chain_rows})
caution = (f"\nCaution: clip units = {n_units}, chain units = {n_chain}, face-memory units = {n_fm} (chains {n_fmc}), gated chain units = {n_gt} (ONE identity, seeds are not people), new identities = {n_id} "
           "-- a pilot. Look at the clips before believing any verdict.")
print(caution)

if av_rows:
    df = pd.DataFrame(av_rows)
    means = df.groupby("variant", sort=False)[["bg_drift_mean", "changed_frac", "region_motion", "seam_ratio", "dino_late", "mask_area"]].mean().round(3)
    print("\nclip means per variant:")
    show(means)
    worst = df.assign(keep=df.apply(lambda r: r["region_motion"] / max(df[(df.image == r["image"]) & (df.variant == "plain")]["region_motion"].iloc[0], 1e-9), axis=1))
    print("worst-unit region-motion kept vs plain, per variant:")
    show(worst.groupby("variant", sort=False)["keep"].min().round(3).to_frame("worst_unit_keep"))

# ---- montage: reference | plain | paste | pin | mask ----
if montage:
    units = list(montage)
    fig, axes = plt.subplots(len(units), 5, figsize=(15, 2.6 * len(units)), squeeze=False)
    for r, u in enumerate(units):
        img = u.split("#")[0]
        shots = [("frame 0", anchors[img]), ("plain (last)", montage[u]["plain"]), ("paste (last)", montage[u]["composite"]), ("pin (last)", montage[u]["pin"])]
        for c, (t, im) in enumerate(shots):
            axes[r, c].imshow(im); axes[r, c].set_title(f"{u}: {t}" if c == 0 else t, fontsize=8); axes[r, c].axis("off")
        axes[r, 4].imshow(av_masks[u], cmap="gray", vmin=0, vmax=1); axes[r, 4].set_title(f"change mask ({mask_area(av_masks[u]):.0%})", fontsize=8); axes[r, 4].axis("off")
    plt.tight_layout(); plt.savefig(OUT_DIR / "avatar_clips.png", dpi=110); plt.show()

# ---- chains: background drift and identity over time ----
ok_chain = [r for r in av_chain_rows if "error" not in r]
if ok_chain:
    imgs = sorted({r["image"] for r in ok_chain})
    fig, axes = plt.subplots(len(imgs), 2, figsize=(11, 3.2 * len(imgs)), squeeze=False)
    for i, img in enumerate(imgs):
        for r in (x for x in ok_chain if x["image"] == img):
            t = [k / FPS for k in range(len(r["bg_curve"]))]
            axes[i, 0].plot(t, r["bg_curve"], label=r["variant"]); axes[i, 1].plot(t, r["identity_curve"], label=r["variant"])
        axes[i, 0].set_title(f"{img}: background drift (|frame - frame 0|, 0-255, outside the region)", fontsize=8)
        axes[i, 1].set_title(f"{img}: identity to the original ({ok_chain[0]['identity_key']})", fontsize=8)
        for a in axes[i]:
            a.grid(alpha=.3); a.set_xlabel("time (s)"); a.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(OUT_DIR / "avatar_chains.png", dpi=110); plt.show()

# ---- face + memory: face crops, first frame vs last frame per variant (one row per seed), and the face-identity curves of the chains ----
if fm_last:
    units = sorted({u for u, _ in fm_last if "#c" not in u})
    vnames = list(FM_CLIP_VARIANTS)
    fig, axes = plt.subplots(len(units), len(vnames) + 1, figsize=(2.3 * (len(vnames) + 1), 2.5 * len(units)), squeeze=False)
    fbox, _fm = face_region(AV_FACE_IMAGE)
    for r, u in enumerate(units):
        axes[r, 0].imshow(face_crop(anchors[AV_FACE_IMAGE], fbox)); axes[r, 0].set_title(f"{u}: frame 0", fontsize=7)
        for c, v in enumerate(vnames, start=1):
            if (u, v) in fm_last:
                row = next(x for x in fm_rows if x["image"] == u and x["variant"] == v)
                axes[r, c].imshow(face_crop(fm_last[(u, v)], fbox)); axes[r, c].set_title(f"{v}  id {row['face_late']:.2f}", fontsize=7)
    for a in axes.ravel():
        a.axis("off")
    plt.tight_layout(); plt.savefig(OUT_DIR / "avatar_face_clips.png", dpi=110); plt.show()
if fm_chain_rows:
    cunits = sorted({r["image"] for r in fm_chain_rows})
    fig, axes = plt.subplots(1, len(cunits), figsize=(5.5 * len(cunits), 3.2), squeeze=False)
    for i, cu in enumerate(cunits):
        for r in (x for x in fm_chain_rows if x["image"] == cu):
            axes[0, i].plot([k / FPS for k in range(len(r["face_curve"]))], r["face_curve"], label=r["variant"])
        axes[0, i].set_title(f"{cu}: face-crop identity to frame 0", fontsize=8); axes[0, i].grid(alpha=.3); axes[0, i].legend(fontsize=7)
        axes[0, i].set_xlabel("time (s)")
    plt.tight_layout(); plt.savefig(OUT_DIR / "avatar_face_chains.png", dpi=110); plt.show()

# ---- tracked + gated chains: face-crop identity over time, DINO (selected on) and ResNet (held out) ----
if gt_rows:
    gunits = sorted({r["image"] for r in gt_rows})
    fig, axes = plt.subplots(1, len(gunits), figsize=(5.5 * len(gunits), 3.2), squeeze=False)
    for i, cu in enumerate(gunits):
        for r in (x for x in gt_rows if x["image"] == cu):
            axes[0, i].plot([k / FPS for k in range(len(r["face_curve"]))], r["face_curve"], label=r["variant"])
        axes[0, i].set_title(f"{cu}: face-crop DINO identity", fontsize=8); axes[0, i].grid(alpha=.3); axes[0, i].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(OUT_DIR / "avatar_gated_chains.png", dpi=110); plt.show()

# ---- new identities: face-crop identity over time, mean of the chains per identity ----
if id_rows:
    inames = sorted({r["img"] for r in id_rows})
    fig, axes = plt.subplots(1, len(inames), figsize=(5.5 * len(inames), 3.2), squeeze=False)
    for i, nm in enumerate(inames):
        for v in ("naive", "base", "fixed", "gated_tracked"):
            cs = [r["face_curve"] for r in id_rows if r["img"] == nm and r["variant"] == v]
            if cs:
                axes[0, i].plot([k / FPS for k in range(len(cs[0]))], np.mean(cs, axis=0), label=v)
        axes[0, i].set_title(f"{nm}: face-crop DINO identity (mean of chains)", fontsize=8); axes[0, i].grid(alpha=.3); axes[0, i].legend(fontsize=7)
        axes[0, i].set_xlabel("time (s)")
    plt.tight_layout(); plt.savefig(OUT_DIR / "avatar_identity_chains.png", dpi=110); plt.show()

# ---- adaptive memory: strengths chosen per segment, and the long chains over time ----
if lg_rows:
    lnames = sorted({r["img"] for r in lg_rows})
    fig, axes = plt.subplots(1, len(lnames), figsize=(5.5 * len(lnames), 3.2), squeeze=False)
    for i, nm in enumerate(lnames):
        for r in (x for x in lg_rows if x["img"] == nm):
            axes[0, i].plot([k / FPS for k in range(len(r["face_curve"]))], r["face_curve"], label=r["variant"])
        axes[0, i].set_title(f"{nm}: face-crop DINO identity over {AV_LONG_SEGMENTS * AV_CHAIN_SEG_SECONDS:.0f} s", fontsize=8); axes[0, i].grid(alpha=.3)
        axes[0, i].legend(fontsize=7); axes[0, i].set_xlabel("time (s)")
    plt.tight_layout(); plt.savefig(OUT_DIR / "avatar_long_chains.png", dpi=110); plt.show()
if afr_rows:
    print("FaceNet-driven adaptive memory: strengths per segment (FaceNet drift -> strength):")
    for r in (x for x in afr_rows if x["variant"] == "adaptive_fr"):
        print("  ", r["image"], [(g["drift"], g["strength"]) for g in r["strengths"]])
if ad_rows:
    print("adaptive memory strengths per segment (drift of the hand-off face -> strength):")
    for r in (x for x in ad_rows if x["variant"] == "adaptive"):
        print("  ", r["image"], [(g["drift"], g["strength"]) for g in r["strengths"]])

# ---- blind A/B sheet: pinned vs plain per clip unit, avatar chain vs naive per chain image ----
pairs, pair_desc = [], []
for cu in sorted({u for u, _ in gt_paths}):
    if (cu, "gated_tracked") in gt_paths and (cu, "fixed") in gt_paths:
        pairs.append((gt_paths[(cu, "gated_tracked")], gt_paths[(cu, "fixed")])); pair_desc.append(f"gated chain {cu}: gated_tracked vs fixed")
for cu in sorted({u for u, _ in id_paths}):
    if (cu, "gated_tracked") in id_paths and (cu, "naive") in id_paths:
        pairs.append((id_paths[(cu, "gated_tracked")], id_paths[(cu, "naive")])); pair_desc.append(f"identity chain {cu}: full method vs naive")
for u in sorted({u for u, _ in fm_paths if "#c" not in u})[:2]:
    if (u, "past1.0") in fm_paths and (u, "base") in fm_paths:
        pairs.append((fm_paths[(u, "past1.0")], fm_paths[(u, "base")])); pair_desc.append(f"face clip {u}: past1.0 memory vs no memory")
for cu in sorted({u for u, _ in fm_paths if "#c" in u}):
    if (cu, "past1.0") in fm_paths and (cu, "base") in fm_paths:
        pairs.append((fm_paths[(cu, "past1.0")], fm_paths[(cu, "base")])); pair_desc.append(f"face chain {cu}: past1.0 memory vs no memory")
for img, seed in AV_UNITS[:2]:
    u = uid(img, seed)
    if (u, "pin") in clip_paths and (u, "plain") in clip_paths:
        pairs.append((clip_paths[(u, "pin")], clip_paths[(u, "plain")])); pair_desc.append(f"clip {u}: pin vs plain")
for img in AV_CHAIN_IMAGES:
    if (img, "avatar_pin") in chain_paths and (img, "naive") in chain_paths:
        pairs.append((chain_paths[(img, "avatar_pin")], chain_paths[(img, "naive")])); pair_desc.append(f"chain {img}: avatar_pin vs naive")
if pairs:
    write_blind_rating_sheet(OUT_DIR / "human_rating_sheet.csv", pairs)
    (OUT_DIR / "human_rating_pairs.txt").write_text("\n".join(f"{i}: {d}" for i, d in enumerate(pair_desc)), encoding="utf-8")
    print(f"\nblind A/B sheet: {OUT_DIR / 'human_rating_sheet.csv'} ({len(pairs)} pairs). Rate BEFORE opening *_KEY.csv; human_rating_pairs.txt names the "
          "variants -- read it afterwards.")

# ---- save ----
def _clean(rows):
    return [{k: v for k, v in r.items() if not isinstance(v, np.ndarray)} for r in rows]


suffix = "_smoke" if SMOKE_TEST else ""
results = {"meta": {"smoke": SMOKE_TEST, "quick": QUICK, "model": MODEL_CFG.get("label"), "steps": NUM_STEPS, "fps": FPS,
                    "resolution": f"{IMG_W}x{IMG_H}", "threshold": AV_THRESH, "units": n_units, "chain_units": n_chain,
                    "identity": "dino" if USE_DINO else "resnet", "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"},
           "clips": _clean(av_rows), "chains": _clean(av_chain_rows), "face_clips": _clean(fm_rows), "face_chains": _clean(fm_chain_rows), "gated_chains": _clean(gt_rows), "naive_chains": _clean(nv_rows), "identity_chains": _clean(id_rows), "adapt_chains": _clean(ad_rows), "long_chains": _clean(lg_rows), "adaptfr_chains": _clean(afr_rows),
           "verdicts": report}
with open(f"avatar_results{suffix}.json", "w", encoding="utf-8") as fh:
    json.dump(results, fh, default=lambda o: float(o) if hasattr(o, "__float__") else str(o))
Path(f"avatar_REPORT{suffix}.md").write_text(
    "# Avatar mode: verdicts\n\n" + format_report(report) + "\n" + caution + "\n", encoding="utf-8")
print(f"\nwrote avatar_results{suffix}.json and avatar_REPORT{suffix}.md")
