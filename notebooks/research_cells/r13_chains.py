# --- R4: feedback-driven memory over chains ---------------------------------------------------------
# Every policy runs through the same loop (ltx_baseline/memory_policy.run_policy_chain); policies differ ONLY in the
# memory items they hand the generator for each segment:
#   naive         no memory                                      anchor_fixed   original image, fixed strength
#   anchor_prev   + previous segment's frame, decaying strength  keepall       original + most recent keyframe, fixed (the NaiveRAG-style control)
#   controller    original image, strength set by a drift-triggered PI controller (backs off if motion collapses)
#   hippo         keyframe bank: salience decay, benefit-gated reinforcement, forgetting, consolidation; strength = salience
#   +release50 / +damp   anchor_fixed with the R1 / R2 modulators, declared up front (not picked after seeing results)
from ltx_baseline.eval_dino import _embed_dino, dino_similarity_curve
from ltx_baseline.eval_features import _embed as _embed_resnet, anchor_similarity_curve
from ltx_baseline.longvideo import sharpness
from ltx_baseline.memory_eval import late_mean
from ltx_baseline.metrics import temporal_consistency_score

SEG_N = frames_for(CHAIN_SEG_SECONDS)
SEG_P = placements(SEG_N, PLACEMENT_OFFSET)
SEG_SHAPE = latent_token_shape(pipe, SEG_N, IMG_H, IMG_W)
TOTAL_N = SEG_N + (CHAIN_SEGMENTS - 1) * (SEG_N - 1)
CHAIN_UNITS = [(img, SEEDS[0]) for img in RES_IMAGES[:N_CHAIN_UNIT_IMAGES]]

try:
    _embed_dino([anchors[RES_IMAGES[0]]])
    USE_DINO = True
except Exception as e:  # noqa: BLE001 - offline / no weights: fall back to ResNet18 everywhere in the chain cell
    USE_DINO = False
    print(f"DINOv2 unavailable ({type(e).__name__}); chains use ResNet18 identity")


def embed_fn(img):
    return (_embed_dino([img])[0] if USE_DINO else _embed_resnet([img])[0]).cpu().numpy()


def curve_fn(frames, ref):
    return dino_similarity_curve(frames, ref) if USE_DINO else anchor_similarity_curve(frames, ref)["per_frame_anchor_sim"]


def sim_fn(frames, anchor):
    return late_mean(curve_fn(frames, anchor))


def motion_fn(frames):
    return temporal_consistency_score(frames)["flow_mag_mean"]


def make_gen_fn(img, mod_kwargs):
    def gen_fn(handoff, items, seed, segment):
        memi = [MemoryItem(im, SEG_P[pos], float(st)) for im, pos, st in items]
        ne = n_extra(memi)
        if mod_kwargs and ne > 0:
            with MemoryModulator(cpipe, ne, NUM_STEPS, shape=SEG_SHAPE, **mod_kwargs):
                frames, _ = gen(handoff, memi, prompts[img], seed, SEG_N)
        else:
            frames, _ = gen(handoff, memi, prompts[img], seed, SEG_N)
        return frames
    return gen_fn


chain_rows, chain_clips = [], {}
VARIANTS = {k: dict(kind=k, mod=None) for k in CHAIN_KINDS}
VARIANTS.update(CHAIN_MODULATED)
if "chains" in RUN_PARTS:
    plan(len(CHAIN_UNITS) * len(VARIANTS), SEC_PER_CHAIN * CHAIN_SEGMENTS / 4, "R4 chains")      # ~105 s per 4-segment chain
    print(f"each chain: {CHAIN_SEGMENTS} segments x {SEG_N} frames = {TOTAL_N} frames ({TOTAL_N / FPS:.1f}s); "
          f"variants: {list(VARIANTS)}")
    for img, seed in CHAIN_UNITS:
        for label, spec in VARIANTS.items():
            cv = ChainVariant(spec["kind"], s=CHAIN_BASE_STRENGTH, positions=CHAIN_POSITIONS, name=label)
            try:
                out = run_policy_chain(cv, gen_fn=make_gen_fn(img, spec["mod"]), embed_fn=embed_fn, sim_fn=sim_fn,
                                       motion_fn=motion_fn, anchor=anchors[img], n_segments=CHAIN_SEGMENTS, seed=seed,
                                       sharp_fn=sharpness)
            except torch.cuda.OutOfMemoryError:
                cleanup()
                chain_rows.append({"image": uid(img, seed), "img": img, "seed": seed, "variant": label, "kind": "chain", "error": "OOM"})
                continue
            frames, bounds = [], []
            for si, seg in enumerate(out["segments"]):
                bounds.append(len(frames))
                frames.extend(seg if si == 0 else seg[1:])
            flow = temporal_consistency_score(frames)
            curve = curve_fn(frames, anchors[img])
            row = {"image": uid(img, seed), "img": img, "seed": seed, "variant": label, "policy": spec["kind"], "kind": "chain",
                   "num_frames": len(frames), "motion": flow["flow_mag_mean"], "flow_cv": flow["flow_cv"],
                   "seam_ratio": boundary_jump_ratio(flow["per_step_flow_mag"], bounds) if len(bounds) > 1 else None,
                   "identity_curve": curve, "identity_key": "dino" if USE_DINO else "resnet",
                   "records": out["records"], "bank": out["bank"]}
            row["dino_last" if USE_DINO else "res_last"] = late_mean(curve)
            row["identity_min"] = float(min(curve))
            chain_rows.append(row)
            chain_clips[(uid(img, seed), label)] = save_clip(frames, f"chain_{len(chain_clips):03d}")      # on disk, not in RAM
            seam = row["seam_ratio"]
            print(f"[{img}] {label:24} identity(last) {late_mean(curve):.3f} | min {min(curve):.3f} | motion {row['motion']:.2f}px"
                  + (f" | seam x{seam:.2f}" if seam is not None else ""))
    if chain_rows:
        keycol = "dino_last" if USE_DINO else "res_last"
        t = pd.DataFrame([r for r in chain_rows if "error" not in r])[["image", "variant", keycol, "identity_min", "motion", "flow_cv", "seam_ratio"]].round(3)
        show(t)
else:
    print("R4 skipped (not in RUN_PARTS)")
