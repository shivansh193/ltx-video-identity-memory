# --- Adaptive memory, the restart baseline, and long chains (parts "adapt" and "long") -----------------------------------------------
# What the replication on two other people showed: always-on memory helps a lot where naive chaining drifts and little where it barely does, and
# the full method costs face motion on the person who barely drifts. Two things are tested here, with the rules fixed before the run (E1, E2, F1, F2):
#   adaptive : the memory strength of each segment is set from how far the HAND-OFF face has drifted from the reference
#              (adaptive_strength: 0 below 0.10 drift, 1 from 0.30). No extra generations, unlike best-of-N.
#   restart  : the trivial alternative: every segment starts again from the reference photo with its own seed (perfect identity, jump cuts).
# "long" repeats naive / fixed / adaptive at AV_LONG_SEGMENTS segments (24 s) to see whether memory still holds the face well beyond 12 s.
# All variants of a chain share the per-segment seeds, the face box and the region used for the motion metric. Scored with DINOv2, the held-out
# ResNet18, FaceNet (a face-recognition model, when it can be loaded) and a seam-jump ratio.
import subprocess
import sys

from ltx_baseline.avatar import FR_ADAPT_D0, FR_ADAPT_D1, adaptive_strength, seam_jump_ratio
from ltx_baseline.avatar_hypotheses import (e1_adaptive_vs_fixed, e2_adaptive_vs_restart, f1_long_fixed, f2_long_adaptive,
                                             g1_fr_adaptive_vs_fixed, g2_fr_adaptive_vs_dino_adaptive)
from ltx_baseline.eval_face import fr_similarity_curve, load_facenet

ad_rows, lg_rows, afr_rows, ad_paths = [], [], [], {}
AD_VARIANTS = ["naive", "restart", "fixed", "adaptive"]
LONG_VARIANTS = ["naive", "fixed", "adaptive"]
AFR_VARIANTS = ["fixed", "adaptive", "adaptive_fr"]      # part "adaptfr": the FaceNet-driven controller next to always-on and the DINOv2-driven one
FR_EMBED = None
if ("adapt" in AV_RUN or "long" in AV_RUN or "adaptfr" in AV_RUN) and not SMOKE_TEST:
    try:
        import facenet_pytorch  # noqa: F401
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "facenet-pytorch"], check=False)
    FR_EMBED = load_facenet()
    print("FaceNet face-recognition metric:", "on" if FR_EMBED is not None else "unavailable (rows keep DINOv2 / ResNet18 only)")
    if "adaptfr" in AV_RUN and FR_EMBED is None:
        raise RuntimeError("part 'adaptfr' drives the memory strength from FaceNet; facenet-pytorch or its weights could not be loaded")
elif "adaptfr" in AV_RUN:
    def FR_EMBED(images):       # smoke only: a pixel stand-in for FaceNet so the whole path runs on random weights (says nothing about faces)
        v = np.stack([np.asarray(im.convert("L").resize((12, 12)), dtype=np.float64).ravel() for im in images])
        v = v - v.mean(axis=1, keepdims=True)
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


def run_chain2(kind, off, A, prompt, box_ref, m_ref, n_seg):
    """One chain of n_seg segments. kind: naive | restart | fixed | adaptive | adaptive_fr. -> frames, seam boundaries, per-segment log, seconds."""
    handoff, frames_all, bounds, log, secs_total = A, [], [], [], 0.0
    ref_crop = face_crop(A, box_ref)
    for s in range(n_seg):
        start = A if kind == "restart" else handoff
        drift = 0.0
        if kind == "fixed":
            sigma = 1.0
        elif kind == "adaptive":
            drift = 1.0 - identity_curve([face_crop(handoff, box_ref)], ref_crop)[0]       # how far the hand-off face has already drifted
            sigma = adaptive_strength(drift)
        elif kind == "adaptive_fr":
            drift = 1.0 - fr_similarity_curve(FR_EMBED, [face_crop(handoff, box_ref)], ref_crop)[0]       # the same controller, driven by FaceNet
            sigma = adaptive_strength(drift, FR_ADAPT_D0, FR_ADAPT_D1)
        else:
            sigma = 0.0
        items = mem_items(A, CHAIN_SEG_N, "early", sigma) if sigma > 0 else []
        draft, secs = gen(start, items, prompt, SEED + off + s, CHAIN_SEG_N)                 # same seed per segment in every variant
        secs_total += secs
        seg = draft if kind == "naive" else composite(draft, A, m_ref)
        if s > 0:
            bounds.append(len(frames_all))                                                   # index of the first frame after the seam
        frames_all.extend(seg if (s == 0 or kind == "restart") else seg[1:])
        handoff = seg[-1]
        log.append({"segment": s, "drift": round(float(drift), 3), "strength": round(float(sigma), 3)})
        del draft
        cleanup()
    return frames_all, bounds, log, secs_total


def score_chain2(frames, bounds, log, secs, cu, img, vname, A, box_ref, m_ref, kind_label):
    crops = [face_crop(f, box_ref) for f in frames]
    ref_crop = face_crop(A, box_ref)
    curve = identity_curve(crops, ref_crop)
    held = heldout_curve(crops, ref_crop)
    row = avatar_metrics(frames, A, m_ref, region=m_ref)
    row.update(image=cu, img=img, variant=vname, kind=kind_label, seconds=secs, num_frames=len(frames), face_curve=curve, face_last=late_mean(curve),
               face_min=float(min(curve)), face_heldout=late_mean(held), face_motion=row["region_motion"], jump_ratio=seam_jump_ratio(crops, bounds),
               strengths=log, identity_key="dino" if USE_DINO else "resnet")
    if FR_EMBED is not None:
        fr = fr_similarity_curve(FR_EMBED, crops, ref_crop)
        row.update(fr_last=late_mean(fr), fr_min=float(min(fr)))
    return row


def _ensure_anchor(name):
    if name not in anchors:
        anchors[name] = load_identity(name)
        prompts[name] = AV_PROMPTS[name]


if "adapt" in AV_RUN:
    for _n in AV_ADAPT_IDENTS:
        _ensure_anchor(_n)
    plan(len(AV_ADAPT_IDENTS) * len(AV_ADAPT_OFFSETS) * len(AD_VARIANTS) * AV_CHAIN_SEGMENTS, SEC_PER_CHAIN_SEG, "adaptive-memory chains")
    for img in AV_ADAPT_IDENTS:
        A, prompt = anchors[img], prompts[img]
        box_ref, m_ref = face_region(img)
        for off in AV_ADAPT_OFFSETS:
            cu = f"{img}#g{off}"
            for vname in AD_VARIANTS:
                frames, bounds, log, secs = run_chain2(vname, off, A, prompt, box_ref, m_ref, AV_CHAIN_SEGMENTS)
                row = score_chain2(frames, bounds, log, secs, cu, img, vname, A, box_ref, m_ref, "chain")
                ad_rows.append(row)
                ad_paths[(cu, vname)] = save_clip(frames, f"adapt_{len(ad_paths):03d}")
                progress(f"[adapt] {cu} {vname}: DINO {row['face_last']:.3f} held-out {row['face_heldout']:.3f} motion {row['face_motion']:.3f} "
                         f"seam x{row['jump_ratio']:.2f}" + (f" FR {row['fr_last']:.3f}" if "fr_last" in row else "")
                         + (f" strengths {[g['strength'] for g in log]}" if vname == "adaptive" else ""), secs)
                del frames
            cleanup()
    adf = pd.DataFrame(ad_rows)
    show(adf.pivot_table(index=["img", "variant"], values=["face_last", "face_min", "face_heldout", "face_motion", "jump_ratio"], aggfunc="mean", sort=False).round(3))
else:
    print("adapt skipped (not in RUN_PARTS)")

if "adaptfr" in AV_RUN:
    for _n in AV_ADAPT_IDENTS:
        _ensure_anchor(_n)
    plan(len(AV_ADAPT_IDENTS) * len(AV_ADAPT_OFFSETS) * len(AFR_VARIANTS) * AV_CHAIN_SEGMENTS, SEC_PER_CHAIN_SEG, "FaceNet-driven adaptive chains")
    for img in AV_ADAPT_IDENTS:
        A, prompt = anchors[img], prompts[img]
        box_ref, m_ref = face_region(img)
        for off in AV_ADAPT_OFFSETS:
            cu = f"{img}#g{off}"
            for vname in AFR_VARIANTS:
                frames, bounds, log, secs = run_chain2(vname, off, A, prompt, box_ref, m_ref, AV_CHAIN_SEGMENTS)
                row = score_chain2(frames, bounds, log, secs, cu, img, vname, A, box_ref, m_ref, "chain")
                afr_rows.append(row)
                ad_paths[(cu + "-afr", vname)] = save_clip(frames, f"adaptfr_{len(ad_paths):03d}")
                progress(f"[adaptfr] {cu} {vname}: DINO {row['face_last']:.3f} FR {row['fr_last']:.3f} motion {row['face_motion']:.3f} "
                         f"seam x{row['jump_ratio']:.2f}" + (f" strengths {[g['strength'] for g in log]}" if vname.startswith("adaptive") else ""), secs)
                del frames
            cleanup()
    show(pd.DataFrame(afr_rows).pivot_table(index=["img", "variant"], values=["fr_last", "face_last", "face_motion", "jump_ratio"], aggfunc="mean", sort=False).round(3))
else:
    print("adaptfr skipped (not in RUN_PARTS)")

if "long" in AV_RUN:
    for _n in AV_ADAPT_IDENTS:
        _ensure_anchor(_n)
    plan(len(AV_ADAPT_IDENTS) * len(LONG_VARIANTS) * AV_LONG_SEGMENTS, SEC_PER_CHAIN_SEG, "long chains")
    for img in AV_ADAPT_IDENTS:
        A, prompt = anchors[img], prompts[img]
        box_ref, m_ref = face_region(img)
        cu = f"{img}#g{AV_LONG_OFFSET}"
        for vname in LONG_VARIANTS:
            frames, bounds, log, secs = run_chain2(vname, AV_LONG_OFFSET, A, prompt, box_ref, m_ref, AV_LONG_SEGMENTS)
            row = score_chain2(frames, bounds, log, secs, cu, img, vname, A, box_ref, m_ref, "long")
            lg_rows.append(row)
            ad_paths[(cu + "-long", vname)] = save_clip(frames, f"long_{len(ad_paths):03d}")
            progress(f"[long] {cu} {vname}: DINO {row['face_last']:.3f} worst {row['face_min']:.3f} motion {row['face_motion']:.3f}"
                     + (f" FR {row['fr_last']:.3f}" if "fr_last" in row else ""), secs)
            del frames
        cleanup()
    show(pd.DataFrame(lg_rows).pivot_table(index=["img", "variant"], values=["face_last", "face_min", "face_heldout", "face_motion"], aggfunc="mean", sort=False).round(3))
else:
    print("long skipped (not in RUN_PARTS)")
