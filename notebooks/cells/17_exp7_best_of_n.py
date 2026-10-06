# --- Experiment 7: verifier-gated best-of-N --------------------------------------------
# N seeds per prompt; pick one with the MOTION-GATED consistency verifier (selection.py), using
# only ResNet18 + optical-flow metrics. Then judge the pick on a metric the selector never saw
# (DINOv2 subject consistency) and export a blind A/B sheet for humans -- selecting on metric A
# and reporting metric A would be circular. Cost = N generations, no extra training.
from ltx_baseline.selection import Candidate, select_best, write_blind_rating_sheet

exp7_records, _pairs = [], []
if RUN_EXPERIMENTS["exp7_best_of_n"]:
    n = frames_for(3.0)
    for pname, prompt in {"motion": EXP2_PROMPT, "calm": PROMPTS["medium"]}.items():
        cands, clips = [], []
        for i in range(BEST_OF_N):
            seed = SEED + i
            frames, secs = timed_generate(cond_image, prompt, seed, n)
            cands.append(Candidate(index=i, seed=seed, metrics=clip_metrics(frames, cond_image, with_dino=True),
                                   meta={"secs": secs, "path": save_clip(frames, f"exp7_{pname}_seed{seed}")}))
            clips.append(frames)
        best, scores = select_best(cands)
        dino = [c.metrics.get("dino_subject_consistency") for c in cands]
        have_dino = all(d is not None for d in dino)
        rec = {"experiment": "7_best_of_n", "prompt_label": pname, "n": BEST_OF_N, "selected_seed": cands[best].seed,
               "selected_index": best, "scores": [None if s == float("-inf") else round(s, 3) for s in scores],
               "candidates": [{"seed": c.seed, "path": c.meta["path"], **slim(c.metrics)} for c in cands],
               "heldout_dino_selected": dino[best] if have_dino else None,
               "heldout_dino_mean": float(np.mean(dino)) if have_dino else None,
               "heldout_dino_default_seed": dino[0] if have_dino else None}
        exp7_records.append(rec)
        _pairs += [(cands[best].meta["path"], c.meta["path"]) for j, c in enumerate(cands) if j != best]
        sel = cands[best].metrics
        print(f"[{pname:6}] picked seed {cands[best].seed}  (motion {sel['flow_mag_mean']:.3f}px, flow_cv {sel['flow_cv']:.3f}, "
              f"feat_min {sel['feat_sim_min']:.3f})")
        if have_dino:
            print(f"          held-out DINOv2 subject consistency: selected {dino[best]:.4f} vs mean {np.mean(dino):.4f} "
                  f"vs default-seed {dino[0]:.4f}   (held-out: the selector never used DINO)")
        else:
            print("          DINOv2 held-out metric unavailable (no network?) -> rely on the human sheet")
    if _pairs:
        write_blind_rating_sheet(OUT_DIR / "human_rating_sheet.csv", _pairs)
        print(f"\nblind A/B sheet -> {OUT_DIR / 'human_rating_sheet.csv'}  (key kept separately in *_KEY.csv; "
              f"fill the 'preferred' column A/B/tie WITHOUT opening the key)")
else:
    print("exp7 disabled")
