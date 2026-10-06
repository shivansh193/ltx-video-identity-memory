# --- Experiment 8: long video via anchor-gated chaining --------------------------------------
# Three ways to get the same total length from ONE image:
#   single   - one long generation (the Experiment-2 approach)
#   naive    - chain segments, each conditioned on the previous last frame, N=1 (compounds errors)
#   gated    - chain with per-segment best-of-N scored on identity drift vs. the ORIGINAL image
#              (anchor_sim_min) + flow_cv + feat_sim_min under the motion gate, and the sharpest of the
#              last frames as handoff
# Compared on: identity drift (similarity to the anchor over time), seam pops, jitter, and the
# held-out DINOv2 score.
from ltx_baseline.longvideo import boundary_jump_ratio, chain_segments

exp8_records = []
if RUN_EXPERIMENTS["exp8_chaining"]:
    seg_n = frames_for(CHAIN_SEGMENT_SECONDS)

    def _gen(image, prompt, seed):
        return timed_generate(image, prompt, seed, seg_n)[0]

    def _met(frames, anchor):
        return slim(clip_metrics(frames, anchor))

    prompts = [EXP2_PROMPT] * CHAIN_SEGMENTS
    chains = {
        "gated": chain_segments(_gen, _met, cond_image, prompts, candidates_per_segment=CHAIN_CANDIDATES, base_seed=SEED),
        "naive": chain_segments(_gen, _met, cond_image, prompts, candidates_per_segment=1, base_seed=SEED, handoff_window=1),
    }
    total = len(chains["gated"].frames)
    single_frames, single_secs = timed_generate(cond_image, EXP2_PROMPT, SEED, total)
    clips8 = {"single": (single_frames, [0]), **{k: (c.frames, c.boundaries) for k, c in chains.items()}}
    for name, (frames, bounds) in clips8.items():
        m = clip_metrics(frames, cond_image, with_dino=True)
        rec = {"experiment": "8_chaining", "variant": name, "num_frames": len(frames),
               "seam_jump_ratio": boundary_jump_ratio(m["per_step_flow_mag"], bounds),
               "degenerate": looks_degenerate(frames), "output_path": save_clip(frames, f"exp8_{name}"),
               "segments": [{k: v for k, v in s.items() if k != "metrics"} for s in chains[name].segments] if name in chains else None,
               "boundaries": bounds, **{k: v for k, v in m.items() if k not in ("per_step_feat_sim", "n_pairs")}}
        exp8_records.append(rec)
    print(f"{'variant':8} {'frames':>6} {'anchor_last':>11} {'anchor_min':>10} {'flow_cv':>8} {'seam x':>7} {'DINO subj':>10}")
    for r in exp8_records:
        seam = f"{r['seam_jump_ratio']:.2f}" if r["seam_jump_ratio"] is not None else "  n/a"
        print(f"{r['variant']:8} {r['num_frames']:6d} {r['anchor_sim_last']:11.3f} {r['anchor_sim_min']:10.3f} "
              f"{r['flow_cv']:8.3f} {seam:>7} {r.get('dino_subject_consistency', float('nan')):10.4f}")
else:
    print("exp8 disabled")
