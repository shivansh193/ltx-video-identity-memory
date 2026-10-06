# Memory in LTX-Video: where, how strongly, and how loudly?

**Question.** Chained image-to-video forgets: each segment sees only one handoff frame, so errors in that frame compound. LTX-Video's condition pipeline already ships memory primitives — *extra memory tokens with their own temporal coordinate, and a per-token strength (noise level)* — but nobody has told the model that frames outside the clip are memory. **Does a model that was never trained for out-of-window memory use it, and how should we place and weight it?**

| | Question | Lever (all native to `LTXConditionPipeline`, training-free) |
|---|---|---|
| **D1** | *Where* should memory live — before the clip, right after the start, mid, at the end, or after the clip? | `frame_index` of a memory token (coordinate in pixel frames; −12 = 12 frames *before* the clip) |
| **D2** | *How strongly* — and does it help to let the model correct the memory? | `strength` s: memory starts at noise level 1−s and is denoised with the rest. Also: age-decayed strength for older memories |
| **D3** | *How loudly* — can we amplify or damp the memory at sampling time? | **Memory guidance**: `v = v_without + w·(v_with − v_without)` (a second forward pass with the memory tokens removed) |
| **D6** | *Control:* is memory better than simply giving a single pass a longer reach? | `frame_rate` rescales the time axis of the positional encoding (positional interpolation) |

## Experimental design (and why)
1. **Drift-recovery probe** (one segment per condition, ~20 s each). The handoff frame is a *simulated-degraded* copy **B** of a clean anchor **A** (blur, desaturation, dimming, shift). With no memory the clip should follow B; if memory works it should move back toward A. The memory token is A itself. This isolates "does the model *use* the token" from compounding effects. Grid: 5 placements × strengths, plus controls: no memory, and the pipeline's own anti-copy knob `image_cond_noise_scale` ∈ {0, 0.15 (default), 0.3} — the strongest simple alternative.
2. **Memory guidance** on the best probe configurations.
3. **Chains** (4 × 3 s) with *real* drift: none / anchor memory / anchor + previous-segment memory (fixed vs age-decayed strength) / guided.
4. **D6 control:** single-pass 12 s clips with native vs interpolated positions, against the chains.

## Evaluation (what protects us from fooling ourselves)
* Similarity to the **anchor** in two feature families (ResNet18, DINOv2) over the last quarter of frames, and similarity to the degraded handoff (how much the clip *copies* it).
* **Normalised recovery** = (sim − sim_none)/(1 − sim_none): 0 = no better than no memory, 1 = fully back to the anchor.
* **Motion retention** = motion / motion_none. A clip that freezes on the anchor scores perfect similarity, so the "best" config must keep ≥ 70 % of baseline motion.
* Paired by image: mean delta and *k of N images improved* — not p-values with N ≈ 2–3.
* A **blind A/B sheet** for human judgement (best-memory vs no-memory), key stored separately.

## Honest status
Everything here is **unit-tested against the real diffusers pipeline with tiny random weights** (coordinates, strengths, token counts, guidance algebra) but **has never run on real LTX weights**. Results may well be negative (the 2B distilled model may ignore or be confused by out-of-window tokens) — a clean negative characterisation is still a result.

**Run `SMOKE_TEST = True` first** (minutes, tiny random model, whole notebook) to validate the environment and every cell, then `False`. `QUICK = True` roughly halves the real run.
