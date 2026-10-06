# Roadmap, novelty positioning, and what is (not) proven

*Last updated 2026-10-07. Written to be safe to present from: every claim is tagged with the evidence behind it.*

## 0. Evidence levels used below

| Tag | Meaning |
|---|---|
| **RAN** | executed on a real GPU, numbers in `results/` |
| **TESTED** | unit/integration-tested on CPU (and a small CUDA check) against the *real* diffusers 0.40.0 pipeline code with tiny random weights — proves the code runs and the hooks fire, **not** that video improves |
| **VERIFIED-OFFLINE** | checked against real checkpoint headers/configs on the `meta` device (no weights downloaded) |
| **UNRUN** | written, never executed on real weights |

## 1. Target model (correction)

Earlier notes said "13B". The intended next model is **LTX-2 19B** (14B video + 5B audio stream, Gemma 3 12B text encoder, `LTX2ImageToVideoPipeline`). Consequences:

* **Kaggle T4 (16 GB, ~30 GB RAM)** → stays on LTX-Video **2B distilled** (the only configuration that has actually run: runs 1–2). LTX-2's text encoder alone is ~45 GB on disk.
* **College GPU** → LTX-2 19B via `ACTIVE_MODEL = "ltx2_19b_distilled"` / `"ltx2_19b_dev"`. **VERIFIED-OFFLINE**: all five diffusers components (transformer 18.876 B, VAE, audio VAE, connectors, vocoder) match the installed diffusers' parameter names and shapes for `Lightricks/LTX-2` and `rootonchair/LTX-2-19b-distilled` (`scripts/verify_ltx2_repo.py`). The generate adapter's kwargs are checked against the real `LTX2ImageToVideoPipeline.__call__` signature. **UNRUN** on weights; bf16 + sequential offload per the diffusers docs.
* LTX-2.3 (22B) and 2.5 exist; we did not target them.
* The earlier LTX-Video 13B work (`13b_distilled`, `13b_dev` configs, key-mapping verification) is kept as a valid mid-size option, but it is **not** the 19B model.

## 2. What was added after the first two real runs

Motivated by the run-1/2 findings: prompt length is free; the 2B model **freezes** on calm prompts; consistency metrics were never validated.

| # | Addition | Idea it adapts | Our delta | Evidence |
|---|---|---|---|---|
| 5a | **Low-pass conditioning schedule** (`LowPassConditioning`) | Adaptive Low-Pass Guidance, CVPR 2026 — blur the I2V condition early so the model doesn't copy the image | Re-implemented for LTX's *pinned-latent-frame-0* conditioning via `latents=` + `callback_on_step_end`; annealed to the exact true image so frame 0 is untouched; identical noise stream to baseline for clean A/B | TESTED (zero-blur ≡ baseline bit-for-bit; ends on sharp latent; doesn't consume the noise RNG; works fp16 + CPU-offload on CUDA). UNRUN for effect |
| 5b | **Motion-aware prompt expansion** | prompt-rewriting literature (VPO, RAPO++, …); LTX prompting guidance | Rule-based, no model: detects existing motion cues, otherwise injects an *active* motion + camera clause; never asks for stillness. Also exposes a flaw in our own earlier template expander (it could pick "a static locked-off frame") | TESTED. UNRUN for effect |
| 6 | **Temporal-variance guidance** (`TemporalVarianceGuidance`) | FlowMo, NeurIPS 2025 — reduce patch-wise temporal variance of the model's own predictions | Implemented from the paper's *abstract only* (we couldn't read the full text — treat as "FlowMo-inspired", not a reproduction). Adapted to I2V (conditioned frame excluded), few-step distilled schedule (first K steps), fp16-safe normalised gradient step with automatic fallback to the unguided step | TESTED (runs inside the real pipeline; loss decreases on guided steps; backward pass works fp16 + CPU-offload on CUDA). UNRUN for effect |
| 7 | **Motion-gated best-of-N verifier** | Video-T1 (ICCV 2025) test-time scaling with verifiers | A naive "most consistent wins" rule selects *frozen* clips; we gate on motion first (relative + absolute floor), then rank-normalise `feat_sim_min`, `flow_cv` (and `anchor_sim_min` for chains). Judged on a **held-out** DINOv2 metric + a **blind human A/B sheet** because selecting and scoring on the same metric is circular | TESTED. UNRUN for effect |
| 8 | **Anchor-gated chaining** for long video | chained I2V is a known baseline; Diff-VF/FreeSpec/FreeLong/RIFLEx are single-pass long-video methods | Per-segment best-of-N whose score includes *identity drift vs. the original image* (not the previous segment), plus sharpest-of-last-k handoff; compared with naive chaining and single-shot, using an **anchor-similarity curve** and a seam-pop ratio | TESTED (orchestration with fakes + the real pipeline in the smoke run). UNRUN for effect |
| — | **Anchor-similarity & DINOv2 metrics**; motion floor | VBench subject-consistency | consecutive-frame metrics can't see slow identity drift; anchor similarity can | TESTED |
| — | **Notebook = tested package** (`scripts/build_notebook.py`), **`SMOKE_TEST`** mode, guard tests | — | the notebook embeds the exact files the unit tests run; `SMOKE_TEST=True` runs all 8 experiments on a tiny random pipeline in minutes — run it first on Kaggle | TESTED (`tests/test_notebook_smoke.py`) |

### Memory study (added after choosing D1 / D2 / D3 / D6)
Focus narrowed to **memory for chained image-to-video** (`ltxv_memory_study.ipynb`). Design: LTX-Video's `LTXConditionPipeline` accepts conditions at arbitrary `frame_index`; a single image at `frame_index != 0` becomes *extra tokens* with their own coordinates and per-token strength. Verified against diffusers 0.40.0 source and tests: coordinates = `frame_index / fps`, no negative wrapping (so `-12` is 12 frames *before* the clip and `N+12` after it), tokens are only denoised when `t/1000 < 1 - strength`, and `image_cond_noise_scale` (default 0.15) noises hard-conditioned latents every step. The pipeline's `frame_rate` argument only rescales those coordinates, which is what the D6 time-axis control uses.

* **Probe**: handoff = degraded copy of the anchor; memory = the clean anchor. Recovery is normalised against the same image with no memory; a motion floor (70 % of baseline motion) rejects configurations that "recover" by freezing. A conditioning-noise sweep is the strongest simple alternative baseline.
* **Not claimed**: that memory helps (unrun on real weights), that simulated drift equals real drift (chains use real drift for that reason), or novelty beyond the gap statement — StoryMem, FramePack and Context-as-Memory are related; ours is training-free and uses LTX's native tokens.
* **Open risks**: out-of-window tokens may be ignored or harmful in 2B-distilled (a legitimate negative result); memory guidance costs +1 forward per step; 2 probe images / 1 chain image / 1 seed is a pilot, not a significance test.
* Audio is deferred.

### Honest novelty statement
We did **not** do a systematic literature search. What we can say: *to our knowledge* we did not find these specific adaptations evaluated on LTX-Video image-to-video, on a few-step distilled model, or combined as a "measure → select → intervene" loop with a motion-gated, held-out-validated verifier. That is a gap statement, not a novelty proof. The ideas themselves are borrowed; the contribution would be (a) the adaptations, (b) the motion-gate insight (a consistency verifier is gameable by frozen video), (c) identity-drift-vs-anchor as the long-video metric, and (d) whether any of it actually works — which is what the Kaggle run will tell us.

### Ideas we looked at and did *not* build
* FLEX / "Train Short, Inference Long": autoregressive models only — not applicable to LTX.
* Diff-VF, FreeSpec, FreeLong, RIFLEx: single-pass long-video methods for bidirectional DiTs; plausible next step but each needs model-specific RoPE/attention surgery we can't validate without GPU time.
* TeaCache / sparse attention: speed, not our two research questions.
* Training or fine-tuning anything.

## 3. Run plan

1. **Kaggle, now** (T4, internet on): run the notebook with `SMOKE_TEST = True` first (minutes) → then `False`. Estimate ≈ 30–40 min (≈25 min of generation + model load; never timed). Everything unrun above gets its first real data. Copy `results.json` to `results/run3_<date>_2b_distilled.json`, then `python scripts/compare_runs.py --out results/comparison.md`.
2. **Read results against `notebooks/cells/22_failure_analysis.md`** — it lists, per experiment, what success *and* the confound look like. Likeliest honest outcomes: (a) low-pass / motion-aware prompt raise motion but cost identity; (b) variance guidance does little at 8 steps; (c) best-of-N helps on the cheap metrics but the held-out/human check is the real test.
3. **Fill the human sheet** (`outputs/human_rating_sheet.csv`, ~16 pairs). Do not open `*_KEY.csv` until done.
4. **College GPU**: `ACTIVE_MODEL = "ltx2_19b_distilled"`; run SMOKE first, then Exp 1, 2, 4, 7 (interventions 5/6/8 hook LTX-Video internals and are skipped on LTX-2). Porting them to LTX-2 means wrapping `LTX2VideoTransformer3DModel.forward` (different signature; audio stream) — a day of work once the baseline runs.
5. **If something fails on Kaggle**: each intervention falls back to the baseline step with a printed note rather than crashing; the likeliest failure points are listed in §4.

## 4. Risks (ranked)

1. **diffusers version drift** — pinned to 0.40.0; the hooks use `pipe.prepare_latents`, `video_processor`, `callback_on_step_end`.
2. **fp16 gradients** in variance guidance on a T4 (non-finite → that step silently falls back; check `guidance_errors` in `results.json`).
3. **VRAM**: Exp 6 needs a backward pass; Exp 8 holds 145-frame clips.
4. **Metric validity** — optical-flow magnitude can't tell good motion from bad; no metric here has been validated against human preference yet (the human sheet is the first step).
5. **Sample size** — 2 seeds per cell is a pilot, not a significance test.

## 5. What can be said in a presentation *today*

* **Say**: two validated real runs (2B, T4) with a hardened measurement protocol; findings (prompt length free; 2B freezes on calm prompts); a harness that now holds 8 experiments, 68 tests, and a one-click smoke mode; the offline-verified LTX-2 19B load path; four training-free interventions implemented and tested for correctness.
* **Don't say**: that any intervention improves video, that anything is state-of-the-art, or that anything is novel beyond the gap statement above — none of the new ideas has run on real weights yet.

## Sources
ALG — [CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Choi_Improving_Motion_in_Image-to-Video_Models_via_Adaptive_Low-Pass_Guidance_CVPR_2026_paper.html) · DyMoS — [arXiv 2605.19398](https://www.alphaxiv.org/abs/2605.19398) · FlowMo — [arXiv 2506.01144](https://arxiv.org/abs/2506.01144) · Video-T1 — [arXiv 2503.18942](https://arxiv.org/pdf/2503.18942) · Diff-VF — [arXiv 2608.05976](https://arxiv.org/abs/2608.05976) · FreeSpec — [arXiv 2605.06509](https://arxiv.org/html/2605.06509) · FLEX — [arXiv 2602.14027](https://arxiv.org/html/2602.14027v3) · VPO — [arXiv 2503.20491](https://arxiv.org/pdf/2503.20491) · diffusers LTX-2 docs — [link](https://huggingface.co/docs/diffusers/main/en/api/pipelines/ltx2).
