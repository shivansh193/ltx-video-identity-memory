# LTX-Video Baselines — Research Status

**Project:** Temporal consistency & prompt efficiency in LTX-Video
**Model under test:** `ltxv-2b-0.9.8-distilled` (LTX-1, 2B-parameter distilled, image-to-video)
**Hardware:** Kaggle T4 GPU (Tesla T4, 16 GB VRAM)
**Runs:** 2026-09-06 (run 1), 2026-09-07 (run 2 — locked baseline)
**Collaborators:** Shivansh Kalra, Manya Bisht

---

## 1. Objective

Two research questions, one harness:

1. **Prompt efficiency** — how much does prompt detail actually buy, in *compute* and in *quality*? If a 5-word prompt is nearly as good as a 55-word one, prompt engineering is a weak lever.
2. **Temporal consistency** — how does coherence degrade as a clip gets longer, and can a cheap automatic metric rank clips the way a person would? This is the primary target for our proposed improvements.

## 2. What we built

A single Kaggle-compatible notebook that runs top-to-bottom on one T4 with no manual steps
(`notebooks/ltxv_2b_distilled_baseline.ipynb`):

- **Setup + model load** — installs `diffusers`/`transformers`/`opencv`, verifies GPU/VRAM, loads the distilled 2B into `LTXImageToVideoPipeline` in fp16 with attention slicing, VAE tiling, and CPU offload.
- **Experiment 1 — prompt sweep.** One fixed image + seed; prompt swept across three lengths (82 / 17 / 5 words). Logs generation time per prompt + writes an MP4 for each.
- **Experiment 2 — duration stress test.** One prompt + image; a ~3 s clip vs a ~8 s clip at identical resolution. Scores each with an OpenCV Farneback optical-flow jitter metric + a per-step motion timeline.
- **Logging** — every knob and every measurement to `results.json`; clips embedded inline.
- **Failure-analysis section** — hypotheses + space for post-run observations.

### Measurement hardening (run 1 → run 2)

Run 1 completed but we found three confounds and removed them. Run 2 is the baseline we trust.

| Confound (run 1) | Effect | Fix (run 2) |
|---|---|---|
| Model identity not verified — the distilled single-file checkpoint has no text encoder, so loading silently fell back to a different repo revision | Unknown which weights produced the numbers | Load T5 encoder separately, pass into `from_single_file`; assert transformer param count (**1.923 B ✓**) and log `identity_ok` |
| First `pipe()` call pays a ~25 s one-time warmup | Whichever prompt ran first looked ~2× slower (49 s vs 22 s) | Untimed warmup call + `cuda.synchronize()` around each timed run |
| 3 s and 8 s clips rendered at different resolutions | Optical-flow magnitude is resolution-dependent → inflated jitter ratio (14.7×) | Both durations at identical resolution; metric also made resolution-invariant |

## 3. Results — run 2 (2026-09-07, locked baseline)

**Config:** seed 42, 512×320, 8 inference steps, CFG 1.0, 24 fps.
**Verified:** `identity_ok = true`, transformer = 1.923 B params, source = `ltxv-2b-0.9.8-distilled.safetensors` + T5 from `Lightricks/LTX-Video`.
**Environment:** `torch 2.10.0+cu128`, `diffusers 0.40.0`, `transformers 5.16.1`, `opencv 5.0.0`, Python 3.12.
**Total runtime:** ~7.5 min compute (+ ~4 min one-time weight download on anonymous HF).

### Experiment 1 — prompt length vs generation time

| Prompt | Words | Frames | Length | Generation time |
|---|--:|--:|--:|--:|
| long | 82 | 49 | 2.04 s | **21.77 s** |
| medium | 17 | 49 | 2.04 s | **23.00 s** |
| short | 5 | 49 | 2.04 s | **22.83 s** |

Spread across a 16× difference in prompt length: **~1.2 s (≈5%), with the longest prompt the fastest** — i.e. within run-to-run noise.

### Experiment 2 — 3 s vs 8 s (calm-landscape prompt)

| Clip | Frames | Length | Generation time | Mean optical flow | Flow variance |
|---|--:|--:|--:|--:|--:|
| short_3s | 73 | 3.04 s | 24.32 s | 0.00186 | ~2e-6 |
| long_8s | 193 | 8.04 s | 33.01 s | 0.00142 | ~0 |

(flow in fraction-of-frame-diagonal per step, run-2 units)

## 4. What the numbers say

1. **Prompt length is effectively free at inference.** 5 → 82 words changes generation time by ~5%, unordered — the T5 text-encoder pass is negligible next to 8 denoising steps + VAE decode. *The open question is whether extra detail buys **quality**; that needs a perceptual eval, not a stopwatch.*

2. **Duration scales sub-linearly in time.** 73 → 193 frames (2.64×) cost 24.3 → 33.0 s (1.36×). Fixed overheads dominate → long-clip experiments are cheap to run.

3. **The distilled 2B under-moves on image-to-video.** With a calm prompt, mean optical flow was ~0.2% of the frame diagonal per step for *both* clips — effectively a still image with faint drift, and the 8 s clip moved *less* than the 3 s one. A temporal-consistency baseline needs a motion-inducing prompt (now the default in the harness). The under-motion is itself a finding about the distilled checkpoint at 8 steps / CFG 1.0.

4. **The harness is solid.** Reproducible, unattended, self-verifying on model identity, one T4, ~7.5 min. Ready to point at a bigger model unchanged.

## 5. The ask — GPU for the full-scale model

We want to run the **identical harness on the full-scale LTX-Video model (≈13 B parameters, non-distilled, 0.9.8)** before building improvements on top of the 2B findings.

**Why:**
- **Confirm** the prompt-efficiency result holds at scale — we don't want to design a prompt-efficiency intervention around a distillation artifact.
- **Get a real temporal-consistency baseline** from a model that produces genuine motion (the 2B under-moves).
- **Quantify the distilled-vs-full quality gap** so our improvement proposals have a strong reference point.

**Hardware needed:** the 13 B model in fp16 is ≈ 26 GB of weights alone — it does not fit the 16 GB T4 even with offload for video work. Request: **1× A100 40 GB** (or L40S / A6000 48 GB), estimated **~3–4 GPU-hours** for load + warmup + both experiments + a small prompt/seed grid.

## 6. Next — proposed improvements (to pitch after the 13 B run)

**Temporal consistency**
- Overlapped-window / context-stitched sampling for long clips instead of one long denoise.
- A stronger eval than Farneback: RAFT warp-error + DINO/CLIP feature-consistency across frames.
- Light latent-space motion regularization during sampling.

**Prompt efficiency**
- A small prompt-expansion front-end (compact LM) that turns terse user prompts into detailed ones — since detail is free at inference but users don't write it.

---

*Notebook + full logs: [`notebooks/ltxv_2b_distilled_baseline.ipynb`](../notebooks/ltxv_2b_distilled_baseline.ipynb) · raw metrics: `results.json` (attached from each run).*
