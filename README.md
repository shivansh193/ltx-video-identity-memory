# LTX-Video — Temporal-Consistency & Prompt-Efficiency Baselines

Baseline experiments for **LTX-Video (LTX-1, `ltxv-2b-0.9.8-distilled`)** run through the
`diffusers` `LTXImageToVideoPipeline`, built to run **top-to-bottom on a Kaggle T4 GPU
(16 GB VRAM)** with no manual intervention.

## What's here

| Path | Purpose |
|---|---|
| [`notebooks/ltxv_2b_distilled_baseline.ipynb`](notebooks/ltxv_2b_distilled_baseline.ipynb) | The full experiment notebook (setup → model load → 2 experiments → results → failure analysis). |
| `requirements.txt` | Pinned-ish dependency floor (the notebook installs these itself too). |

## The two experiments

1. **Prompt quality / efficiency** — one fixed image + seed, prompt swept across three lengths
   (~55 / ~20 / 5 words). Logs generation wall-time per prompt and writes an MP4 for each, so
   the compute cost and the quality payoff of prompt detail can be judged together.
2. **Temporal consistency** — one prompt + image, a ~3 s clip vs a ~8 s clip. Each is scored
   with an OpenCV Farneback optical-flow **jitter metric** (variance of per-step mean flow
   magnitude; lower = steadier motion). This is the null baseline any consistency intervention
   is measured against.

Outputs: `outputs/*.mp4` and `results.json` (every knob + every measurement, for cross-run diffs).

## Running on Kaggle

1. New Notebook → **File → Import Notebook** → upload `ltxv_2b_distilled_baseline.ipynb`.
2. Settings → **Accelerator: GPU T4 x2** (one T4 is used), **Internet: On**.
3. *(Optional)* Add-ons → Secrets → `HF_TOKEN` — not required, the LTX-Video repo is public.
4. Run All.

## First run — 2026-09-06, Kaggle T4 (Tesla T4, 15 GB)

Ran top-to-bottom, ~8.5 min wall (weights load dominated at ~4.5 min on anonymous HF).
Environment: `torch 2.10.0+cu128`, `diffusers 0.40.0`, `transformers 5.16.1`, `opencv 5.0.0`.

Three confounds were found in that first run and fixed in the notebook:

| Issue | First run | Fix |
|---|---|---|
| **Model identity not verified.** The distilled single-file checkpoint has no text encoder, so the load fell through to `from_pretrained("Lightricks/LTX-Video")` — not guaranteed to be the 2B distilled. | silent fallback | §2b now loads T5 separately and passes it to `from_single_file`; prints + logs the transformer param count and `identity_ok`. |
| **Exp 1 timing confound.** First `pipe()` call pays a ~25 s one-time warmup, so the first prompt (long) always looked ~2× slower (49 s vs 22 s). | long 49 s / med 22 s / short 22 s | added an untimed warmup + `cuda.synchronize()` around each timed call. |
| **Exp 2 resolution confound.** 3 s clip ran at 512×320, 8 s clip at 384×256 — optical-flow magnitude is resolution-dependent, so the 14.7× "jitter ratio" was inflated. | 512×320 vs 384×256 | both durations now render at the same resolution; the flow metric is also made resolution-invariant (downsample to fixed size, normalize by frame diagonal) so an OOM-shrunk long clip stays comparable. |

## Research direction

Improving **long-clip temporal consistency** and understanding **how much prompt detail is
actually worth**. See §6 of the notebook for the failure-mode hypotheses and next steps.
