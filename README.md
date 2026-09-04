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

## Research direction

Improving **long-clip temporal consistency** and understanding **how much prompt detail is
actually worth**. See §6 of the notebook for the failure-mode hypotheses and next steps.
