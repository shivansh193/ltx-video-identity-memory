# LTX-Video — Temporal-Consistency & Prompt-Efficiency Baselines

Baseline experiments for **LTX-Video (LTX-1, `ltxv-2b-0.9.8-distilled`)** run through the
`diffusers` `LTXImageToVideoPipeline`, built to run **top-to-bottom on a Kaggle T4 GPU
(16 GB VRAM)** with no manual intervention.

## What's here

| Path | Purpose |
|---|---|
| [`notebooks/ltxv_2b_distilled_baseline.ipynb`](notebooks/ltxv_2b_distilled_baseline.ipynb) | The full experiment notebook (setup → model load → 2 experiments → results → failure analysis). Self-contained -- Kaggle can't `pip install` this private repo, so its cells duplicate `ltx_baseline/` rather than import it. |
| [`ltx_baseline/metrics.py`](ltx_baseline/metrics.py) | The pure-math pieces (frame/dim snapping, the optical-flow consistency metric) as an importable, **tested** module -- the reference implementation the notebook cells mirror. |
| [`tests/test_metrics.py`](tests/test_metrics.py) | No-GPU unit tests, including synthetic motion sequences that calibrate the consistency metric (does it actually rank jittery motion as less consistent? is it resolution-invariant?). Runs in ~1s on a laptop. |
| [`scripts/verify_hf_repo.py`](scripts/verify_hf_repo.py) | No-GPU pre-flight check for a checkpoint's HF repo layout (file exists, size, text-encoder subfolders) -- run this **before** starting a paid GPU session on a new checkpoint. |
| [`scripts/compare_runs.py`](scripts/compare_runs.py) | Builds the cross-run comparison table from everything in `results/`. |
| [`results/`](results/) | Archived `results.json` from each real run (see `results/README.md`). |
| `requirements.txt` | Kaggle dependency floor (the notebook installs these itself too). `requirements-dev.txt` adds `pytest` for local work. |
| [`docs/BASELINE_RESULTS.md`](docs/BASELINE_RESULTS.md) | The write-up: what we found, and the GPU ask for the 13B model. |

## The two experiments

1. **Prompt quality / efficiency** — one fixed image, prompt swept across three lengths
   (~55 / ~20 / 5 words), each repeated across a few seeds (`SEEDS` in the config cell) so a
   gap between prompts can be told apart from sampling noise. Logs generation wall-time
   (mean ± std) per prompt and writes an MP4 for each, so the compute cost and the quality
   payoff of prompt detail can be judged together.
2. **Temporal consistency** — one prompt + image, a ~3 s clip vs a ~8 s clip, same resolution.
   Each is scored with an OpenCV Farneback optical-flow metric: motion energy (px/step) plus a
   **scale-free jitter score** (coefficient of variation -- "how bumpy is the motion relative to
   how much motion there is"), plus a per-step timeline plot. This is the null baseline any
   consistency intervention is measured against.

Outputs: `outputs/*.mp4` and `results.json` (every knob + every measurement, for cross-run diffs).

## Running on Kaggle

1. New Notebook → **File → Import Notebook** → upload `ltxv_2b_distilled_baseline.ipynb`.
2. Settings → **Accelerator: GPU T4 x2** (one T4 is used) or the assigned A100 for the 13B run, **Internet: On**.
3. *(Optional)* Add-ons → Secrets → `HF_TOKEN` — not required, the LTX-Video repo is public.
4. To target the 13B model: in the config cell, set `ACTIVE_MODEL = "13b_dev"` (see
   `MODEL_CONFIGS` -- everything else follows from that one line).
5. Run All.

## Local dev (no GPU needed)

```bash
pip install -r requirements-dev.txt
pytest tests/                                    # ~1s, validates the consistency metric
python scripts/verify_hf_repo.py --checkpoint ltxv-13b-0.9.8-dev.safetensors
python scripts/compare_runs.py --out results/comparison.md
```

## Before the next GPU session (13B model)

`scripts/verify_hf_repo.py` already confirmed, without downloading any weights:

- `ltxv-13b-0.9.8-dev.safetensors` exists in `Lightricks/LTX-Video`, **26.6 GB** (fp16) — needs
  an **A100 40GB+**; a `-fp8` variant (14.6 GB) exists too but needs diffusers fp8/quanto support
  we haven't verified.
- The same repo has the `text_encoder/` + `tokenizer/` subfolders the loader needs, same as the
  2B checkpoint -- the working loader pattern from run 2 carries over unchanged.

So the loader risk from run 1 is de-risked before spending any GPU time. What's *not* yet
verified without a GPU: that `from_single_file` actually succeeds on the 13B file (only the repo
layout was checked), and real VRAM headroom once the T5 encoder + VAE decode are loaded alongside
it.

## Run history

Two Kaggle T4 runs so far (2B distilled); full numbers in
[`docs/BASELINE_RESULTS.md`](docs/BASELINE_RESULTS.md) and the raw data in
[`results/`](results/):

- **Run 1** (2026-09-06) — completed, but model identity was unverified, Exp 1 had a warmup
  timing confound, and Exp 2 compared two different resolutions. Kept as a historical record.
- **Run 2** (2026-09-07) — locked baseline. Identity verified (1.923B params). Confirms prompt
  length has ~no effect on generation time; also showed the calm-landscape prompt produced
  near-static video, which is why Exp 2 now defaults to a high-motion prompt and a scale-free
  (CV) jitter metric instead of raw variance.
- **Next** — the 13B (`ltxv-13b-0.9.8-dev`) run on the newly assigned GPU. Pre-flight-checked
  with `scripts/verify_hf_repo.py` (see "Before the next GPU session" above); not yet run.

## Research direction

Improving **long-clip temporal consistency** and understanding **how much prompt detail is
actually worth**. See §6 of the notebook for the failure-mode hypotheses and next steps.
