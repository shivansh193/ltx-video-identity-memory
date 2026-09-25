# LTX-Video — Temporal-Consistency & Prompt-Efficiency Baselines

Baseline experiments for **LTX-Video (LTX-1)** — both `ltxv-2b-0.9.8-distilled` and, on the
newly assigned GPU, the full-scale `ltxv-13b-0.9.8-dev` — run through the `diffusers`
`LTXImageToVideoPipeline`, built to run **top-to-bottom with no manual intervention** on
whichever GPU is targeted (Kaggle T4 for the 2B model, an A100 40GB+ for the 13B one).

## What's here

| Path | Purpose |
|---|---|
| [`notebooks/ltxv_2b_distilled_baseline.ipynb`](notebooks/ltxv_2b_distilled_baseline.ipynb) | The full experiment notebook: setup → model load → 4 experiments → results → failure analysis. Self-contained -- Kaggle can't `pip install` this private repo, so its cells duplicate `ltx_baseline/` rather than import it. |
| [`ltx_baseline/metrics.py`](ltx_baseline/metrics.py) | Frame/dim snapping + the optical-flow consistency metric, as a **tested** module -- the reference implementation the notebook cells mirror. |
| [`ltx_baseline/eval_features.py`](ltx_baseline/eval_features.py) | The feature-space (appearance-drift) consistency metric -- catches identity/appearance changes that pixel-flow alone can miss. Also tested. |
| [`ltx_baseline/prompt_expansion.py`](ltx_baseline/prompt_expansion.py) | Deterministic, template-based short→long prompt expansion -- the prompt-efficiency improvement pitch, as running code. Also tested. |
| [`tests/`](tests/) | 20 no-GPU unit tests across the three modules above, including synthetic motion/appearance sequences that calibrate each metric. Runs in ~15s on a laptop. |
| [`scripts/verify_hf_repo.py`](scripts/verify_hf_repo.py) | No-GPU pre-flight check for a checkpoint's HF repo layout, file size, and real dtype composition (via a safetensors-header range request) -- run this **before** starting a paid GPU session on a new checkpoint. |
| [`scripts/verify_checkpoint_mapping.py`](scripts/verify_checkpoint_mapping.py) | Deeper no-GPU check: runs diffusers' real key-renaming + shape logic (on the `meta` device) to confirm a checkpoint's VAE/transformer weights map onto the target model with no missing/extra/mismatched parameters, plus a pipeline-level check that the scheduler + full component set assemble correctly. |
| [`scripts/compare_runs.py`](scripts/compare_runs.py) | Builds the cross-run comparison table from everything in `results/`. |
| [`results/`](results/) | Archived `results.json` from each real run (see `results/README.md`). |
| `requirements.txt` | Kaggle dependency floor (the notebook installs these itself too). `requirements-dev.txt` adds `pytest`/`torch`/`torchvision`/`diffusers`/`accelerate` for local work. |
| [`docs/BASELINE_RESULTS.md`](docs/BASELINE_RESULTS.md) | The write-up: what we found, and the GPU ask for the 13B model. |

## The four experiments

1. **Prompt quality / efficiency** — one fixed image, prompt swept across three lengths
   (~55 / ~20 / 5 words), each repeated across a few seeds (`SEEDS` in the config cell) so a
   gap between prompts can be told apart from sampling noise. Logs generation wall-time
   (mean ± std) per prompt and writes an MP4 for each.
2. **Temporal consistency** — one prompt + image, a ~3 s clip vs a ~8 s clip, same resolution.
   Scored two independent ways: an OpenCV Farneback optical-flow metric (motion energy + a
   **scale-free jitter score**), and a ResNet18 embedding **feature-consistency score** that
   catches appearance/identity drift pixel-flow alone can miss. Plus a per-step timeline plot
   for both. This is the null baseline any consistency intervention is measured against.
3. **Distilled (2B) vs full (13B) head-to-head** — the same prompt/image/seed/duration run
   through both checkpoints in one session (load → run → free → load the other → run → free →
   reload the original), so the distilled-vs-full gap is a real, controlled number instead of a
   cross-session comparison. This is "the ask" from `docs/BASELINE_RESULTS.md` made runnable.
   Togglable via `RUN_EXPERIMENTS["exp3_distilled_vs_full"]` (it doubles load/network time).
4. **Prompt-expansion front-end** — the raw 5-word short prompt, a deterministically
   auto-expanded version of it (`ltx_baseline/prompt_expansion.py`, no model/GPU cost), and the
   hand-written 55-word long prompt, generated back to back so the auto-expanded clip can be
   judged directly against both ends. The concrete test of the "prompt-expansion" improvement
   pitch. Togglable via `RUN_EXPERIMENTS["exp4_prompt_expansion"]` (cheap; on by default).

Outputs: `outputs/*.mp4` and `results.json` (every knob + every measurement, for cross-run diffs).

## Running on Kaggle (or wherever the assigned GPU is)

1. New Notebook → **File → Import Notebook** → upload `ltxv_2b_distilled_baseline.ipynb`.
2. Settings → **Accelerator**: GPU T4 for the 2B model, or the assigned A100 for the 13B run.
   **Internet: On** (weights + the one-time ~45MB ResNet18 download both need it).
3. *(Optional)* Add-ons → Secrets → `HF_TOKEN` — not required, the LTX-Video repo is public, but
   speeds up the multi-GB download and matters more for the 26.6GB 13B checkpoint.
4. To target the 13B model: in the config cell (2a), set `ACTIVE_MODEL = "13b_dev"` (see
   `MODEL_CONFIGS` -- everything else, including Experiment 3's comparison target, follows from
   that one line).
5. If the session is short on time, set `RUN_EXPERIMENTS["exp3_distilled_vs_full"] = False`
   and/or `"exp4_prompt_expansion" = False` in the same cell -- Experiments 1 and 2 never depend
   on either.
6. Run All.

## Local dev (no GPU needed)

```bash
pip install -r requirements-dev.txt
pytest tests/                                    # ~1s, validates the consistency metric
python scripts/verify_hf_repo.py --checkpoint ltxv-13b-0.9.8-dev.safetensors
python scripts/compare_runs.py --out results/comparison.md
```

## Before the next GPU session (13B model) — everything below is done, nothing needs a GPU

`scripts/verify_hf_repo.py` already confirmed, without downloading any weights:

- `ltxv-13b-0.9.8-dev.safetensors` exists in `Lightricks/LTX-Video`, **26.6 GB** (stored as BF16,
  1444/1444 tensors) — needs an **A100 40GB+**.
- The same repo has the `text_encoder/` + `tokenizer/` subfolders the loader needs, same as the
  2B checkpoint -- the working loader pattern from run 2 carries over unchanged.
- A `-fp8` variant (14.6 GB download) also exists, and **it loads via the exact same code path**
  -- confirmed by reading diffusers 0.40.0's `load_model_dict_into_meta` (it upcasts every
  floating-point tensor, fp8 included, to `DTYPE` when no quantizer is configured, which is our
  case) and cross-checked locally that `float8_e4m3fn -> float16` casting works on plain PyTorch.
  It's genuinely mixed precision (480/1444 tensors natively `F8_E4M3`, per
  `scripts/verify_hf_repo.py --checkpoint ltxv-13b-0.9.8-dev-fp8.safetensors`). **Caveat:** this
  only saves download bytes/time, not VRAM -- once loaded as fp16 it's still ~26.6 GB resident,
  same as the full checkpoint, so it does **not** make the model fit a smaller GPU on its own.

`scripts/verify_checkpoint_mapping.py` goes a level deeper: it runs diffusers' *actual*
key-renaming + shape logic against the *actual* checkpoint header (all on the `meta` device --
zero weights downloaded or materialized) for both the VAE and the transformer, on all three
checkpoints. All twelve checks (2 components x 3 checkpoints x {missing, extra, shape mismatch})
come back clean -- every parameter the target model expects gets a correctly-shaped tensor. This
caught a real mistake in the process: `from_single_file` resolves its reference config from a
checkpoint-shape heuristic, not the checkpoint's own embedded metadata, and our first guess at
which reference repo the 2B checkpoint resolves to was wrong (would have produced 68 missing /
104 extra / 63 mismatched VAE params had it been used) -- the script traces the real heuristic
instead of guessing. Also: the VAE is **byte-identical** (same 229 keys/shapes/dtype) across all
three checkpoints, so it's not a variable between the 2B and 13B runs at all.

`scripts/verify_hf_repo.py` also checks the **text encoder** (T5), which loads a different way --
`from_pretrained(repo, subfolder="text_encoder")` against a *fixed* config, not a size-inferred
one, so there's no "wrong reference" risk there and this exact call is identical for every
`ACTIVE_MODEL`. Confirmed class match against the repo's `model_index.json`
(`T5EncoderModel`/`T5Tokenizer`, matching our loader). One thing this surfaced that we hadn't
accounted for: **T5 is stored as float32, 17.74 GB, landing at ~8.87 GB resident once cast to
fp16** -- bigger than the entire 2B checkpoint (5.91 GB), so on the 2B run T5 is actually the
*larger* of the two major components, not the transformer. fp16 is a known NaN risk for T5
specifically; confirmed the installed `transformers` has an explicit clamp guard for it built into
`modeling_t5.py`, which is presumably why run 2 never hit it.

`scripts/verify_checkpoint_mapping.py` also now covers the **scheduler and pipeline-level
assembly** -- the last piece of the load path. `LTXImageToVideoPipeline.__init__` requires
*exactly* `{scheduler, vae, text_encoder, tokenizer, transformer}` (read off its real signature);
both reference repos' `model_index.json` supply exactly those five, with the scheduler resolving
to `FlowMatchEulerDiscreteScheduler` (config-only, no weights, so no shape risk) with near-
identical settings between the two sizes. One thing worth knowing: each reference repo declares a
*different* default pipeline class in its own config (`LTXPipeline` for 2B, `LTXConditionPipeline`
for 13B) -- neither matches ours, but that's by design: diffusers filters the config against *our*
class's actual signature, not the declared one, so it's harmless as long as the component set
matches, which it does for both. This closes out every piece of the load path -- transformer,
VAE, fp8 variant, text encoder, scheduler, pipeline assembly -- for both model sizes, with zero
GPU time spent.

And the notebook itself is ready to point at it:

- `MODEL_CONFIGS["13b_dev"]` is already defined; switching is `ACTIVE_MODEL = "13b_dev"`, one line.
- The loader (`load_pipeline_for`) and memory-efficiency setup (`configure_pipeline_for_inference`)
  are both refactored to take a model config as an argument, so they're reused as-is by
  Experiment 3's head-to-head run -- no new loading code needed on the day.
- Experiment 3 (distilled-vs-full) and Experiment 4 (prompt expansion) are written, and their
  pure-Python pieces (`ltx_baseline/prompt_expansion.py`, the metric in
  `ltx_baseline/eval_features.py`) are unit-tested now, offline.

What's *not* yet verified without a GPU: the config/shape checks above prove the model gets
*built* correctly and *every parameter gets populated* -- they can't prove the weights are
numerically sane (that needs an actual forward pass) or measure real VRAM headroom once T5 + VAE
decode + the ResNet18 feature model are all resident alongside a 26.6GB transformer, and whether
`enable_model_cpu_offload` is enough or the 13B run needs `enable_sequential_cpu_offload` instead.
First move on the GPU:
run cells through section 2 only (`ACTIVE_MODEL = "13b_dev"`) and check `identity_ok` /
`transformer_params_billion` before running the full sweep -- see "Next obvious step" in the
project history for why.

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
- **Next** — the 13B (`ltxv-13b-0.9.8-dev`) run on the newly assigned GPU, now with Experiments 3
  and 4 built and ready alongside it. Not yet run.

## Research direction

Improving **long-clip temporal consistency** and understanding **how much prompt detail is
actually worth** -- Experiments 3 and 4 turn both of those directly into runnable code instead of
just a write-up. See §8 of the notebook for the failure-mode hypotheses and what to fill in after
running.
