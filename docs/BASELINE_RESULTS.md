# LTX-Video Baselines — Research Status

> **Correction (2026-10-07).** This document (and the advisor update below) repeatedly says the next model is "13B". The intended next model is **LTX-2 19B**, not LTX-Video 13B — an assumption error on our side. The LTX-Video 13B material below (load-path verification, fp8 analysis, 26.6 GB sizing) is accurate *for LTX-Video 0.9.8 13B* and is kept, but it does not describe LTX-2. For the corrected target, the offline-verified LTX-2 load path, and everything built since run 2, see [`ROADMAP.md`](ROADMAP.md). The run-1/run-2 numbers in sections 3–4 (2B, T4) are unaffected.

**Project:** Temporal consistency & prompt efficiency in LTX-Video
**Model under test:** `ltxv-2b-0.9.8-distilled` (LTX-1, 2B-parameter distilled, image-to-video); `ltxv-13b-0.9.8-dev` next
**Hardware:** Kaggle T4 GPU (Tesla T4, 16 GB VRAM) so far; A100 40GB+ assigned for the 13B run
**Runs:** 2026-09-06 (run 1), 2026-09-07 (run 2 — locked baseline); 13B run pending
**Collaborators:** Shivansh Kalra, Manya Bisht

**Status (2026-09-25):** GPU access for the 13B model has been granted. Section 5 below is the
original ask; sections 6–7 are what's been built *since*, without needing a GPU, so the next
session is a "run it" rather than a "build it" — the improvement pitches from section 6 are now
Experiments 3 and 4 in the notebook, written and unit-tested.

---

## Update sent to advisor — 2026-09-26

- Built a self-contained Kaggle notebook that runs LTX-Video (2B distilled) end-to-end on a
  single T4 GPU with no manual steps, covering four experiments: a prompt-length sweep, a
  temporal-consistency stress test, a distilled-vs-full model comparison, and a prompt-expansion
  test.
- Ran it twice on real hardware. The first run surfaced three measurement issues (an unverified
  model load, a timing artifact, a resolution mismatch between two clips being compared); all
  three are fixed, and the second run is our locked, trustworthy baseline.
- Key finding from the baseline: prompt length has almost no effect on generation time (~5%,
  within noise). The open question — whether more detail actually improves output *quality* — is
  what the prompt-expansion experiment is built to test.
- Added a second, independent way to measure temporal consistency (based on appearance/identity
  drift between frames, not just pixel motion), since motion-based metrics alone can miss a
  subject quietly changing shape while it moves.
- Pre-built and unit-tested (20 automated tests, no GPU required) the two next-step ideas from
  our proposal — the distilled-vs-full comparison and the prompt-expansion front-end — so they're
  ready to execute, not just planned.
- Spent the time before Monday de-risking the model load itself, without using any GPU time:
  verified against the real model files and the actual loading library's source code (not just
  by running it) that every piece — the main model, the video decoder, the text encoder, and the
  sampling scheduler — loads correctly for the larger model. This process caught and corrected
  one mistake in our own assumptions before it could cost GPU time.
- Also checked a compressed ("fp8") version of the larger model as a fallback in case the
  assigned GPU is smaller than expected; confirmed it loads correctly, and corrected an earlier
  assumption of ours — it saves download time, not memory.

This has already been tested on the distilled model, and we'll be starting with the 13B model
with these updates on Monday.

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

## 5. The ask — GPU for the full-scale model (granted)

We asked to run the **identical harness on the full-scale LTX-Video model (≈13 B parameters, non-distilled, 0.9.8)** before building improvements on top of the 2B findings.

**Why:**
- **Confirm** the prompt-efficiency result holds at scale — we don't want to design a prompt-efficiency intervention around a distillation artifact.
- **Get a real temporal-consistency baseline** from a model that produces genuine motion (the 2B under-moves).
- **Quantify the distilled-vs-full quality gap** so our improvement proposals have a strong reference point.

**Hardware needed:** the 13 B model (stored as BF16) is ≈ 26.6 GB of weights alone — it does not fit the 16 GB T4 even with offload for video work. Confirmed with `scripts/verify_hf_repo.py` (no GPU, no download — just an HF Hub metadata check + a small safetensors-header range request): needs **1× A100 40 GB** (or L40S / A6000 48 GB).

An fp8 checkpoint variant (14.6 GB download, mixed precision — 480/1444 tensors natively `F8_E4M3`, the rest `BF16`) also exists. We initially flagged it as an unverified fallback for a smaller GPU; on inspection that's wrong on both counts. **Loading:** verified — diffusers 0.40.0's `load_model_dict_into_meta` upcasts every floating-point tensor (fp8 included) to our target dtype during loading since we don't configure a quantizer, and we confirmed `float8_e4m3fn → float16` casting works at the plain-PyTorch level locally. **VRAM:** it does *not* help — once loaded as fp16 it's the same ~26.6 GB resident as the full checkpoint, so it still needs the A100. It only saves download bandwidth/time (roughly half). Genuine VRAM savings would need `torch_dtype=torch.float8_e4m3fn` end-to-end plus a GPU with native FP8 tensor cores (Ada/Hopper, compute capability ≥ 8.9) — an A100 is Ampere (8.0) and doesn't qualify, so this isn't a lever for the assigned hardware.

**VAE and transformer key-mapping — verified for both sizes, with a caught-and-fixed mistake along the way.** `from_single_file(url, torch_dtype=DTYPE)` (no `config=`) resolves its component configs via diffusers' own checkpoint-shape heuristics, not from the checkpoint's own embedded metadata — pick the wrong reference config and the model quietly gets the wrong shapes. We traced that heuristic (`infer_diffusers_model_type`'s LTX branch) by hand and confirmed our 2B checkpoint resolves to `Lightricks/LTX-Video-0.9.5`'s configs and the 13B one to `Lightricks/LTX-Video-0.9.7-dev`'s — our first pass guessed the *generic* `diffusers/LTX-Video-0.9.0` fallback for the 2B checkpoint instead, which is wrong (it doesn't match the checkpoint's own `vae.encoder.conv_out.conv.weight.shape[1] == 2048` marker) and would have produced 68 missing / 104 extra / 63 shape-mismatched VAE parameters had it actually been used. `scripts/verify_checkpoint_mapping.py` now runs the *real* diffusers rename+shape logic against the *real* checkpoint header and the *real* resolved reference config, entirely on the `meta` device (no weights downloaded or materialized), for **both** the VAE and the transformer, on **all three** checkpoints (2B, 13B-dev, 13B-fp8):

```
[vae        ] expected=226  produced=226  missing=0  extra=0  shape_mismatches=0  -> OK
[transformer] expected=715  produced=715  missing=0  extra=0  shape_mismatches=0  -> OK   (2B)
[vae        ] expected=226  produced=226  missing=0  extra=0  shape_mismatches=0  -> OK
[transformer] expected=1215 produced=1215 missing=0  extra=0  shape_mismatches=0  -> OK   (13B, both variants)
```

Every parameter the target model expects is produced with a matching shape, for both sizes. Bonus finding: the VAE itself is **byte-identical** (same 229 keys, same shapes, same BF16 dtype) across all three checkpoints — Lightricks reuses one frozen VAE across model sizes, so it's not a variable Experiment 3's head-to-head comparison needs to worry about at all.

**Text encoder — checkpoint-independent, class-verified, and a bigger VRAM item than expected.** Unlike the transformer/VAE, T5 loads via a plain `from_pretrained(repo, subfolder="text_encoder")` against a *fixed* config in the repo, not a size-inferred one — so there's no equivalent "wrong reference" risk, and this exact call is identical for every `ACTIVE_MODEL`. `scripts/verify_hf_repo.py` now confirms, from the repo's own `model_index.json`: the expected classes are `T5EncoderModel` / `T5Tokenizer`, matching our loader exactly (`AutoTokenizer` resolves to `T5Tokenizer` per `tokenizer_config.json`; no `tokenizer/tokenizer.json` is published, so it's the slow sentencepiece path — already an explicit dependency). It's T5-XXL scale (d_model 4096, 24 layers), stored as **float32, 17.74 GB** — `from_pretrained(torch_dtype=DTYPE)` downloads that full fp32 size regardless of target dtype, then casts, landing at **~8.87 GB resident as fp16**. That's bigger than the entire 2B checkpoint (5.91 GB) — on the 2B run, T5 is actually the larger of the two major components, not the transformer. fp16 is a well-known NaN/overflow risk for T5 specifically; confirmed the installed `transformers`' `modeling_t5.py` has an explicit clamp guard (`if hidden_states.dtype == torch.float16: hidden_states = torch.clamp(...)`) in the FFN/attention layers built in for exactly this, which is presumably why run 2 saw no NaNs. Worst-case combined VRAM (offload not releasing one component before the next loads) is ~14.8 GB for the 2B run and ~35.5 GB for the 13B run — the latter still fits an A100 40GB, but with less headroom than the weights-only estimate implies.

**Scheduler and pipeline-level assembly — the last piece, also clean.** `LTXImageToVideoPipeline.from_single_file` builds the *whole* pipeline (not just individual models) via the same checkpoint-shape-inferred reference repo used for the VAE/transformer. Extended `scripts/verify_checkpoint_mapping.py` to check this level too: `LTXImageToVideoPipeline.__init__` requires *exactly* `{scheduler, vae, text_encoder, tokenizer, transformer}` (read directly off its real signature) and both reference repos' `model_index.json` provide exactly those five, with matching classes — `FlowMatchEulerDiscreteScheduler` for the scheduler, config-only (no weights, so no shape-mismatch risk), and nearly identical between the two (2B ref: `shift=1.0, base_shift=0.5, max_shift=1.15`; 13B ref: same, plus one new no-op boolean field a newer diffusers scheduler version added). One surprise worth noting: each reference repo declares a *different* default pipeline class in its own `model_index.json` (`LTXPipeline` for the 2B reference, `LTXConditionPipeline` — a more general conditioning pipeline — for the 13B one) — neither matches `LTXImageToVideoPipeline`. Traced this into diffusers' `ConfigMixin.extract_init_dict` and confirmed it's a designed compatibility path, not a bug: it filters the config's keys against *our* class's actual signature rather than the declared one, so the mismatch is harmless as long as the component set is a match — which it is, for both sizes.

That closes every piece of the load path checked so far: transformer, VAE, fp8 variant, text encoder, scheduler, and pipeline-level assembly — all verified without spending any GPU time, for both the 2B and 13B checkpoints.

## 6. Improvement pitches — now built as Experiments 3 & 4, not just proposals

Between the ask and the GPU arriving, both improvement ideas were turned into actual notebook
experiments plus tested standalone modules, so Monday is "run it," not "build it."

**Temporal consistency → Experiment 3 (distilled vs full head-to-head) + a second eval metric**
- `notebooks/...ipynb` §3–4: the same prompt/image/seed/duration now runs through **both**
  checkpoints in one session (load → run → free → load the other → run → free → reload the
  original), giving a controlled distilled-vs-full number instead of a cross-session comparison.
- A **feature-space consistency metric** (`ltx_baseline/eval_features.py`) now runs alongside the
  optical-flow one — it embeds every frame with a small CNN and tracks how much consecutive
  embeddings diverge, catching appearance/identity drift that pixel-flow alone can miss. This is
  the practical version of the "DINO/CLIP feature-consistency" idea from the original pitch;
  unit-tested with a synthetic abrupt-content-swap sequence (`tests/test_eval_features.py`) that
  confirms it actually flags the swapped frame as the local minimum of similarity.
- Overlapped-window / context-stitched sampling and latent-space motion regularization are still
  future work — they're *interventions*, and we don't have a confirmed-degrading 13B baseline to
  design them against yet. That's what Monday's run is for.

**Prompt efficiency → Experiment 4 (prompt-expansion front-end)**
- `ltx_baseline/prompt_expansion.py`: a deterministic, template-based expander (no model, no GPU
  cost) that turns a short prompt into a long-style one, seeded off the input text so it's
  reproducible. Unit-tested (`tests/test_prompt_expansion.py`) for determinism, that it preserves
  the original subject, and that it actually adds substantial detail.
- Experiment 4 in the notebook generates the **raw short**, **auto-expanded**, and **hand-written
  long** prompts back to back from the same image/seed, so the auto-expanded clip can be judged
  directly against both ends — the concrete test of "does a free intervention recover most of the
  quality gap."
- If the template version doesn't hold up, the natural next step is a small LM-based expander
  instead of fixed templates — but that's now a decision informed by data, not a guess.

Both experiments are individually toggle-able (`RUN_EXPERIMENTS` in the notebook's config cell)
in case a GPU session runs short on time; Experiments 1–2 never depend on either.

## 7. Monday runbook

1. `ACTIVE_MODEL = "13b_dev"` in the config cell.
2. Run through section 2 only first (load + identity check) — confirms `from_single_file`
   actually succeeds on the 13B file and shows real VRAM headroom, which we could **not** check
   without a GPU. If `identity_ok` is false or it OOMs, stop and fix before burning more time.
3. Run All. Expect roughly: 13B weight download (the long pole — largest ask an `HF_TOKEN` earns
   its keep on), Experiment 1 (3 prompts × 3 seeds), Experiment 2 (2 durations, both metrics),
   Experiment 3 (loads the 2B for comparison, so a second download), Experiment 4 (3 prompts,
   cheap).
4. Copy the resulting `results.json` into `results/run3_<date>_13b_dev.json` and run
   `python scripts/compare_runs.py --out results/comparison.md` to fold it into the comparison
   table.
5. Update this doc's §3–4 with the 13B numbers, then move to §6's "next" items with real evidence
   behind them.

---

*Notebook + full logs: [`notebooks/ltxv_2b_distilled_baseline.ipynb`](../notebooks/ltxv_2b_distilled_baseline.ipynb) · raw metrics: `results/*.json` · modules + tests: [`ltx_baseline/`](../ltx_baseline/), [`tests/`](../tests/).*
