# Memory research kit: plan, provenance, and how to read the results

Everything here is **built and unit-tested, none of it run on real weights.** `notebooks/ltxv_memory_research.ipynb` is the runnable form; `ltx_baseline/memory_modulation.py`, `memory_policy.py`, `memory_hypotheses.py` and the extended `memory_eval.py` are the code.

## Why these four ideas

The first real run (2B distilled, 2 images, 1 seed; `results/run_memory1/`) found that LTX reads memory tokens placed outside its time window, that the placements with the best identity recovery **freeze** the clip (14-15 % of baseline motion), that the one that kept motion recovered little (and passed the floor only on the mean), that ordinary memory guidance made identity worse, and that over 12-second chains memory did not beat naive chaining. Each idea below targets one of those findings.

| | Idea | Targets the finding that... | Provenance |
|---|---|---|---|
| R1 | **Release schedule:** memory visible only in a window of denoising steps (`MemoryModulator(window=...)`) | memory shown for every step pins motion as well as identity | Ours. Related in spirit to ALG's step schedule for conditioning, applied to memory tokens. |
| R2 | **Two-knob guidance:** `v = v_without + w_dc·DC(Δ) + w_ac·AC(Δ)`, DC = temporal mean of Δ = v_with − v_without | the best-recovery placements froze the clip; isotropic guidance hurt | Ours. CFG-style guidance is standard; splitting the memory delta by temporal frequency is, to our knowledge, not. |
| R3 | **Memory × conditioning noise grid** | "memory" might just be perturbation | Control, not a method. |
| R4 | **Hippo keyframe bank, drift-triggered PI controller, keep-everything control** | chains drift, memory did not help, and fixed strength has no feedback | Bank ported from HippoVoice (below); controller and benefit gating are ours. |

### What was ported from HippoVoice, and what was changed

HippoVoice (`C:\Development\hippovoice`, text/voice memory) contributes its *memory dynamics*, not its retrieval stack:

| HippoVoice (`memory/scorer.py`, `decay.py`) | Here (`memory_policy.py`) |
|---|---|
| `salience = base × emotion_mult × intensity × recall_boost × exp(−λ_eff·t)`, `λ_eff = λ / (emotion_mult × intensity)` | same formula; "emotion intensity" becomes **identity informativeness** (similarity to the original image); the anchor gets the largest multiplier |
| recall boost +0.3 per retrieval | +0.3 per retrieval **only if the segment made with it did not lose identity** (benefit-gated); otherwise the entry is penalised. HippoVoice rewards popularity; a generator gives feedback a text memory does not. |
| forget threshold 0.08, compress threshold 0.25 | forget threshold 0.08; "compress" = merge near-duplicate keyframes keeping the more salient one and the older age ("consolidation preserves age") |
| salience decides what is retrieved | salience also decides **strength**: the noise-level strength of the memory token is a monotone function of current salience (D2 done the hippocampal way) |
| NaiveRAG (keep everything) beat HippoVoice on LoCoMo | the same control is run here (`keepall`); it may win again |

Not ported: the graph retrieval, the LLM extractor, the voice stack. They have no analogue for keyframes.

## Pre-registered hypotheses

The decision rules are fixed in `ltx_baseline/memory_hypotheses.py` (and tested), so a result cannot be reinterpreted after the fact. A *unit* is an (image, seed) pair. "Keeps motion" means ≥ 70 % of baseline on **every** unit. Fewer than 3 units (2 for chains) means INCONCLUSIVE, whatever the numbers.

| # | Claim | SUPPORTED if |
|---|---|---|
| H1 | Early-only memory keeps identity without freezing | an early window keeps ≥ 70 % motion on every unit with recovery ≥ 0.25 |
| H2 | Damping the dynamic part of a freezing memory restores motion and keeps identity | a config with w_ac < 1 ≤ w_dc qualifies the same way |
| H3 | Boosting only the static part of a motion-preserving memory improves identity | gain ≥ 0.10 over the unguided base at ≥ 90 % of its motion; the isotropic control is printed beside it |
| H4 | Memory helps beyond the conditioning-noise knob | at ≥ 2 of 3 noise levels some memory setting qualifies with recovery ≥ 0.15 vs the same noise without memory |
| H5 | Feedback-driven policies beat naive chaining at matched motion | ends ≥ 0.05 above naive, motion within 0.8-1.25× of naive, on a majority of units |

Expected outcome, honestly: the prior from run 1 is that at least some of these come back NOT SUPPORTED. A clean negative characterisation is a result, and the report format makes it obvious which parts of the idea space are now closed.

## Running it

```bash
python scripts/kaggle_run.py push research --smoke          # dry run: shows what it would do
python scripts/kaggle_run.py push research --smoke --go     # SMOKE on Kaggle: tiny model, validates the environment (starts a run)
python scripts/kaggle_run.py push research --quick --go     # roughly half-size real run
python scripts/kaggle_run.py push research --go             # full run
python scripts/kaggle_run.py push research --parts release split --go   # one part per session
python scripts/kaggle_run.py status research
python scripts/kaggle_run.py pull research                  # -> results/kaggle_<slug>/
```

`push` without `--go` changes nothing on Kaggle. The CLI's account is whatever `kaggle config view` shows; check it first.

Budget (all estimates, never timed; the notebook prints the planned generation count per part): R1 = 6 units (3 images × 2 seeds) × 16 clips = 96, R2 = 6 × 15 = 90 guided clips (two forward passes per step), R3 = 6 × 9 = 54, R4 = 2 images × 8 variants = 16 four-segment chains. At the estimated per-clip costs that is roughly 40 + 48 + 22 + 28 min, so a full run is probably **2 to 2.5 h on a T4**; use `--parts` to split it, or `--quick`.

## Reading the output

* `memory_research_REPORT.md` (and the last cell) print the five verdicts with the evidence behind each.
* `research_tradeoff.png`: every condition on (worst-unit motion kept) × (mean recovery). Green = passes the bar.
* The hypervolume table gives one number per family for how much trade-off above the motion floor it reaches.
* `human_rating_sheet.csv`: blind A/B pairs for the best qualifying config per group and the best matched-motion chain. Rate before opening `*_KEY.csv`; `human_rating_pairs.txt` names the configs, so read it afterwards.

## Known limitations

* Everything depends on LTX-Video 2B-distilled actually using out-of-window tokens usefully; run 1 says it does in some settings.
* Recovery is measured against a *simulated* degradation (blur, desaturation, shift); the chains use real drift, which is why R4 exists.
* The salience-to-strength map (`sal_ref = 3`), the PI gains, and the `0.25 / 0.10 / 0.15 / 0.05` bars are untuned guesses fixed in advance on purpose.
* The `identity` of a bank entry is DINOv2 (or ResNet18) similarity to the original image, i.e. the same family as the headline metric; a bank that optimises it could look better on that metric than to a person. The blind sheet is the check.
* DC/AC splitting assumes the LTX-Video latent layout (patch sizes 1); it is not valid on LTX-2 without verification.
