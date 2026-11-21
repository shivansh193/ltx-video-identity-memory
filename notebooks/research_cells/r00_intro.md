# Memory research kit for LTX-Video: release schedules, two-knob guidance, feedback-driven memory

**What came before.** The first real run (2B distilled, 2 images, 1 seed) showed three things: (1) LTX reads memory tokens placed *outside* its time window; (2) the placements with the best identity recovery **freeze** the clip (14–15 % of baseline motion) and the one that kept motion recovered little (and passed the motion floor only on the mean over images); (3) ordinary memory guidance made identity *worse*, and over 12-second chains memory did not beat naive chaining. This notebook asks what a better memory mechanism would look like, using only what the model ships with, and decides each question by **rules fixed before the run**.

## Four ideas, all training-free

| | Idea | Mechanism | Why it might work |
|---|---|---|---|
| **R1** | **Release schedule** — show memory only during part of the denoising steps | `MemoryModulator(window=(a, b))`: outside the window the forward pass runs on the clip tokens alone (cheaper, memory tokens get zero velocity) | The first, high-noise steps lay out structure and identity; the last ones refine detail and motion. Memory shown early should anchor identity without pinning motion. |
| **R2** | **Two-knob memory guidance** — split memory's effect into a *static* part (temporal mean) and a *dynamic* part and weight them separately | `v = v_without + w_dc·DC(Δ) + w_ac·AC(Δ)`, Δ = v_with − v_without | The placements with the best recovery also froze the clip. If the useful signal (how the subject looks) and the damage (how it moves) live in different temporal components, we can keep one and damp the other. |
| **R3** | **Memory × conditioning noise** — the pipeline's own anti-copy knob is the strongest simple alternative | grid of memory settings × noise ∈ {0, 0.15, 0.3}, each compared to *its own* no-memory run at the same noise | Rules out "memory only helps because it perturbs the clip". |
| **R4** | **Feedback-driven memory over chains** — a *hippocampal keyframe bank* (ported from HippoVoice: Ebbinghaus decay with a salience-scaled rate, recall boost, forget and compress thresholds), a *drift-triggered PI controller* on memory strength, and a keep-everything control | `KeyframeBank`, `MemoryController`, `run_policy_chain` | Strength **is** salience (D2 the hippocampal way). New vs HippoVoice: reinforcement is gated on the **benefit** a retrieved keyframe produced (identity held or improved), not on how often it was retrieved. HippoVoice's own README found that keep-everything wins small benchmarks, so that control is run, not omitted. |

## Pre-registered hypotheses (rules live in `ltx_baseline/memory_hypotheses.py`)

Common rules: identity = DINOv2 recovery (ResNet18 if unavailable); "keeps motion" = **≥ 70 % of baseline on every unit** (an image × seed pair), never on average; fewer than 3 units → **INCONCLUSIVE** whatever the numbers say.

| # | Claim | Rule |
|---|---|---|
| H1 | Early-only memory keeps identity without freezing | an early window keeps ≥ 70 % motion on every unit with recovery ≥ 0.25 |
| H2 | Damping the dynamic part of a freezing memory restores motion and keeps identity | a config with w_ac < 1 ≤ w_dc keeps ≥ 70 % motion on every unit with recovery ≥ 0.25 |
| H3 | Boosting only the static part of a motion-preserving memory improves identity cheaply | recovery gain ≥ 0.10 over the unguided base, ≥ 90 % of its motion kept |
| H4 | Memory helps beyond the conditioning-noise knob | at ≥ 2 of 3 noise levels some memory setting qualifies with recovery ≥ 0.15 vs. the same noise without memory |
| H5 | Feedback-driven policies beat naive chaining at matched motion | ends ≥ 0.05 above naive on identity, motion within 0.8–1.25× of naive, on a majority of units |

## How to read the output
* `memory_research_REPORT.md` / the final cell print the verdict table; `memory_research_results.json` holds every row (per-frame curves included).
* Every clip number is next to its **motion retention**. A frozen video scores perfect identity; the Pareto plot and the per-unit floor exist for that reason.
* **Honest status:** the primitives, the algebra and the decision rules are unit-tested (real diffusers pipeline on tiny random weights; fake worlds for the policies). **None of this has run on real weights.** Any hypothesis may come back NOT SUPPORTED, and a clean negative characterisation is a result.

## Running
`SMOKE_TEST = True` first (minutes, tiny random model; checks every cell). Then the real run; `QUICK = True` roughly halves it. `RUN_PARTS` (a set of `"release" "split" "noise" "chains"`) runs a subset, e.g. one Kaggle session per part. The notebook prints the planned number of generations and a time estimate (an estimate, never timed) before it starts each part.
