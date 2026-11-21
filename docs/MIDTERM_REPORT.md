# Midterm Report: Training-Free Memory for Long-Horizon Image-to-Video with LTX

Shivansh Kalra, Manya Bisht · updated 2026-11-21 · code: `shivansh193/ltx-video-temporal-baseline` (private)

## Summary

We are testing whether LTX-Video image-to-video can keep a subject's identity over long, chained clips when it is given a **training-free memory**: the original image, re-inserted through the conditioning interface the model already ships with. Roughly 40% of the project is done.

- **Done:** a locked baseline on the 2B distilled model (two Kaggle T4 runs); offline-verified load paths for LTX-Video 13B and LTX-2 19B; a measurement protocol that cannot be won by a frozen video; a first real-weight memory experiment (Kaggle T4, 2026-10-14); and a second, larger experiment kit that is **built and tested but not yet run** (Section 7). 146 automated tests pass.
- **Main finding (pilot: 2 images, 1 seed):** the model does read memory tokens placed outside the clip's time window. But the placements with the best identity recovery (0.81 to 0.82, DINOv2) keep only 14 to 15% of baseline motion, i.e. they mostly freeze the video. The one setting that kept motion on average (`early`, strength 0.5) recovered 0.34, against 0.12 for simply lowering conditioning noise.
- **Negative results, reported as such:** memory guidance made identity worse (recovery -0.06 at weight 2, -0.88 at weight 4 on the top `early` setting), and over a 12-second chain no memory variant beat naive chaining on identity (0.475 to 0.518 against 0.570).
- **One positive lead, not replicated:** adding the previous segment's frame as memory cut the seam-jump ratio from 1.9 to 0.5 to 0.6 on one clip.
- **Next:** run the pre-registered experiments in the research kit with more images and seeds, then repeat the best setups on LTX-2 19B on the college GPU.

Nothing here shows that memory improves long-video consistency yet. What we can claim is a working, tested measurement setup and a clear picture of the identity-versus-motion trade-off on one model.

## 1. Problem and motivation

Long videos from short-clip models drift: the subject slowly stops looking like the image it started from. LTX-Video makes a few seconds at a time, so longer videos are produced by **chaining**: each segment starts from the last frame of the previous one. Every hand-off passes on a slightly degraded frame, and nothing ties later segments back to the original image.

This is a memory problem. To render a frame consistently, the model needs access to what the subject looked like earlier, not only the most recent frame. Recent systems add that access by training new components. We ask a narrower question: **how much memory can an existing model already provide, with no training, through the conditioning interface it ships with?**

Two observations from our own baseline runs shaped the study:

1. The distilled 2B model barely moves on calm prompts (mean optical flow about 0.2% of the frame diagonal per step; the 8-second clip moved less than the 3-second one). Any similarity-based consistency metric can therefore be won by a frozen video.
2. Appearance drift is invisible to motion metrics. We added **anchor similarity** (how close each frame stays to the original image) as the long-video metric.

The design rule that follows runs through the whole project: **report identity recovery next to motion, never alone.**

## 2. Related work

Training-free fixes for motion and coherence exist, and trained memory mechanisms exist. We found no work that studies the conditioning tokens an off-the-shelf LTX model already accepts as a memory slot. This is a gap statement from a non-systematic search, not a novelty proof.

| Work | Idea | Training needed | Relation to ours |
| --- | --- | --- | --- |
| [ALG, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Choi_Improving_Motion_in_Image-to-Video_Models_via_Adaptive_Low-Pass_Guidance_CVPR_2026_paper.html) | Low-pass filter the conditioning image early in sampling so image-to-video models move more | No | Adapted as low-pass conditioning (built, not yet run) |
| [FlowMo, arXiv 2506.01144](https://arxiv.org/abs/2506.01144) | Guide sampling toward lower temporal variance of predicted latents | No | Adapted from the abstract only, for image-to-video and few-step models (built, not yet run) |
| [Video-T1, arXiv 2503.18942](https://arxiv.org/pdf/2503.18942) | Test-time scaling: sample several videos, pick the best with a verifier | No | Our motion-gated best-of-N verifier (built, not yet run) |
| StoryMem | Keep a memory of earlier shots as latents fed back to the model, with shifted positions | Yes (LoRA) | Closest in spirit; we use native tokens with no training |
| FramePack | Compress past frames by importance, sample so errors do not accumulate | Yes | Related long-context approach; we test the zero-training end |
| Context-as-Memory | Condition generation on retrieved earlier frames for scene consistency | Yes | Same motivation, different mechanism |

Full citations for StoryMem, FramePack and Context-as-Memory are still to be added. We also looked at single-pass long-video methods ([Diff-VF, arXiv 2608.05976](https://arxiv.org/abs/2608.05976); [FreeSpec, arXiv 2605.06509](https://arxiv.org/html/2605.06509)) and did not build them, because they need model-specific attention changes we cannot validate without GPU time.

## 3. Approach

We use LTX-Video's own condition pipeline as the memory interface. No training, no change to weights. In diffusers 0.40.0 the pipeline accepts conditioning images at any `frame_index`, each with a `strength`. A single image placed anywhere except frame 0 becomes **extra tokens** that sit in front of the clip's own tokens, each with its own time coordinate (`frame_index / fps`). We verified in the library source and with tests against the real pipeline that there is no negative-index wrapping: `-12` means 12 frames before the clip and `N+12` means 12 frames after it. `strength` sets the noise level a token is held at: 1.0 keeps it clean at every step, lower values let the model treat it as partly noisy and edit it.

Four design questions are studied on top of this interface:

| Code | Question | What we vary |
| --- | --- | --- |
| D1 | Where should memory live on the time axis? | Five placements: `past` (-12), `early` (frame 4), `mid` (N/2), `end` (N-1), `future` (N+12) |
| D2 | How strongly should it be held? | Strength 0.5 and 1.0 on the grid, then 0.2 to 1.0 at the best placement; an age-decay policy for short-term memory |
| D3 | Can the memory's influence be amplified? | Memory guidance, below |
| D6 | Is chained memory better than one long pass? | A single 289-frame pass with native positions, and with the time axis compressed 1.5 times |

**Memory guidance (D3)** works like classifier-free guidance. The model runs twice per step, once with the memory tokens and once without, and the two predictions are extrapolated by a weight `w`. A weight of 1 is the ordinary run. It costs one extra forward pass per step.

```
v = v_without + w * (v_with - v_without)
```

### Evaluation protocol

Each choice blocks a specific way of fooling ourselves.

- **Drift-recovery probe.** The hand-off frame is a deliberately degraded copy of the original (blur, desaturation, darker, lower contrast, small shift). The memory token is the clean original. If the model uses memory, the clip moves back toward the original. This isolates "does the model use the token" from everything else.
- **Normalised recovery** = (similarity with memory - similarity without) / (1 - similarity without), over the last 25% of frames. 0 means no better than no memory; 1 means fully back to the original.
- **Motion floor.** A frozen video scores perfect similarity, so every recovery number is reported next to motion retention (clip motion divided by the no-memory clip's motion), and a setting only counts if it keeps at least 70% of baseline motion. Since this run we apply the floor **per image**, not to the mean (see Section 6).
- **Two feature families.** ResNet18 and DINOv2 similarity, because a claim that holds in one and not the other is weak.
- **Controls.** No memory, and the pipeline's own conditioning-noise setting at 0, 0.15 (default) and 0.3, as the strongest simple alternative.
- **Chains use real drift.** Four 3-second segments, each started from the previous one's last frame, so the probe's simulated drift is checked against real accumulated drift.
- **Blind A/B sheet** for human judgement, written before the answer key is opened.

## 4. Work completed to date

Only the baseline and the memory study have run on real weights. Everything else is built and tested but unrun, and the table says which is which.

| Work | What it is | Evidence level |
| --- | --- | --- |
| Baseline harness | Kaggle notebook for the 2B distilled model: prompt-length sweep, 3 s vs 8 s consistency with optical flow and identity drift, results log | Ran twice (2026-09-06, 2026-09-07). Run 1 had three measurement confounds that we fixed, so run 2 is the locked baseline |
| Larger-model load paths | Offline checks (no weights downloaded) that the LTX-Video 13B and LTX-2 19B checkpoints load correctly: key mapping, shapes, text encoder, scheduler, pipeline assembly | Verified offline; caught one wrong assumption of ours before it cost GPU time |
| Target-model correction | The intended next model is LTX-2 19B, not LTX-Video 13B; configs and docs corrected 2026-10-07 | Done |
| Five interventions | Low-pass conditioning, temporal-variance guidance, motion-gated best-of-N, anchor-gated chaining, motion-aware prompt expansion | Unit-tested against the real pipeline with tiny random weights; not run on real weights |
| Evaluation tools | Optical-flow motion, ResNet18 and DINOv2 anchor similarity, seam-jump ratio, drift-recovery probe, normalised recovery, paired summaries, bootstrap CIs, hypervolume, blind A/B sheet | Tested; used in the memory run |
| Memory study | Memory tokens, strength policies, memory guidance, single-pass control, probe and chain experiments in one notebook | Ran once on a Kaggle T4 (2026-10-14): 2 probe images, 1 chain image, 1 seed |
| Research kit | Release schedule, two-knob guidance, noise grid, keyframe bank with controller, pre-registered hypotheses (Section 7) | Built and tested; **not run on real weights** |
| Test suite | 146 automated tests, including full notebook runs on a tiny model and fp16 plus CPU-offload checks on CUDA | All passing |

Two engineering choices keep this trustworthy. The Kaggle notebooks embed the exact source files the tests run, so notebook and tests cannot drift apart. And the tests execute the real diffusers pipeline on tiny random weights, so a hook that works there is wired correctly, even though that says nothing about video quality.

## 5. Results

All memory results come from one Kaggle T4 run of the 2B distilled model (512x320, 24 fps, 8 steps, seed 42, 2026-10-14). The probe used 2 images (an astronaut and a highway scene) and 2-second clips; the chains used 1 image (the astronaut) and 12 seconds. **This is a pilot, not a significance test.** Raw data: `results/run_memory1/memory_results.json`.

### 5.1 Baseline (run 2, 2026-09-07)

- Prompt length is nearly free at inference: 5, 17 and 82 words took 22.8, 23.0 and 21.8 seconds for 49 frames, a spread of about 5%, within noise.
- Generation time scales sub-linearly with duration: 73 frames took 24.3 s and 193 frames took 33.0 s.
- On a calm prompt the 2B model barely moves, which is why every later metric is paired with a motion check.

### 5.2 Probe: where memory lives and how strongly (D1, D2)

Every placement changes the clip, so the model does read tokens outside its time window. The placements that recover the most identity are the ones that freeze the video. "Worst image" is the lower of the two per-image motion retentions.

| Setting | Recovery, DINOv2 | Recovery, ResNet18 | Motion kept, mean | Motion kept, worst image |
| --- | --- | --- | --- | --- |
| No memory | 0.00 | 0.00 | 1.00 | 1.00 |
| Conditioning noise 0.0 | 0.12 | 0.04 | 0.85 | 0.74 |
| Conditioning noise 0.3 | -0.10 | -0.07 | 1.11 | 1.00 |
| `past`, strength 1.0 | 0.60 | 0.31 | 0.51 | 0.51 |
| `early`, strength 0.5 | 0.34 | 0.05 | 1.10 | 0.59 |
| `early`, strength 0.85 | 0.34 | -0.03 | 1.32 | 0.46 |
| `mid`, strength 1.0 | 0.69 | 0.64 | 0.45 | 0.13 |
| `end`, strength 1.0 | 0.81 | 0.79 | 0.15 | 0.10 |
| `future`, strength 1.0 | 0.82 | 0.79 | 0.14 | 0.09 |

![Probe trade-off between identity recovery and motion retention](../results/run_memory1/memory_outputs/probe_tradeoff.png)

*Identity recovery against motion retention. The dotted vertical line is the 0.7 motion floor.*

Strength acts as a dial, but not a clean one. At the `early` placement, DINOv2 recovery ranged from 0.17 to 0.34 across strengths 0.2 to 1.0 without a monotonic trend, which with 2 images we read as noise rather than structure.

![Strength sweep at the early placement](../results/run_memory1/memory_outputs/strength_sweep.png)

*Strength sweep at the `early` placement: recovery and motion retention against memory strength.*

### 5.3 Memory guidance (D3)

Amplifying the memory made identity worse. On the two top `early` settings, weight 2 gave DINOv2 recovery -0.06 (strength 0.5, mean of two images) and 0.17 (strength 0.85); weight 4 gave -0.88 and -1.75. On the highway image motion stayed high (about 2.1 times baseline), so the model was moving away from the original image, not freezing. A plausible cause is that extrapolating past the with-memory prediction pushes the latents off the data manifold. We have not tested this.

### 5.4 Chains and the single-pass control (D6)

Twelve seconds (289 frames) on the astronaut image with real accumulated drift. "Identity" is DINOv2 similarity to the original image over the last quarter of the clip.

| Variant | Identity at end | Lowest identity | Motion (flow, px/step) | Seam-jump ratio | Time (s) |
| --- | --- | --- | --- | --- | --- |
| Naive chaining | 0.570 | 0.496 | 0.53 | 1.90 | 98 |
| Anchor memory | 0.518 | 0.444 | 1.03 | 2.22 | 100 |
| Anchor + previous frame, fixed strength | 0.495 | 0.444 | 0.96 | 0.51 | 101 |
| Anchor + previous frame, decaying strength | 0.475 | 0.403 | 0.90 | 0.59 | 102 |
| Anchor memory, guided (w = 2) | 0.561 | 0.375 | 1.06 | 3.34 | 114 |
| Single pass, native positions | 0.569 | 0.473 | 0.22 | none | 43 |
| Single pass, time axis compressed 1.5x | 0.519 | 0.429 | 0.22 | none | 43 |

![Identity to the original image over 12 seconds](../results/run_memory1/memory_outputs/chain_identity.png)

*Identity to the original image over 12 seconds. Dotted lines mark segment seams; dashed lines are single passes.*

Memory did not improve end-of-clip identity, and the memory variants move about twice as much as naive chaining, so part of their lower similarity is simply more motion. The single pass matches naive chaining on identity in under half the time, but it barely moves, so that is a weak comparison. Compressing the time axis made identity worse. Previous-frame memory was the one clear difference: the seam-jump ratio fell from 1.9 to about 0.5. Motion nearly doubled at the same time, which raises the denominator of that ratio.

### 5.5 Human check

The blind A/B sheet has 3 pairs. One rater (the author) has filled in two so far, before opening the key:

| Pair | Comparison | Preferred |
| --- | --- | --- |
| 0 | Astronaut probe: memory (`early`, 0.5) vs no memory | Memory |
| 1 | Highway probe: memory (`early`, 0.5) vs no memory | No memory |
| 2 | Astronaut 12 s chain: naive vs best memory variant | Not yet rated |

One of two completed pairs favours memory. This is anecdotal: one rater, two pairs, and the rater is not independent of the study. We do not use it to support any claim. A larger sheet is part of the plan.

## 6. Analysis and limitations

The evidence supports one solid claim and one open question: LTX-Video 2B reads memory tokens placed outside its time window, but we have not shown that this gives better identity without losing motion.

**What the evidence supports**

- **The tokens are used.** Every placement changed the clip and the effect grew with strength. Recovery reached 0.82 (DINOv2) and 0.79 (ResNet18) for `future` and `end`, so both feature families agree at the strong settings.
- **Strong recovery is mostly freezing.** Settings above 0.6 recovery keep between 14% and 51% of baseline motion. Without the motion check we would have reported `future` at strength 1.0 as the best configuration.
- **Memory pulls in two directions at once.** At `early` it raised motion (1.10 to 1.32 times baseline on average) while recovering modestly, which looks more like the effect of low-pass conditioning than a pure identity anchor. This is a hypothesis to test, not a finding.
- **Short-term memory may help seams.** Previous-frame memory cut the seam-jump ratio from 1.9 to about 0.5, on one clip.

**What it does not support**

- That memory improves long-video identity. Over 12 seconds every memory variant ended at or below naive chaining, and the comparison is confounded by motion (about 1.0 against 0.53).
- That `early` works. It passes the 0.7 floor only on the mean over images: the highway clip kept 1.61 times its baseline motion while the astronaut kept 0.59, below the floor. Its ResNet18 recovery is 0.05, so the two feature families disagree.
- That any setting keeps motion on every image. Applying the floor per image, no memory setting qualified.
- That memory guidance helps. It hurt identity at every weight we tried.

**Flaws found in our own pipeline**

- The selection rule applied the motion floor to the mean over images, which let one image hide a failure. This is **fixed** (commit `09dec32`): the floor is now applied to every (image, seed) unit, and the notebook's automatic "memory helped" verdict uses it. The numbers in this report were re-read with the per-image rule.
- An early test labelled `frame_index=-1` as the last frame. It is actually a coordinate before the clip, because the pipeline does not wrap negative indices. Documentation and placement design were corrected.
- Two bugs in the new keyframe bank and controller (a duplicate-merge that could discard the original image, and a controller that kept raising strength on a frozen clip) were caught by unit tests before any run.

**Limitations**

- Two probe images, one chain image, one seed. No confidence intervals, no significance claims.
- The probe uses simulated drift (blur, desaturation, shift). It is a causal test of whether the token is used, not a model of real drift, which is why chains use real drift.
- Everything is from the 2B distilled model with 8 steps and no classifier-free guidance, and may not transfer to the larger models.
- None of the five earlier interventions has run on real weights.
- DC/AC splitting in the research kit assumes the LTX-Video latent layout and is not valid on LTX-2 without verification.

## 7. Research kit: built, not yet run

After the first run we built a second experiment kit aimed directly at the findings above. It is committed (`09dec32`) and tested, and **no part of it has been run on real weights**. The full plan, including what was ported from our earlier HippoVoice memory work, is in `docs/RESEARCH_PLAN.md`; the runnable form is `notebooks/ltxv_memory_research.ipynb`.

| | Idea | Aimed at the finding that... |
| --- | --- | --- |
| R1 | **Release schedule:** memory is visible only during a window of denoising steps | memory shown at every step pins motion as well as identity |
| R2 | **Two-knob guidance:** split the memory's effect into a static part (temporal mean) and a dynamic part, and weight them separately | the best-recovery placements froze the clip and ordinary guidance hurt |
| R3 | Memory x conditioning-noise grid | memory might just be a perturbation |
| R4 | **Keyframe bank with a feedback controller**, plus a keep-everything control, over chains | memory did not help over 12 seconds and fixed strength has no feedback |

Five hypotheses with fixed pass/fail rules are written into the code (and tested) before any run, so results cannot be reinterpreted afterwards. A unit is an (image, seed) pair; "keeps motion" means at least 70% of baseline on every unit; fewer than 3 units (2 for chains) is always INCONCLUSIVE.

| # | Claim | Supported if |
| --- | --- | --- |
| H1 | Early-only memory keeps identity without freezing | an early window keeps >= 70% motion on every unit with recovery >= 0.25 |
| H2 | Damping the dynamic part of a freezing memory restores motion and keeps identity | a config with w_ac < 1 <= w_dc qualifies the same way |
| H3 | Boosting only the static part of a motion-preserving memory improves identity | gain >= 0.10 over the unguided base at >= 90% of its motion |
| H4 | Memory helps beyond the conditioning-noise knob | at >= 2 of 3 noise levels some memory setting qualifies with recovery >= 0.15 over the same noise without memory |
| H5 | Feedback-driven policies beat naive chaining at matched motion | final identity >= 0.05 above naive, motion within 0.8 to 1.25 times naive, on a majority of units |

The prior from the pilot is that some of these will come back NOT SUPPORTED. A clean negative result is still a result, and the report format shows exactly which parts of the idea space it closes. The bank borrows its salience-and-forgetting dynamics from HippoVoice; the benefit-gated reinforcement and the controller are new here. We make no stronger novelty claim than that.

## 8. Progress and plan

We estimate the project is about 40% complete: tooling, measurement protocol and a first real-weight result exist, while replicated evidence and the larger-model experiments do not.

| Workstream | Status |
| --- | --- |
| Baseline harness and measurement protocol | Done |
| Load paths for LTX-Video 13B and LTX-2 19B | Verified offline, not run |
| Memory tokens, strength policies, guidance, single-pass control | Built, tested, run once on 2B |
| Selection rule (per-image motion floor) | Fixed, tested |
| Evidence for or against memory | Pilot only: 2 images, 1 seed |
| Human evaluation | 2 of 3 pairs rated, one rater |
| Research kit R1 to R4 and hypotheses H1 to H5 | Built and tested, not run |
| Other interventions (low-pass, variance guidance, best-of-N, gated chaining) | Built and tested, not run |
| LTX-2 19B experiments | Not started; needs the college GPU |
| Final report and presentation | Not started |

Remaining work, in order:

1. **Run the research kit on Kaggle.** A smoke run on a tiny model first to validate the environment, then the real run (an untimed estimate of 2 to 2.5 hours on a T4, splittable by part). Read the five verdicts as written.
2. **Increase the data.** At least 3 images and 2 to 3 seeds per setting, and chains compared at matched motion so memory is not rewarded or punished for moving more.
3. **Test the motion hypothesis.** Low-pass conditioning alone, memory alone, and both, to see whether the `early` token acts as an identity anchor, a motion lever, or both.
4. **Replicate the seam result** on several clips.
5. **Collect human judgements** on a larger blind sheet before opening the key.
6. **Move to LTX-2 19B** on the college GPU: baseline first, then the best memory setups. LTX-2 has its own condition pipeline, so the token mechanics must be verified before any result is trusted.
7. **Write the final report.** Audio-conditioned consistency is deferred and will only be attempted if time allows.

Main risks:

- Memory may trade identity for motion at every setting on the 2B model. We would then report that as the result and test whether the larger model changes it.
- Real weights on LTX-2 may behave differently from the tiny-weight tests. Every notebook has a smoke mode that runs the whole thing on a tiny model before any GPU time is spent.
- Kaggle GPU quota and the college GPU's availability limit how many reruns we can do.

## 9. References and reproducibility

Every number in this report comes from files in the project repository, and the memory results can be regenerated from the notebook.

- **Code and results:** private GitHub repository `shivansh193/ltx-video-temporal-baseline`. Memory study at commit `dece530`, first real run committed at `438817f`, research kit at `09dec32`. Raw results: `results/run_memory1/memory_results.json`, with clips and plots beside it. The Kaggle run was a private kernel on a Tesla T4.
- **To reproduce:** run `notebooks/ltxv_memory_study.ipynb`. Setting `SMOKE_TEST` first runs the whole notebook on a tiny random model in a couple of minutes. The software stack is pinned to diffusers 0.40.0; the seed is 42.
- **Model:** `ltxv-2b-0.9.8-distilled` from `Lightricks/LTX-Video`, 1.92 billion transformer parameters, checked at load time.
- **Tests:** 146 automated tests, run with `pytest tests/`.

Papers linked in the text:

- Choi et al., [Improving Motion in Image-to-Video Models via Adaptive Low-Pass Guidance](https://openaccess.thecvf.com/content/CVPR2026/html/Choi_Improving_Motion_in_Image-to-Video_Models_via_Adaptive_Low-Pass_Guidance_CVPR_2026_paper.html), CVPR 2026.
- FlowMo, [arXiv 2506.01144](https://arxiv.org/abs/2506.01144).
- Video-T1, [arXiv 2503.18942](https://arxiv.org/pdf/2503.18942).
- Diff-VF, [arXiv 2608.05976](https://arxiv.org/abs/2608.05976), and FreeSpec, [arXiv 2605.06509](https://arxiv.org/html/2605.06509): single-pass long-video methods we reviewed but did not build.
- Hugging Face, [diffusers LTX-2 documentation](https://huggingface.co/docs/diffusers/main/en/api/pipelines/ltx2).

Still to be added: full citations for StoryMem, FramePack and Context-as-Memory.
