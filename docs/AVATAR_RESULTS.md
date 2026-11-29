# Avatar mode and face + memory: results so far (LTX-Video 2B distilled, Kaggle T4)

Idea: frame 0 is the identity baseline; only the pixels that must change are generated, everything else is held at frame 0
(`ltx_baseline/avatar.py`, notebook `notebooks/ltxv_avatar.ipynb`, rules fixed in `ltx_baseline/avatar_hypotheses.py`).
Pilot scale throughout: read the clips, do not trust the verdicts alone.

## Run 2: avatar mode (portrait + cat, 2 seeds, 3 s clips; 4 chains x 3 s) -- `results/kaggle_ltxv-avatar/`
(Run 1 is kept as `..._VOID_prompt_mismatch`: its prompts described a different scene than frame 0, so the whole frame was rebuilt.)

| Claim | Verdict |
|---|---|
| A1 pinning latents during denoising beats pasting afterwards | NOT SUPPORTED (same seam as paste, 0/3) |
| A2 only the required pixels change, motion kept | NOT SUPPORTED (automatic change mask covers 42-100% of the frame because the model zooms/moves the camera) |
| A3 avatar chains beat naive chains on identity | NOT SUPPORTED on global identity |

What did hold: background drift. Avatar chains kept the background at exactly 0 drift for 12 s; naive chains drifted to about 22 (cat) and
53 (portrait) on a 0-255 scale. An explicit face box (`face_pin`) changed 14% of pixels against 57% for the plain clip.
What did not: identity of the moving subject. Face-crop DINOv2 (late frames) was about the same with or without avatar mode
(plain 0.788 / 0.831, face_pin 0.787 / 0.839 on the two portrait seeds). The global DINO gain (0.889 -> 0.958) is the held background, not the face.

## Run 3: face box + memory tokens (portrait only, 4 seeds, 2 chains x 12 s) -- `results/kaggle_ltxv-avatar-facemem/`
Everything outside the face box pasted back to frame 0; frame 0 re-injected as a memory token. Scored on the face crop and flow inside the box.

| Claim | Verdict | Evidence |
|---|---|---|
| B1 memory raises face identity in single 3 s clips | NOT SUPPORTED | 0-1 of 4 seeds pass for every variant; mean change -0.033 to +0.017; seed 42 got clearly worse (0.77 -> 0.67 with `past1.0`) |
| B2 memory stops identity drifting along a 12 s chain | SUPPORTED (2 chains) | `early1.0` +0.177 (motion x1.13), `past1.0` +0.131 (motion x0.80) on both chains |

In the strips (`memory_outputs/chain_face_strips.png`) the no-memory chain ends as a different, younger woman with a different haircut;
the memory chains keep the haircut and face shape, but still wobble in between and the head can leave the fixed box.

Caveats: one identity (seeds are not people); 2 chain units; 4 variants tried, no multiple-comparison correction; 2B distilled only; the
fixed face box is a weakness of the method (head leaves it), not of memory.

Files: each run folder has `avatar_results.json` (every row), `avatar_REPORT.md`, the figures and the clips in `memory_outputs/`.

## Run 4: head tracking and identity-gated best-of-3, and the naive baseline (portrait, 3 chains x 12 s) -- `results/kaggle_ltxv-avatar-gated/`, `results/kaggle_ltxv-avatar-naive/`
Variants share the per-segment seeds; `naive` has no paste and no memory; `base` pastes outside the face box; `fixed` adds the early memory token; `gated_tracked` adds head tracking and best-of-3 selection.
Mean over the 3 chains (face-crop DINOv2 to frame 0; held-out = ResNet18 on the same crop, never used for selection):

| Variant | Late identity | Worst frame | Held-out | Face motion | BG drift (end) |
|---|---|---|---|---|---|
| naive | 0.52 | 0.46 | 0.85 | 0.092 | 71.0 |
| base | 0.56 | 0.50 | 0.85 | 0.076 | 0.0 |
| fixed (memory) | 0.77 | 0.50 | 0.91 | 0.079 | 0.0 |
| gated_tracked | 0.82 | 0.68 | 0.91 | 0.069 | 0.0 |

The memory token carries most of the late-identity gain (+0.20 of +0.29). The background hold makes the background exact and adds +0.04 on average (it is below naive on chain 3). Tracking plus selection adds +0.05 late and +0.18 on the worst frame. Full-method face motion is 0.75 of naive's.

| Claim | Verdict |
|---|---|
| C1 tracking and best-of-3 add to memory (+0.05 DINOv2 and +0.01 held-out, majority of chains) | NOT SUPPORTED (0/3; held-out +0.002) |

Caveats: one identity (the 3 chains are seeds of the same face); 2B distilled only; no human ratings; the naive reference was added after the pre-registered runs, so the ablation is descriptive; best-of-3 selects on the DINOv2 score it is scored on.

## Run 5: replication on two other people (3 chains x 12 s each) -- `results/kaggle_ltxv-avatar-idents/`
Public-domain NASA portraits (`assets/identities/`): Identity 2 (a man, `cockrell`) and Identity 3 (a woman, `jemison`). Same four chains, prompts and per-segment seeds as run 4; one common region for the motion metric. Rules D1 (full method) and D2 (memory token alone) were fixed in `ltx_baseline/avatar_hypotheses.py` before the run.

| Identity | Variant | Late | Worst | Held-out | Face motion |
|---|---|---|---|---|---|
| 2 | naive | 0.87 | 0.84 | 0.89 | 0.049 |
| 2 | memory (fixed) | 0.92 | 0.87 | 0.94 | 0.038 |
| 2 | full (gated_tracked) | 0.92 | 0.88 | 0.94 | 0.030 |
| 3 | naive | 0.67 | 0.49 | 0.82 | 0.097 |
| 3 | memory (fixed) | 0.83 | 0.68 | 0.89 | 0.095 |
| 3 | full (gated_tracked) | 0.86 | 0.79 | 0.90 | 0.082 |

| Claim | Verdict | Evidence |
|---|---|---|
| D1 full method beats naive on new identities | NOT SUPPORTED | Identity 2: 0/3 chains pass (DINO +0.05, face motion x0.63); Identity 3: 2/3 pass (DINO +0.19, held-out +0.08, motion x0.86) |
| D2 memory token alone beats naive on new identities | NOT SUPPORTED | Identity 2: 0/3 pass (DINO +0.05); Identity 3: 3/3 pass (DINO +0.17, held-out +0.07, motion x0.99) |

Reading: both metrics improve on both people and the background drift is 0 instead of about 30, but the gain is large only where naive chaining drifts a lot (Identity 3) and small where it barely does (Identity 2, naive already 0.87). The full method cuts Identity 2's face motion to about 0.6 of naive's. On Identity 2 the naive chain visibly turns him into a younger man while its face-crop DINOv2 stays at 0.87, so the metric understates drift there. Three identities with three seeds each is still a pilot; the claim "it generalises" is not supported by the rule as written.

## Human check (blind A/B, `docs/rating_form/`, answers in `results/human_ratings_endsem.json`)
One rater, 6 pairs, 2 questions each. She answered B to all 12 questions; B was the full method in 3 of 6 pairs, so the preference is at chance and the answers are treated as uninformative (position bias or a clip that did not play). A repeat needs several raters and controls (a swapped repeat pair, an obviously degraded clip).

## Run 6: face-recognition re-score, adaptive memory, restart baseline, 24 s chains -- `results/rescore_facenet.json`, `results/kaggle_ltxv-avatar-adapt-long/`
**FaceNet re-score (post hoc, no new generation).** Late FaceNet identity rises with the memory token on all three people (+0.17, +0.25, +0.46 over naive chaining); the background hold alone does not help on this score. Exploratory: added after the DINOv2 rules had been run.

**Adaptive memory, restart, long chains** (parts `adapt` and `long`; 3 identities x 3 chains x 12 s for naive / restart / fixed / adaptive, and 1 chain x 24 s per identity for naive / fixed / adaptive). Adaptive strength: 0 below drift 0.10, linear to 1.0 at 0.30, token omitted below 0.05; drift = 1 - face-crop identity of the hand-off frame.

| Identity | Method | Late (DINOv2) | FR late | Motion | Seam jump |
|---|---|---|---|---|---|
| 1 | naive / restart / fixed / adaptive | 0.52 / 0.78 / 0.77 / 0.81 | 0.43 / 0.65 / 0.60 / 0.64 | 0.092 / 0.113 / 0.104 / 0.106 | 2.6 / 18.4 / 5.2 / 6.5 |
| 2 | naive / restart / fixed / adaptive | 0.87 / 0.95 / 0.92 / 0.85 | 0.46 / 0.82 / 0.71 / 0.49 | 0.052 / 0.036 / 0.042 / 0.060 | 3.5 / 18.4 / 5.5 / 3.8 |
| 3 | naive / restart / fixed / adaptive | 0.67 / 0.91 / 0.83 / 0.78 | 0.31 / 0.84 / 0.76 / 0.58 | 0.102 / 0.084 / 0.102 / 0.111 | 1.7 / 18.9 / 3.7 / 3.4 |

| Claim | Verdict | Evidence |
|---|---|---|
| E1 adaptive keeps always-on identity (within 0.03) without losing motion | NOT SUPPORTED | 1/9 chains; identity -0.029, motion x1.21 |
| E2 restart's seam jump >= 1.5x adaptive's, adaptive within 0.10 of restart | SUPPORTED | 6/9 chains; restart seam x4.76; the restart seam is large by construction |
| F1 always-on memory >= naive + 0.10 after 24 s | SUPPORTED | 3/3 identities (+0.11, +0.32, +0.33) |
| F2 adaptive memory >= naive + 0.10 after 24 s | SUPPORTED | 2/3 identities (+0.04, +0.23, +0.29) |

Reading: the new idea did not beat always-on memory. On Identity 2 the controller used the token in only 17% of segments because DINOv2 barely registers the change in his face, while FaceNet does (adaptive FR 0.49 vs 0.71 for always-on): the drift signal inherits the metric's blind spot. Restart has the highest identity on two of three people but its seam jump is ~18 (vs 3.4-6.5); seam is a motion metric, not human-checked. Memory keeps working at 24 s. Caveats: 3 identities, long chains are single clips, FaceNet columns post hoc, 2B model only, no usable human ratings. Next test: drive the adaptive strength from a face-recognition score (not run).

## Run 7: adaptive memory driven by FaceNet (3 identities x 3 chains x 12 s) -- `results/kaggle_ltxv-avatar-adaptfr/`
Same controller as E1 but the drift is 1 - FaceNet similarity of the hand-off face; thresholds 0.15 / 0.45 (no memory above similarity 0.85, full strength from 0.55), fixed before the run from the earlier re-score. Always-on and the DINOv2-driven controller were re-run beside it; their numbers reproduced Run 6 exactly (same seeds).

| Identity | Method | FaceNet late | DINOv2 late | Motion | Token used |
|---|---|---|---|---|---|
| 1 | always-on / adaptive (DINOv2) / adaptive (FaceNet) | 0.60 / 0.64 / 0.63 | 0.77 / 0.81 / 0.80 | 0.104 / 0.106 / 0.124 | 100 / 67 / 75 % |
| 2 | same | 0.71 / 0.49 / 0.73 | 0.92 / 0.85 / 0.91 | 0.042 / 0.060 / 0.050 | 100 / 17 / 75 % |
| 3 | same | 0.76 / 0.58 / 0.65 | 0.83 / 0.78 / 0.83 | 0.102 / 0.111 / 0.110 | 100 / 67 / 75 % |

| Claim | Verdict | Evidence |
|---|---|---|
| G1 FaceNet-driven adaptive memory within 0.03 of always-on on FaceNet identity, motion kept | SUPPORTED (narrow) | 5/9 chains; FaceNet -0.022, motion x1.16; fails: 3 Identity-3 chains, 1 Identity-2 chain |
| G2 FaceNet-driven beats DINOv2-driven by 0.05 on FaceNet | SUPPORTED | 6/9 chains; +0.097 |

Reading: the failure of E1 is repaired on Identity 2. Caveats: FaceNet is both signal and judge (DINOv2, which does not drive it, agrees); the saving is small (the token is used in 75% of segments, the first segment never; the controller switches it on in almost every later segment, mean strength ~0.5-0.6); part of the motion gain may come from omitting the redundant first-segment token, which was not separated; 9 chains from 3 people. Default recommendation stays always-on memory.
