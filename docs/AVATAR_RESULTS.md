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
