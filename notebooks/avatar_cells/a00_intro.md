# Avatar mode for LTX-Video: frame 0 is the baseline, only the required pixels change

**Why this notebook exists.** The memory study (`docs/RESEARCH_RESULTS_RUN1.md`) tried five ways of pulling a clip back toward its anchor through the conditioning-token channel: placement, strength, guidance, release schedules, a static/dynamic split. All five trade identity for motion, because a clean anchor token acts like a keyframe the model copies. This notebook takes the other route, **identity by construction**: the part of the picture that should not change is held at frame 0, and only the region that has to move is generated.

## What is compared (per image × seed)

| Variant | What it is |
|---|---|
| `plain` | LTX image-to-video from frame 0, nothing else (the reference for "how much did it change") |
| `composite` | `plain`, then the reference pasted back outside the *change mask* (post-hoc patch) |
| `pin_only` | a second generation, same seed, where outside the change mask the latents are **pinned to the noised reference at every denoising step** (inpainting-style, `LatentPin`); the model generates the region in harmony with a still background |
| `pin` | `pin_only` + the pixel paste, so the outside is bit-exact |
| `face_pin` | like `pin`, but the region is a detected face/head box instead of the automatic mask (only if a face is found) |

The **change mask** is automatic: the pixels that the unconstrained clip actually moves (a temporal quantile of |frame − frame 0|, thresholded, cleaned, feathered). It is a static spatial union. The latent grid is coarse (one token = 32 px), so the pin has a one-token margin and the paste does the exact work at pixel level.

## Chains (the original problem)

Long clips drift because every hand-off passes on a slightly degraded frame. Here every segment gets the same treatment against its own hand-off: draft → change mask → pin (or paste) everything else to the hand-off. By induction the background never leaves the original image; only the region can drift.

| Variant | |
|---|---|
| `naive` | ordinary chaining |
| `avatar_composite` | each segment: draft, mask, paste |
| `avatar_pin` | each segment: draft, mask, pinned regeneration, paste |

## Pre-registered hypotheses (`ltx_baseline/avatar_hypotheses.py`)

Common rules: a unit is an (image, seed) pair; "keeps motion" = ≥ 70 % of the comparison clip's motion **inside the same region** on every unit; fewer than 3 units (2 for chains) → INCONCLUSIVE.

| # | Claim | Rule |
|---|---|---|
| A1 | Pinning beats pasting | where pasting leaves a visible seam, pinning cuts the seam excess by ≥ 25 % on a majority, without losing region motion |
| A2 | Only the required pixels change | ≤ 0.5× the changed pixels of `plain` on a majority, background drift ≤ 1 (0-255) and region motion ≥ 70 % on every unit |
| A3 | Avatar chains beat naive chains | ≥ +0.05 identity, region motion ≥ 70 % of naive, final background drift ≤ 0.5× naive, on a majority of chain units |

## How to read it
* The honest risk: an exact background is trivial to get by freezing everything. Every number is next to **region motion** and the per-unit floor exists for that reason.
* The automatic mask depends on the model moving the right thing. The area of every mask is printed; a mask covering most of the frame means the prompt did not keep the camera still, and the comparison is then not about an avatar.
* The pin was unit-tested against the real diffusers pipeline on tiny random weights (it holds the pinned region to the reference decode). **None of it has run on real weights before this notebook.**
