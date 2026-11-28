# Avatar mode: verdicts

| # | Claim | Verdict | Evidence |
| --- | --- | --- | --- |
| A1 | Pinning the background during denoising beats pasting it back afterwards | **INCONCLUSIVE** | only 0 unit(s) < 3 |
| A2 | Only the required pixels change, and the motion inside them survives | **INCONCLUSIVE** | only 0 unit(s) < 3 |
| A3 | Avatar chaining beats naive chaining on identity at matched motion, with a held background | **INCONCLUSIVE** | only 0 chain unit(s) < 2 |
| C1 | Head tracking and identity-gated selection improve the chained face beyond a fixed box with memory | **NOT SUPPORTED** | base: 0/3 pass, DINO -0.203, held-out -0.054, face motion x0.98; gated: 0/3 pass, DINO +0.031, held-out +0.000, face motion x0.87; gated_tracked: 0/3 pass, DINO +0.048, held-out +0.002, face motion x0.90; tracked: 0/3 pass, DINO -0.006, held-out -0.005, face motion x1.11 |

Rules (fixed before the run):
- A1: on a majority of units where pasting leaves a visible seam (seam ratio - 1 > 0.05), pinning cuts that excess by >= 25%, and keeps >= 0.7 of the pasted clip's region motion on every unit
- A2: pinned clip changes <= 0.5x the pixels the unconstrained clip changes on a majority of units, background drift <= 1.0 (0-255) on every unit, region motion >= 0.7 of the unconstrained clip on every unit
- A3: an avatar chain ends >= 0.05 above naive chaining on identity, with region motion >= 0.7 of naive's and final background drift <= 0.5x naive's, on a majority of chain units
- C1: on >= 3 chain units, a variant (head tracking and/or best-of-N face-identity selection) ends >= 0.05 above the `fixed` chain on face-crop DINOv2 (the metric selection used) AND >= 0.01 on a held-out identity metric the selection never saw (ResNet18 face crop), with >= 0.7 of its face motion, on a majority of units

Caution: clip units = 0, chain units = 0, face-memory units = 0 (chains 0), gated chain units = 3 (ONE identity, seeds are not people) -- a pilot. Look at the clips before believing any verdict.
