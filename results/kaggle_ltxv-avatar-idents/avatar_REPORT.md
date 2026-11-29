# Avatar mode: verdicts

| # | Claim | Verdict | Evidence |
| --- | --- | --- | --- |
| A1 | Pinning the background during denoising beats pasting it back afterwards | **INCONCLUSIVE** | only 0 unit(s) < 3 |
| A2 | Only the required pixels change, and the motion inside them survives | **INCONCLUSIVE** | only 0 unit(s) < 3 |
| A3 | Avatar chaining beats naive chaining on identity at matched motion, with a held background | **INCONCLUSIVE** | only 0 chain unit(s) < 2 |
| D1 | The full method beats naive chaining on identities it was not developed on | **NOT SUPPORTED** | cockrell: 0/3 chains pass, DINO +0.052, held-out +0.051, face motion x0.63; jemison: 2/3 chains pass, DINO +0.192, held-out +0.077, face motion x0.86 |
| D2 | The memory token alone beats naive chaining on identities it was not developed on | **NOT SUPPORTED** | cockrell: 0/3 chains pass, DINO +0.052, held-out +0.051, face motion x0.82; jemison: 3/3 chains pass, DINO +0.166, held-out +0.070, face motion x0.99 |

Rules (fixed before the run):
- A1: on a majority of units where pasting leaves a visible seam (seam ratio - 1 > 0.05), pinning cuts that excess by >= 25%, and keeps >= 0.7 of the pasted clip's region motion on every unit
- A2: pinned clip changes <= 0.5x the pixels the unconstrained clip changes on a majority of units, background drift <= 1.0 (0-255) on every unit, region motion >= 0.7 of the unconstrained clip on every unit
- A3: an avatar chain ends >= 0.05 above naive chaining on identity, with region motion >= 0.7 of naive's and final background drift <= 0.5x naive's, on a majority of chain units
- D1: on >= 2 identities not used to develop the method, `gated_tracked` ends a chain >= 0.1 above `naive` on face-crop DINOv2 AND >= 0.02 on the held-out ResNet18 face-crop metric, with >= 0.7 of its face motion; a chain passes on all three, an identity passes when a majority of its chains (at least 2) pass, and the claim holds when a majority of identities pass
- D2: on >= 2 identities not used to develop the method, `fixed` ends a chain >= 0.1 above `naive` on face-crop DINOv2 AND >= 0.02 on the held-out ResNet18 face-crop metric, with >= 0.7 of its face motion; a chain passes on all three, an identity passes when a majority of its chains (at least 2) pass, and the claim holds when a majority of identities pass

Caution: clip units = 0, chain units = 0, face-memory units = 0 (chains 0), gated chain units = 0 (ONE identity, seeds are not people), new identities = 2 -- a pilot. Look at the clips before believing any verdict.
