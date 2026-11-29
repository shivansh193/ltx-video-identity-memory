# Avatar mode: verdicts

| # | Claim | Verdict | Evidence |
| --- | --- | --- | --- |
| A1 | Pinning the background during denoising beats pasting it back afterwards | **INCONCLUSIVE** | only 0 unit(s) < 3 |
| A2 | Only the required pixels change, and the motion inside them survives | **INCONCLUSIVE** | only 0 unit(s) < 3 |
| A3 | Avatar chaining beats naive chaining on identity at matched motion, with a held background | **INCONCLUSIVE** | only 0 chain unit(s) < 2 |
| E1 | Drift-driven memory strength keeps the identity of always-on memory without costing motion | **NOT SUPPORTED** | 1/9 chains pass, identity -0.029 vs fixed, face motion x1.21 vs fixed |
| E2 | Chaining with adaptive memory has a far smoother seam than restarting from the photo, at nearly the same identity | **SUPPORTED** | 6/9 chains pass, restart's seam jump x4.76 of adaptive's, identity -0.070 vs restart |
| F1 | The fixed memory variant still holds the face after a long chain (well beyond 12 s) | **SUPPORTED** | 3/3 identities pass (cockrell#g0: +0.112; jemison#g0: +0.315; portrait#g0: +0.333) |
| F2 | The adaptive memory variant still holds the face after a long chain (well beyond 12 s) | **SUPPORTED** | 2/3 identities pass (cockrell#g0: +0.035; jemison#g0: +0.229; portrait#g0: +0.290) |

Rules (fixed before the run):
- A1: on a majority of units where pasting leaves a visible seam (seam ratio - 1 > 0.05), pinning cuts that excess by >= 25%, and keeps >= 0.7 of the pasted clip's region motion on every unit
- A2: pinned clip changes <= 0.5x the pixels the unconstrained clip changes on a majority of units, background drift <= 1.0 (0-255) on every unit, region motion >= 0.7 of the unconstrained clip on every unit
- A3: an avatar chain ends >= 0.05 above naive chaining on identity, with region motion >= 0.7 of naive's and final background drift <= 0.5x naive's, on a majority of chain units
- E1: on >= 6 chains, `adaptive` ends >= (`fixed` - 0.03) on face-crop DINOv2 AND keeps at least `fixed`'s face motion, on a majority of chains
- E2: on >= 6 chains, `restart`'s seam-jump ratio is >= 1.5x `adaptive`'s AND `adaptive` ends >= (`restart` - 0.1) on face-crop DINOv2, on a majority of chains
- F1: on >= 2 identities, after a long chain `fixed` ends >= 0.1 above `naive` on face-crop DINOv2, on a majority of identities
- F2: on >= 2 identities, after a long chain `adaptive` ends >= 0.1 above `naive` on face-crop DINOv2, on a majority of identities

Caution: clip units = 0, chain units = 0, face-memory units = 0 (chains 0), gated chain units = 0 (ONE identity, seeds are not people), new identities = 0 -- a pilot. Look at the clips before believing any verdict.
