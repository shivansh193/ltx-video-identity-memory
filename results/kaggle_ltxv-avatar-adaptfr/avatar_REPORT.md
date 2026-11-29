# Avatar mode: verdicts

| # | Claim | Verdict | Evidence |
| --- | --- | --- | --- |
| A1 | Pinning the background during denoising beats pasting it back afterwards | **INCONCLUSIVE** | only 0 unit(s) < 3 |
| A2 | Only the required pixels change, and the motion inside them survives | **INCONCLUSIVE** | only 0 unit(s) < 3 |
| A3 | Avatar chaining beats naive chaining on identity at matched motion, with a held background | **INCONCLUSIVE** | only 0 chain unit(s) < 2 |
| G1 | Memory strength driven by a face-recognition score keeps the identity of always-on memory without costing motion | **SUPPORTED** | 5/9 chains pass, FaceNet identity -0.022 vs fixed, face motion x1.16 vs fixed |
| G2 | Driving adaptive memory with a face-recognition score beats driving it with DINOv2 | **SUPPORTED** | 6/9 chains pass, FaceNet identity +0.097 vs adaptive |

Rules (fixed before the run):
- A1: on a majority of units where pasting leaves a visible seam (seam ratio - 1 > 0.05), pinning cuts that excess by >= 25%, and keeps >= 0.7 of the pasted clip's region motion on every unit
- A2: pinned clip changes <= 0.5x the pixels the unconstrained clip changes on a majority of units, background drift <= 1.0 (0-255) on every unit, region motion >= 0.7 of the unconstrained clip on every unit
- A3: an avatar chain ends >= 0.05 above naive chaining on identity, with region motion >= 0.7 of naive's and final background drift <= 0.5x naive's, on a majority of chain units
- G1: on >= 6 chains, `adaptive_fr` (strength driven by FaceNet drift) ends >= (`fixed` - 0.03) on FaceNet identity AND keeps at least `fixed`'s face motion, on a majority of chains
- G2: on >= 6 chains, `adaptive_fr` ends >= (`adaptive` + 0.05) on FaceNet identity, on a majority of chains (`adaptive` is the same controller driven by DINOv2 drift)

Caution: clip units = 0, chain units = 0, face-memory units = 0 (chains 0), gated chain units = 0 (ONE identity, seeds are not people), new identities = 0 -- a pilot. Look at the clips before believing any verdict.
