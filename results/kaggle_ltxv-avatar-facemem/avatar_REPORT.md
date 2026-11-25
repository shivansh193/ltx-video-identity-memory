# Avatar mode: verdicts

| # | Claim | Verdict | Evidence |
| --- | --- | --- | --- |
| A1 | Pinning the background during denoising beats pasting it back afterwards | **INCONCLUSIVE** | only 0 unit(s) < 3 |
| A2 | Only the required pixels change, and the motion inside them survives | **INCONCLUSIVE** | only 0 unit(s) < 3 |
| A3 | Avatar chaining beats naive chaining on identity at matched motion, with a held background | **INCONCLUSIVE** | only 0 chain unit(s) < 2 |
| B1 | Memory tokens fix the face identity once the problem is confined to the face | **NOT SUPPORTED** | early0.5: 1/4 units pass, face identity +0.017, face motion x1.01; early1.0: 1/4 units pass, face identity +0.010, face motion x0.91; past0.5: 0/4 units pass, face identity -0.033, face motion x1.08; past1.0: 0/4 units pass, face identity -0.019, face motion x1.07  [4 variants tried, no multiple-comparison correction] |
| B2 | Memory tokens stop the face identity drifting along a chain | **SUPPORTED** | early1.0: 2/2 units pass, face identity +0.177, face motion x1.13; past1.0: 2/2 units pass, face identity +0.131, face motion x0.80 |

Rules (fixed before the run):
- A1: on a majority of units where pasting leaves a visible seam (seam ratio - 1 > 0.05), pinning cuts that excess by >= 25%, and keeps >= 0.7 of the pasted clip's region motion on every unit
- A2: pinned clip changes <= 0.5x the pixels the unconstrained clip changes on a majority of units, background drift <= 1.0 (0-255) on every unit, region motion >= 0.7 of the unconstrained clip on every unit
- A3: an avatar chain ends >= 0.05 above naive chaining on identity, with region motion >= 0.7 of naive's and final background drift <= 0.5x naive's, on a majority of chain units
- B1: with the background held outside the face box, a memory-token variant raises face-crop identity (late frames) by >= 0.03 over the no-memory clip while keeping >= 0.7 of its face-region motion, on a majority of units (uncorrected over the variants tried)
- B2: in a chain, a memory-token variant ends >= 0.05 above the no-memory chain on face-crop identity (late frames) with >= 0.7 of its face motion, on a majority of chain units (and at least 2 units)

Caution: clip units = 0, chain units = 0, face-memory units = 4 (chains 2; ONE identity, seeds are not people) -- a pilot. Look at the clips before believing any verdict.
