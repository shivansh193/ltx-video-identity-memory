# Avatar mode: verdicts

| # | Claim | Verdict | Evidence |
| --- | --- | --- | --- |
| A1 | Pinning the background during denoising beats pasting it back afterwards | **NOT SUPPORTED** | seam excess cut on 0/3 units (mean paste 1.22 -> pin 1.22); worst-unit region motion vs paste 0.98 |
| A2 | Only the required pixels change, and the motion inside them survives | **NOT SUPPORTED** | changed pixels x0.95 of the unconstrained clip (<= 0.5x on 0/4); worst-unit background drift 0.00; worst-unit region motion kept 0.98 |
| A3 | Avatar chaining beats naive chaining on identity at matched motion, with a held background | **NOT SUPPORTED** | avatar_composite: 0/2 units pass, gain +0.013, region motion x1.12, bg drift x0.00; avatar_pin: 0/2 units pass, gain -0.015, region motion x1.02, bg drift x0.00 |

Rules (fixed before the run):
- A1: on a majority of units where pasting leaves a visible seam (seam ratio - 1 > 0.05), pinning cuts that excess by >= 25%, and keeps >= 0.7 of the pasted clip's region motion on every unit
- A2: pinned clip changes <= 0.5x the pixels the unconstrained clip changes on a majority of units, background drift <= 1.0 (0-255) on every unit, region motion >= 0.7 of the unconstrained clip on every unit
- A3: an avatar chain ends >= 0.05 above naive chaining on identity, with region motion >= 0.7 of naive's and final background drift <= 0.5x naive's, on a majority of chain units

Caution: clip units = 4, chain units = 2 -- a pilot. Look at the clips before believing any verdict.
