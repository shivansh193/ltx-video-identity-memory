# Research kit, first real run (Kaggle T4, LTX-Video 2B distilled, 2026-11-24)

Pre-registered rules (`ltx_baseline/memory_hypotheses.py`) applied unchanged. Pilot scale: 3 images x 2 seeds = 6 units for H1 to H4; **2 chain units** (astronaut and highway, seed 42) for H5. No confidence claims beyond what the table states. Raw data, clips and logs: `results/kaggle_ltxv-memory-research-release-split/` (H1 to H3) and `results/kaggle_ltxv-memory-research-chains-noise/` (H4, H5). Run on Kaggle account `manyabisht69`, private kernels.

## Verdicts

| # | Claim | Verdict | Evidence |
| --- | --- | --- | --- |
| H1 | Early-only memory keeps identity without freezing | **NOT SUPPORTED** | The only early-step window that kept motion on every unit (`early`, steps 0 to 25%) recovered 0.12 (bar 0.25). Windows that recovered more froze or dropped a unit below the floor (`future`, 0 to 75%: recovery 0.53 but worst-unit motion 0.08) |
| H2 | Damping the dynamic part restores motion and keeps identity | **NOT SUPPORTED** | Best damped config `end@1.0, w_ac=0.5`: recovery 0.79 but worst-unit motion 0.08. Setting w_ac=0 cut recovery (0.44 to 0.63) without restoring motion (0.08 to 0.09 worst unit) |
| H3 | Boosting only the static part improves identity | **NOT SUPPORTED** | `early@0.5, w_dc=2`: gain -0.10 (90% CI -0.25 to +0.05) vs the unguided base. The isotropic control was worse (-0.17) |
| H4 | Memory helps beyond the conditioning-noise knob | **NOT SUPPORTED** | At none of noise 0, 0.15, 0.3 does any memory setting keep motion on every unit. Best motion-keeping setting (`early@0.5`) has worst-unit motion 0.59 to 0.61 |
| H5 | Feedback-driven policies beat naive chaining at matched motion | **NOT SUPPORTED** | 0 of 2 units pass for every policy. Closest: `hippo` (+0.020 at 0.79x motion on astronaut; +0.087 at 1.68x motion on highway) |

## What the numbers say

* **Release schedule (R1).** Letting the model see the memory for only part of the denoising does not decouple identity from motion. `future` memory frozen the clip even when released after 50% of the steps (worst-unit motion 0.06), so the motion is set in the early steps. Showing memory only in the second half (50 to 100%) kept more motion (`future` 0.78 mean, `past` 0.87 mean) but recovery was lower and the worst unit still fell below the floor.
* **Two-knob guidance (R2).** The temporal mean of the memory's effect (DC) is not what freezes the clip: damping the dynamic part did not restore motion, and boosting the static part made identity worse. This contradicts the hypothesis that motivated the split; on this model the DC/AC split does not separate identity from motion.
* **Noise control (R3).** Conditioning noise (0, 0.15, 0.3) changes memory's effect little, and no memory setting that preserves motion beats it.
* **Chains (R4).** Over 12 s, `hippo` was the only policy that matched or beat naive chaining on identity on both units, but at different motion (0.79x and 1.68x of naive), so it does not meet the matched-motion rule. Every other policy sits below naive on the astronaut unit by 0.04 to 0.14. This is 2 units; treat it as a lead for the larger run, not a result.
* **Consistent with the first run:** strong memory placements (`end`, `future`) recover 0.7 to 0.8 identity and keep under 20% of baseline motion; `early` keeps motion but recovers 0.1 to 0.35.

## What this does and does not show

* Supports: on the 2B distilled model, with these four training-free memory levers, identity recovery and motion trade off against each other and none of the levers breaks the trade-off at this pilot size.
* Does not show: that memory cannot help on LTX-2 19B; that a different lever would not break the trade-off; that `hippo` is better than naive (2 units, unmatched motion).
* The probe drift is simulated (blur, desaturation, shift); chains use real drift but only 2 units. One seed in the chains. No human ratings: the blind A/B sheet was not generated because no config or chain earned a comparison.

## Provenance and bugs fixed on the way

* First full run (single kernel) failed after about 30 min. Cause, from the diagnostic run's log: the notebook kept every clip's frames in RAM (host RAM climbed by roughly 0.1 GB per clip against Kaggle's 29 GB). Clips are now written to disk as generated. The two runs above held host RAM flat at 24 to 25 GB across 186 and about 100 clips.
* Added to every Kaggle push: `run_log.txt` (stdout and tracebacks) and `partial_rows.json`, because Kaggle's CLI returns an empty log for a failed run.
* Diagnostic half-size release run: `results/kaggle_ltxv-memory-research-quick-release/` (superseded by the full release run).
