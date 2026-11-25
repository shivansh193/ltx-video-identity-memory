# Memory research kit: verdicts

Model `2b_distilled`, 512x320 @ 24 fps, 8 steps; units = 3 (image x seed), chain units = 1. A pilot: verdicts are decision-rule outputs, not significance tests.

| # | Claim | Verdict | Evidence |
| --- | --- | --- | --- |
| H1 | Early-only memory keeps identity without freezing | **NOT SUPPORTED** | no early-only window qualifies; closest future@1.0|win0.00-0.50: recovery +0.23, worst-unit motion 0.06 |
| H2 | Damping the dynamic part of a freezing memory restores motion | **INCONCLUSIVE** | part not run |
| H3 | Boosting only the static part improves identity cheaply | **INCONCLUSIVE** | part not run |
| H4 | Memory helps beyond the conditioning-noise knob | **INCONCLUSIVE** | part not run |
| H5 | Feedback-driven policies beat naive chaining at matched motion | **INCONCLUSIVE** | part not run |

Rules (fixed before the run):
- H1: some early-only window (starts at 0, ends < 1) keeps >= 70% motion on every unit and recovery >= 0.25
- H2: 
- H3: 
- H4: 
- H5: 

## release

```
                         recovery  motion_kept(mean)  motion_kept(worst unit)  units  keeps_motion_everywhere
condition                                                                                                    
none                        0.000              1.000                    1.000      3                     True
early@1.0|win0.00-1.00      0.262              1.135                    0.557      3                    False
early@1.0|win0.00-0.50      0.154              0.885                    0.485      3                    False
future@1.0|win0.00-1.00     0.858              0.116                    0.074      3                    False
future@1.0|win0.00-0.50     0.230              0.091                    0.061      3                    False
```

## hypervolume

```
  group family  hypervolume  n_conditions
release  early          0.0             2
release future          0.0             2
```
