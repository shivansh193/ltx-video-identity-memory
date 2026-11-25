# Memory research kit: verdicts

Model `2b_distilled`, 512x320 @ 24 fps, 8 steps; units = 6 (image x seed), chain units = 2. A pilot: verdicts are decision-rule outputs, not significance tests.

| # | Claim | Verdict | Evidence |
| --- | --- | --- | --- |
| H1 | Early-only memory keeps identity without freezing | **INCONCLUSIVE** | part not run |
| H2 | Damping the dynamic part of a freezing memory restores motion | **INCONCLUSIVE** | part not run |
| H3 | Boosting only the static part improves identity cheaply | **INCONCLUSIVE** | part not run |
| H4 | Memory helps beyond what the conditioning-noise knob already does | **NOT SUPPORTED** | noise 0.0: none qualifies; noise 0.15: none qualifies; noise 0.3: none qualifies |
| H5 | Feedback-driven memory policies beat naive chaining at matched motion | **NOT SUPPORTED** | anchor_fixed: 0/2 units pass, gain -0.040, motion x1.83; anchor_fixed+damp: 0/2 units pass, gain +0.019, motion x1.85; anchor_fixed+release50: 0/2 units pass, gain -0.044, motion x1.43; anchor_prev: 0/2 units pass, gain -0.022, motion x1.82; controller: 0/2 units pass, gain -0.036, motion x1.78; hippo: 0/2 units pass, gain +0.054, motion x1.24; keepall: 0/2 units pass, gain -0.018, motion x1.75 |

Rules (fixed before the run):
- H1: 
- H2: 
- H3: 
- H4: at >= 2 noise levels some memory setting keeps >= 70% motion on every unit with recovery >= 0.15 against the same noise level without memory
- H5: a variant ends >= 0.05 above naive chaining on identity at motion within 0.8-1.25x of naive, on a majority of units

## noise

```
                 recovery  motion_kept(mean)  motion_kept(worst unit)  units  keeps_motion_everywhere
condition                                                                                            
none|n0.0           0.000              1.000                    1.000      6                     True
early@0.5|n0.0      0.087              1.492                    0.608      6                    False
past@1.0|n0.0       0.413              0.777                    0.406      6                    False
none|n0.15          0.000              1.000                    1.000      6                     True
early@0.5|n0.15     0.206              1.395                    0.593      6                    False
past@1.0|n0.15      0.487              0.667                    0.429      6                    False
none|n0.3           0.000              1.000                    1.000      6                     True
early@0.5|n0.3      0.150              1.240                    0.602      6                    False
past@1.0|n0.3       0.440              0.621                    0.424      6                    False
```

## hypervolume

```
group    family  hypervolume  n_conditions
noise early@0.5          0.0             3
noise  past@1.0          0.0             3
```
