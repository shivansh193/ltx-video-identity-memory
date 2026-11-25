# Memory research kit: verdicts

Model `2b_distilled`, 512x320 @ 24 fps, 8 steps; units = 6 (image x seed), chain units = 2. A pilot: verdicts are decision-rule outputs, not significance tests.

| # | Claim | Verdict | Evidence |
| --- | --- | --- | --- |
| H1 | Early-only memory keeps identity without freezing | **NOT SUPPORTED** | no early-only window qualifies; closest future@1.0|win0.00-0.75: recovery +0.53, worst-unit motion 0.08 |
| H2 | Damping the dynamic part of a freezing memory restores motion and keeps identity | **NOT SUPPORTED** | no damped config qualifies; closest end@1.0|dc1.0|ac0.5: recovery +0.79, worst-unit motion 0.08 |
| H3 | Amplifying only the static part of memory improves identity cheaply | **NOT SUPPORTED** | early@0.5|dc2.0|ac1.0: gain -0.10 (90% CI -0.25..+0.05), motion kept vs base 0.89 (worst 0.60); isotropic control early@0.5|dc2.0|ac2.0: gain -0.17 |
| H4 | Memory helps beyond the conditioning-noise knob | **INCONCLUSIVE** | part not run |
| H5 | Feedback-driven policies beat naive chaining at matched motion | **INCONCLUSIVE** | part not run |

Rules (fixed before the run):
- H1: some early-only window (starts at 0, ends < 1) keeps >= 70% motion on every unit and recovery >= 0.25
- H2: some config with w_ac < 1 <= w_dc keeps >= 70% motion on every unit and recovery >= 0.25
- H3: some w_dc > 1, w_ac = 1 config gains >= 0.1 recovery over the unguided base while keeping >= 90% of its motion (paired by unit)
- H4: 
- H5: 

## release

```
                         recovery  motion_kept(mean)  motion_kept(worst unit)  units  keeps_motion_everywhere
condition                                                                                                    
none                        0.000              1.000                    1.000      6                     True
early@1.0|win0.00-1.00      0.240              1.351                    0.557      6                    False
early@1.0|win0.00-0.25      0.118              0.999                    0.703      6                     True
early@1.0|win0.00-0.50      0.109              1.081                    0.485      6                    False
early@1.0|win0.00-0.75      0.174              1.388                    0.561      6                    False
early@1.0|win0.50-1.00      0.356              1.179                    0.663      6                    False
past@1.0|win0.00-1.00       0.487              0.667                    0.429      6                    False
past@1.0|win0.00-0.25       0.063              0.600                    0.138      6                    False
past@1.0|win0.00-0.50       0.182              0.570                    0.408      6                    False
past@1.0|win0.00-0.75       0.334              0.670                    0.454      6                    False
past@1.0|win0.50-1.00       0.313              0.866                    0.645      6                    False
future@1.0|win0.00-1.00     0.800              0.205                    0.074      6                    False
future@1.0|win0.00-0.25     0.106              0.451                    0.092      6                    False
future@1.0|win0.00-0.50     0.247              0.171                    0.061      6                    False
future@1.0|win0.00-0.75     0.534              0.207                    0.077      6                    False
future@1.0|win0.50-1.00     0.596              0.775                    0.276      6                    False
```

## split

```
                        recovery  motion_kept(mean)  motion_kept(worst unit)  units  keeps_motion_everywhere
condition                                                                                                   
none                       0.000              1.000                    1.000      6                     True
future@1.0|dc1.0|ac1.0     0.800              0.205                    0.074      6                    False
future@1.0|dc1.0|ac0.5     0.760              0.230                    0.074      6                    False
future@1.0|dc1.0|ac0.0     0.444              0.251                    0.083      6                    False
future@1.0|dc2.0|ac0.5     0.718              0.128                    0.062      6                    False
future@1.0|dc2.0|ac0.0     0.686              0.130                    0.066      6                    False
end@1.0|dc1.0|ac1.0        0.796              0.194                    0.090      6                    False
end@1.0|dc1.0|ac0.5        0.794              0.206                    0.085      6                    False
end@1.0|dc1.0|ac0.0        0.625              0.255                    0.089      6                    False
end@1.0|dc2.0|ac0.5        0.705              0.136                    0.071      6                    False
end@1.0|dc2.0|ac0.0        0.685              0.139                    0.070      6                    False
early@0.5|dc1.0|ac1.0      0.206              1.395                    0.593      6                    False
early@0.5|dc2.0|ac1.0      0.106              1.213                    0.495      6                    False
early@0.5|dc3.0|ac1.0     -0.016              1.167                    0.411      6                    False
early@0.5|dc2.0|ac2.0      0.038              1.269                    0.591      6                    False
```

## hypervolume

```
  group     family  hypervolume  n_conditions
release      early       0.0004             5
release       past       0.0000             5
release     future       0.0000             5
  split future@1.0       0.0000             5
  split    end@1.0       0.0000             5
  split  early@0.5       0.0000             4
```
