# Memory research kit: verdicts

Model `smoke_tiny`, 64x64 @ 8 fps, 3 steps; units = 3 (image x seed), chain units = 2. A pilot: verdicts are decision-rule outputs, not significance tests.

| # | Claim | Verdict | Evidence |
| --- | --- | --- | --- |
| H1 | Early-only memory keeps identity without freezing | **NOT SUPPORTED** | no early-only window qualifies; closest early@1.0|win0.00-0.50: recovery +0.00, worst-unit motion 0.99 |
| H2 | Damping the dynamic part of a freezing memory restores motion and keeps identity | **NOT SUPPORTED** | no damped config qualifies; closest future@1.0|dc1.0|ac0.0: recovery +0.00, worst-unit motion 0.99 |
| H3 | Amplifying only the static part of memory improves identity cheaply | **NOT SUPPORTED** | early@0.5|dc2.0|ac1.0: gain -0.00 (90% CI -0.00..-0.00), motion kept vs base 1.00 (worst 1.00); isotropic control early@0.5|dc2.0|ac2.0: gain -0.00 |
| H4 | Memory helps beyond what the conditioning-noise knob already does | **NOT SUPPORTED** | noise 0.0: none qualifies; noise 0.15: none qualifies |
| H5 | Feedback-driven memory policies beat naive chaining at matched motion | **NOT SUPPORTED** | anchor_fixed: 0/2 units pass, gain +0.000, motion x1.00; anchor_fixed+damp: 0/2 units pass, gain +0.000, motion x1.00; anchor_fixed+release50: 0/2 units pass, gain +0.000, motion x1.00; anchor_prev: 0/2 units pass, gain +0.000, motion x1.00; controller: 0/2 units pass, gain +0.000, motion x1.00; hippo: 0/2 units pass, gain +0.000, motion x1.00; keepall: 0/2 units pass, gain +0.000, motion x1.00 |

Rules (fixed before the run):
- H1: some early-only window (starts at 0, ends < 1) keeps >= 70% motion on every unit and recovery >= 0.25
- H2: some config with w_ac < 1 <= w_dc keeps >= 70% motion on every unit and recovery >= 0.25
- H3: some w_dc > 1, w_ac = 1 config gains >= 0.1 recovery over the unguided base while keeping >= 90% of its motion (paired by unit)
- H4: at >= 2 noise levels some memory setting keeps >= 70% motion on every unit with recovery >= 0.15 against the same noise level without memory
- H5: a variant ends >= 0.05 above naive chaining on identity at motion within 0.8-1.25x of naive, on a majority of units

## release

```
                        recovery  motion_kept(mean)  motion_kept(worst unit)  units  keeps_motion_everywhere
condition                                                                                                   
none                       0.000              1.000                    1.000      3                     True
early@1.0|win0.00-1.00     0.000              0.997                    0.991      3                     True
early@1.0|win0.00-0.50     0.001              0.995                    0.990      3                     True
```

## split

```
                        recovery  motion_kept(mean)  motion_kept(worst unit)  units  keeps_motion_everywhere
condition                                                                                                   
none                       0.000              1.000                    1.000      3                     True
future@1.0|dc1.0|ac1.0     0.000              0.997                    0.989      3                     True
future@1.0|dc1.0|ac0.0     0.001              0.996                    0.990      3                     True
early@0.5|dc1.0|ac1.0      0.000              0.996                    0.991      3                     True
early@0.5|dc2.0|ac1.0     -0.000              0.995                    0.990      3                     True
early@0.5|dc2.0|ac2.0      0.000              0.994                    0.990      3                     True
```

## noise

```
                 recovery  motion_kept(mean)  motion_kept(worst unit)  units  keeps_motion_everywhere
condition                                                                                            
none|n0.0             0.0              1.000                    1.000      3                     True
early@0.5|n0.0        0.0              0.998                    0.996      3                     True
none|n0.15            0.0              1.000                    1.000      3                     True
early@0.5|n0.15       0.0              0.996                    0.991      3                     True
```

## hypervolume

```
  group     family  hypervolume  n_conditions
release      early       0.0002             2
  split future@1.0       0.0002             2
  split  early@0.5       0.0001             3
  noise  early@0.5       0.0001             2
```
