# Run comparison

Generated from 2 file(s) in `C:\Development\LTX-Vid_gen\results`.

## Experiment 1 -- prompt length vs generation time

```
run                               | prompt | words | gen_time_s
----------------------------------|--------|-------|-----------
run1_2026-09-06_2b_distilled.json | long   | 82    | 49.43     
run1_2026-09-06_2b_distilled.json | medium | 17    | 21.83     
run1_2026-09-06_2b_distilled.json | short  | 5     | 21.55     
run2_2026-09-07_2b_distilled.json | long   | 82    | 21.77     
run2_2026-09-07_2b_distilled.json | medium | 17    | 23.0      
run2_2026-09-07_2b_distilled.json | short  | 5     | 22.83     
```

## Experiment 2 -- duration vs motion / consistency

```
run                               | clip     | resolution | frames | gen_time_s | flow_mean | flow_var | flow_cv | feat_sim_mean
----------------------------------|----------|------------|--------|------------|-----------|----------|---------|--------------
run1_2026-09-06_2b_distilled.json | short_3s | 512x320    | 65     | 23.36      | 0.044152  | 0.000149 | None    | None         
run1_2026-09-06_2b_distilled.json | long_8s  | 384x256    | 185    | 26.88      | 0.061677  | 0.002195 | None    | None         
run2_2026-09-07_2b_distilled.json | short_3s | 512x320    | 73     | 24.32      | 0.001859  | 2e-06    | None    | None         
run2_2026-09-07_2b_distilled.json | long_8s  | 512x320    | 193    | 33.01      | 0.001422  | 0.0      | None    | None         
```
