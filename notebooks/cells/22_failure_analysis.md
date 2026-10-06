## Reading the results — and what would make us wrong

Every intervention below is a **hypothesis**. The tiny-model tests prove the code runs and the hooks fire; they say nothing about whether video gets better. Fill in the table after a real run.

| Experiment | Success looks like | Failure / confound to check |
|---|---|---|
| 1 | time spread across prompts within the seed std; motion/identity similar | a prompt with consistently lower motion = detail *does* change behaviour |
| 2 | long clip: `anchor_sim_last` falls, `flow_cv` rises (the problem exists to be fixed) | resolution differs between clips (OOM guard) → compare flow only |
| 4 | `motion_aware_expanded` motion ≫ `raw_short`, identity not worse | the template expander may pick *static* clauses — that is a known flaw, not a bug in the metric |
| 5 | `lpc` / `motion_prompt` raise `flow_mag_mean` ×1.3+ while `anchor_sim_min`, `feat_sim_min` stay within ~0.02 | motion up *because identity broke* (feat/anchor drop) is not a win; check clips by eye |
| 6 | λ>0: lower `flow_cv`, similar motion | frozen-clip artefact (motion collapses); NaN/skipped steps (`guidance_errors`); fp16 grads |
| 7 | held-out DINO: selected > mean of candidates over both prompts; human sheet ≥ 60 % prefer selected | selected = default seed (no information); verifier gaming motion; N too small to see an effect |
| 8 | `gated` keeps `anchor_sim_last` ≫ `naive`, `seam_jump_ratio` ≈ 1 | `single` may simply be better at this length — then chaining is only for lengths the model can't reach |

**Known limits.** Metrics are proxies (optical-flow magnitude cannot tell good motion from bad); the verifier optimises what we measure; N=2 seeds per cell is a pilot, not a significance test; LTX-2 results (when run) are not comparable to 2B results without re-running both under identical settings.

### Observations — fill in after running
- Exp 1: …
- Exp 2: …
- Exp 5 (did `lpc` / motion-aware prompt un-freeze the 2B? identity cost?): …
- Exp 6 (best λ, any NaNs?): …
- Exp 7 (held-out DINO gain; human-sheet preference): …
- Exp 8 (does gating beat naive chaining? single-shot?): …

### What this points to next
See `docs/ROADMAP.md`.
