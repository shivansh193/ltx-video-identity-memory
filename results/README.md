# Results archive

Each file here is one full notebook run's `results.json`, copied out and renamed
`run<N>_<date>_<model>.json` right after the run so it survives future re-runs (the notebook
always writes to a transient root-level `results.json`, which is git-ignored).

| File | Model | Status |
|---|---|---|
| `run1_2026-09-06_2b_distilled.json` | 2B distilled | historical — model identity unverified, timing + resolution confounds (see `run_note` field and `docs/BASELINE_RESULTS.md`) |
| `run2_2026-09-07_2b_distilled.json` | 2B distilled | locked baseline — identity verified, confounds fixed |

## Adding a new run (e.g. the 13B GPU session)

1. Run the notebook; it writes `results.json` at the repo root.
2. Copy it here as `run<N>_<date>_<model_tag>.json` (see the table above for the naming pattern).
3. Add a one-line `run_note` field at the top if anything about that run needs a caveat.
4. Regenerate the comparison: `python scripts/compare_runs.py --out results/comparison.md`
5. Update `docs/BASELINE_RESULTS.md` with the new numbers.
