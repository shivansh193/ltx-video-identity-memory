# LTX-Video — Temporal Consistency, Motion Recovery & Prompt Efficiency

Experiments on **LTX-Video** image-to-video: how consistent are generated clips, why does the distilled 2B model *freeze* on calm prompts, how much does prompt detail matter, and can cheap, training-free interventions help? Built to run top-to-bottom on a **Kaggle T4** (LTX-Video 2B distilled — validated) and, with one config line, on a **bigger GPU** (LTX-Video 13B or **LTX-2 19B** — offline-verified, not yet run).

> **Status in one paragraph.** Two real runs (2B, T4) are done and archived in `results/`. Since then we added four training-free interventions + two long-video/selection experiments + a smoke-test mode. They are **unit-tested against the real diffusers pipeline (tiny random weights, CPU and a CUDA fp16+offload check) but have not run on real weights.** See [`docs/ROADMAP.md`](docs/ROADMAP.md) for exactly what is claimed, what is borrowed, and what is unproven.

## Run it

**Kaggle (T4, Internet on):** upload [`notebooks/ltxv_2b_distilled_baseline.ipynb`](notebooks/ltxv_2b_distilled_baseline.ipynb) → in the config cell set `SMOKE_TEST = True` first (a few minutes, tiny random model, validates the environment and every cell) → then `False` and Run All (estimate ≈ 30–40 min, unrun). Copy `results.json` to `results/` and run `python scripts/compare_runs.py --out results/comparison.md`.

**Bigger GPU:** set `ACTIVE_MODEL` (`13b_distilled`, `13b_dev`, `ltx2_19b_distilled`, `ltx2_19b_dev`) — everything else follows. LTX-2 needs bf16-capable hardware and lots of RAM/VRAM (text encoder ≈ 45 GB on disk). The LTX-Video-specific interventions (Exp 5, 6, 8) are skipped on LTX-2.

**Memory study (the focused project, Kaggle T4):** [`notebooks/ltxv_memory_study.ipynb`](notebooks/ltxv_memory_study.ipynb) — same drill (`SMOKE_TEST = True` first, ~2 min on CPU; then `False`; `QUICK = True` for a half-size run). Estimate ≈ 45–50 min on a T4 (never timed). Writes `memory_results.json` + `memory_outputs/` (clips, plots, blind A/B sheet).

**Research kit (release schedule, two-knob guidance, hippocampal keyframe bank):** [`notebooks/ltxv_memory_research.ipynb`](notebooks/ltxv_memory_research.ipynb), plan and provenance in [`docs/RESEARCH_PLAN.md`](docs/RESEARCH_PLAN.md). Five pre-registered hypotheses decide the verdicts. Built and tested, **not run on real weights**. `python scripts/kaggle_run.py push research --smoke` is a dry run; `--go` starts a Kaggle run.

## Experiments

| # | What | Status |
|---|---|---|
| 1 | Prompt-length sweep (3 prompts × seeds) | **RAN** (run 2): time spread ≈ 5 %, noise-level |
| 2 | 3 s vs 8 s, with identity-drift (anchor-similarity) tracking | **RAN** (calm prompt froze → motion prompt + new metrics since) |
| 3 | Distilled vs full checkpoint, same clip | big GPU only |
| 4 | Prompt expansion: raw / template / **motion-aware** / hand-written | unrun |
| 5 | **Motion recovery**: low-pass conditioning × motion-aware prompt | unrun |
| 6 | **Temporal-variance guidance** λ-sweep | unrun |
| 7 | **Motion-gated best-of-N** + held-out DINOv2 + blind human A/B sheet | unrun |
| 8 | **Anchor-gated chaining** vs naive chaining vs single-shot | unrun |

## Memory study (D1 · D2 · D3 · D6) — training-free memory for chained image-to-video

LTX-Video's own condition pipeline can take extra conditioning tokens that sit **outside** the clip's time window, each with its own strength. We use that as a memory slot and ask five questions, with an evaluation built so a null result is visible:

| | Question | How |
|---|---|---|
| D1 | Where should memory live? | placement sweep: `past` / `early` / `mid` / `end` / `future` |
| D2 | How strongly? | strength sweep + age-decay policy for short-term memory |
| D3 | Can we amplify it? | memory guidance `v = v_without + w·(v_with − v_without)` (extra forward pass) |
| D6 | Memory vs a long single pass? | chained-with-memory vs one 289-frame clip, native vs time-axis-compressed positions |
| eval | Does it help or just freeze the video? | drift-recovery probe, motion floor, ResNet + held-out DINOv2, paired per image, blind A/B sheet |

Evidence level: the primitives and metrics are **tested against the real diffusers pipeline with tiny random weights** (CPU + fp16/offload on CUDA); the notebook runs end to end in smoke mode. **No real-weight result exists yet** — whether LTX-Video 2B actually uses out-of-window tokens is exactly what the probe measures. Caveat worth knowing: `frame_index=-1` is *not* "last frame" (there is no negative wrapping — it is a coordinate before the clip).

## Layout

| Path | What |
|---|---|
| `notebooks/cells/`, `memory_cells/`, `research_cells/` | Source of truth for the notebooks' cells (plain `.py` / `.md`; the memory notebook reuses the shared setup/load cells). |
| `scripts/build_notebook.py` | Builds the three `.ipynb` files (`python scripts/build_notebook.py [baseline|memory|research]`), embedding the tested `ltx_baseline` package into cell 2 — notebook and tests cannot drift. **Run after editing `ltx_baseline/` or `notebooks/cells/`** (a test fails if you forget). |
| `ltx_baseline/` | `metrics` (optical flow), `eval_features` (ResNet18 + anchor drift), `eval_dino` (held-out), `prompt_expansion`, `interventions` (low-pass conditioning, variance guidance), `selection` (motion-gated verifier, blind sheet), `longvideo` (gated chaining), `generate` (LTX-Video / LTX-2 adapter), `memory` (condition-pipeline memory tokens, strength policies, memory guidance), `memory_eval` (drift probe, recovery, motion retention, Pareto, hypervolume, bootstrap), `memory_modulation` (release schedule, static/dynamic split guidance), `memory_policy` (hippo keyframe bank, PI controller, chain runner), `memory_hypotheses` (pre-registered decision rules), `tiny` (random pipeline for tests/smoke). |
| `tests/` | 146 tests. `test_notebook_smoke.py` runs every notebook cell end-to-end on a tiny pipeline; `test_gpu_offload.py` / `test_gpu_memory.py` check fp16 + CPU-offload on CUDA (skipped without a GPU). |
| `scripts/verify_*.py` | Offline (no weights downloaded) checks of checkpoint layout/key-mapping: `verify_hf_repo.py`, `verify_checkpoint_mapping.py` (LTX-Video single-file), `verify_ltx2_repo.py` (LTX-2). |
| `scripts/compare_runs.py` | Cross-run tables from `results/`. |
| `results/` | Archived `results.json` from real runs (run1 historical, run2 = baseline). |
| `docs/ROADMAP.md` | Novelty positioning, evidence levels, risks, run plan. `docs/BASELINE_RESULTS.md` = run-1/2 write-up (see its correction banner). |

## Develop

```bash
pip install -r requirements-dev.txt
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/ -q        # ~2 min incl. the notebook smoke run
python scripts/build_notebook.py                          # after changing ltx_baseline/, notebooks/cells/ or notebooks/memory_cells/
python scripts/verify_ltx2_repo.py                        # offline LTX-2 load-path check
```
(`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` only matters on machines with unrelated broken pytest plugins installed.)
