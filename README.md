# LTX-Video — Temporal Consistency, Motion Recovery & Prompt Efficiency

Experiments on **LTX-Video** image-to-video: how consistent are generated clips, why does the distilled 2B model *freeze* on calm prompts, how much does prompt detail matter, and can cheap, training-free interventions help? Built to run top-to-bottom on a **Kaggle T4** (LTX-Video 2B distilled — validated) and, with one config line, on a **bigger GPU** (LTX-Video 13B or **LTX-2 19B** — offline-verified, not yet run).

> **Status in one paragraph.** Two real runs (2B, T4) are done and archived in `results/`. Since then we added four training-free interventions + two long-video/selection experiments + a smoke-test mode. They are **unit-tested against the real diffusers pipeline (tiny random weights, CPU and a CUDA fp16+offload check) but have not run on real weights.** See [`docs/ROADMAP.md`](docs/ROADMAP.md) for exactly what is claimed, what is borrowed, and what is unproven.

## Run it

**Kaggle (T4, Internet on):** upload [`notebooks/ltxv_2b_distilled_baseline.ipynb`](notebooks/ltxv_2b_distilled_baseline.ipynb) → in the config cell set `SMOKE_TEST = True` first (a few minutes, tiny random model, validates the environment and every cell) → then `False` and Run All (estimate ≈ 30–40 min, unrun). Copy `results.json` to `results/` and run `python scripts/compare_runs.py --out results/comparison.md`.

**Bigger GPU:** set `ACTIVE_MODEL` (`13b_distilled`, `13b_dev`, `ltx2_19b_distilled`, `ltx2_19b_dev`) — everything else follows. LTX-2 needs bf16-capable hardware and lots of RAM/VRAM (text encoder ≈ 45 GB on disk). The LTX-Video-specific interventions (Exp 5, 6, 8) are skipped on LTX-2.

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

## Layout

| Path | What |
|---|---|
| `notebooks/cells/` | Source of truth for notebook cells (plain `.py` / `.md`). |
| `scripts/build_notebook.py` | Builds the `.ipynb`, embedding the tested `ltx_baseline` package into cell 2 — notebook and tests cannot drift. **Run after editing `ltx_baseline/` or `notebooks/cells/`** (a test fails if you forget). |
| `ltx_baseline/` | `metrics` (optical flow), `eval_features` (ResNet18 + anchor drift), `eval_dino` (held-out), `prompt_expansion`, `interventions` (low-pass conditioning, variance guidance), `selection` (motion-gated verifier, blind sheet), `longvideo` (gated chaining), `generate` (LTX-Video / LTX-2 adapter), `tiny` (random pipeline for tests/smoke). |
| `tests/` | 68 tests. `test_notebook_smoke.py` runs every notebook cell end-to-end on a tiny pipeline; `test_gpu_offload.py` checks fp16 + CPU-offload on CUDA (skipped without a GPU). |
| `scripts/verify_*.py` | Offline (no weights downloaded) checks of checkpoint layout/key-mapping: `verify_hf_repo.py`, `verify_checkpoint_mapping.py` (LTX-Video single-file), `verify_ltx2_repo.py` (LTX-2). |
| `scripts/compare_runs.py` | Cross-run tables from `results/`. |
| `results/` | Archived `results.json` from real runs (run1 historical, run2 = baseline). |
| `docs/ROADMAP.md` | Novelty positioning, evidence levels, risks, run plan. `docs/BASELINE_RESULTS.md` = run-1/2 write-up (see its correction banner). |

## Develop

```bash
pip install -r requirements-dev.txt
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/ -q        # ~2 min incl. the notebook smoke run
python scripts/build_notebook.py                          # after changing ltx_baseline/ or notebooks/cells/
python scripts/verify_ltx2_repo.py                        # offline LTX-2 load-path check
```
(`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` only matters on machines with unrelated broken pytest plugins installed.)
