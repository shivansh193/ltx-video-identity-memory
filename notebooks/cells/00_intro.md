# LTX-Video — Baselines, Motion Recovery & Verifier-Gated Generation

**Kaggle T4 path (validated):** `ltxv-2b-0.9.8-distilled` via `LTXImageToVideoPipeline`.
**Bigger-GPU path (college cluster):** LTX-Video 13B, or **LTX-2 19B** (`LTX2ImageToVideoPipeline`, Gemma 3 text encoder, bf16) — selected with one line, `ACTIVE_MODEL`. The LTX-2 adapter is checked against the real diffusers signature in unit tests but has **not been run on weights yet**.

## Why these experiments
Our first two real runs (2B distilled, T4) gave us three facts that drive everything below:

1. **Prompt length is ~free at inference** (5 → 82 words: ~5 % generation-time spread, within noise).
2. **The distilled 2B model freezes on calm prompts** — mean optical flow ≈ 0.2 % of the frame diagonal per step; the 8 s clip moved *less* than the 3 s one.
3. **Consistency metrics had never been validated**, and our first jitter number was confounded by resolution.

| # | Experiment | Question | New? |
|---|---|---|---|
| 1 | Prompt-length sweep (3 prompts × seeds) | Does detail cost compute? | baseline |
| 2 | 3 s vs 8 s, motion prompt | Does consistency degrade with duration? | baseline (+ appearance metric) |
| 3 | Distilled vs full checkpoint, same clip | What does scale buy? | needs big GPU — off on Kaggle |
| 4 | Prompt expansion: raw / template / **motion-aware** / hand-written | Can free expansion recover quality — and does it fix freezing? | motion-aware is new |
| 5 | **Motion recovery**: low-pass conditioning × motion-aware prompt | Can we un-freeze I2V without hurting identity? | new |
| 6 | **Temporal-variance guidance** λ-sweep | Does variance guidance on few-step I2V improve steadiness? | new |
| 7 | **Verifier-gated best-of-N** + held-out DINOv2 + blind human sheet | Do cheap label-free metrics pick better clips? | new |
| 8 | **Anchor-gated chaining** vs single-shot long clip | Can we go long without identity drift? | new |

Interventions 5–8 are training-free and are our adaptations of recent ideas (Adaptive Low-Pass Guidance, FlowMo, Video-T1-style test-time search); see `docs/ROADMAP.md` for what is and isn't claimed. **Nothing in 5–8 has been run on a GPU yet** — the unit tests run the real diffusers pipeline with tiny random weights, which proves the hooks work, not that they help.

## Modes
* `SMOKE_TEST = True` (set it in the config cell) runs the *entire* notebook in a couple of minutes on a tiny random pipeline. **Do this first on any new machine** — it validates the environment, the embedded package and every cell before you spend GPU time.
* `RUN_EXPERIMENTS` switches individual experiments off if a session is short.
* Everything is written to `results.json`; copy it to `results/` and run `python scripts/compare_runs.py`.
