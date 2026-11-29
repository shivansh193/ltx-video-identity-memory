"""Assemble the Kaggle notebooks from cell files:
  baseline  notebooks/ltxv_2b_distilled_baseline.ipynb  <- notebooks/cells/*
  memory    notebooks/ltxv_memory_study.ipynb           <- notebooks/cells/{03,04,05,07} (shared) + notebooks/memory_cells/*

Why a build step: the Kaggle notebook cannot `pip install` this private repo, and hand-copying
code into cells is how notebook and tests drift apart. Instead cell 2 embeds the *actual
source files* of the tested `ltx_baseline` package and writes them to disk, so `import
ltx_baseline` in the notebook runs exactly the code the unit tests ran.

    python scripts/build_notebook.py            # builds both
    python scripts/build_notebook.py memory     # one of them
"""
from __future__ import annotations

import pathlib
import sys

import nbformat as nbf

ROOT = pathlib.Path(__file__).resolve().parent.parent
CELLS = ROOT / "notebooks" / "cells"
MEMORY_CELLS = ROOT / "notebooks" / "memory_cells"
OUT = ROOT / "notebooks" / "ltxv_2b_distilled_baseline.ipynb"
MEMORY_OUT = ROOT / "notebooks" / "ltxv_memory_study.ipynb"
RESEARCH_CELLS = ROOT / "notebooks" / "research_cells"
RESEARCH_OUT = ROOT / "notebooks" / "ltxv_memory_research.ipynb"
AVATAR_CELLS = ROOT / "notebooks" / "avatar_cells"
AVATAR_OUT = ROOT / "notebooks" / "ltxv_avatar.ipynb"

PACKAGE_FILES = [
    "__init__.py", "metrics.py", "eval_features.py", "eval_dino.py", "eval_face.py", "evaluate.py", "prompt_expansion.py",
    "interventions.py", "selection.py", "longvideo.py", "generate.py", "tiny.py", "memory.py", "memory_eval.py",
    "memory_modulation.py", "memory_policy.py", "memory_hypotheses.py", "avatar.py", "avatar_hypotheses.py",
]

OUTPUTS = {"baseline": OUT, "memory": MEMORY_OUT, "research": RESEARCH_OUT, "avatar": AVATAR_OUT}

MANIFEST = [
    ("md", "00_intro.md"),
    ("md_inline", "## 1. Setup\n\nPackage bootstrap, dependencies, GPU check, optional Hugging Face login."),
    ("bootstrap", None),
    ("code", "03_deps.py"),
    ("code", "04_gpu.py"),
    ("code", "05_hf_auth.py"),
    ("md_inline", "## 2. Configuration, model, helpers\n\n`ACTIVE_MODEL` picks the model; `SMOKE_TEST` swaps in a tiny random pipeline. "
                  "T4 → `2b_distilled`. Big GPU → `13b_distilled` / `ltx2_19b_*` (LTX-2 path not yet run on weights)."),
    ("code", "06_config.py"),
    ("code", "07_load.py"),
    ("code", "08_helpers.py"),
    ("code", "09_inputs.py"),
    ("md_inline", "## 3. Baselines (Experiments 1–3)\n\nExperiment 1: prompt length. Experiment 2: 3 s vs 8 s with identity-drift tracking. "
                  "Experiment 3: distilled vs full (big GPU only)."),
    ("code", "10_exp1_prompt_sweep.py"),
    ("code", "11_exp2_duration.py"),
    ("code", "12_exp2_plot.py"),
    ("code", "13_exp3_scale.py"),
    ("md_inline", "## 4. Prompt expansion & motion recovery (Experiments 4–5)\n\nOur run-2 finding: the 2B model freezes on calm prompts. "
                  "Experiment 4 compares prompt expanders (one of them new: motion-aware). Experiment 5 adds a **low-pass conditioning schedule** "
                  "(ALG-inspired) in a 2×2 with the motion-aware prompt."),
    ("code", "14_exp4_prompt_expansion.py"),
    ("code", "15_exp5_motion_recovery.py"),
    ("md_inline", "## 5. Steadier motion (Experiment 6)\n\n**Temporal-variance guidance** (FlowMo-inspired, our adaptation to I2V + few-step distilled models): "
                  "a gradient step on the model's own predicted latents during the first few denoising steps. Needs a backward pass — "
                  "costs ~2× on guided steps and some VRAM."),
    ("code", "16_exp6_variance_guidance.py"),
    ("md_inline", "## 6. Test-time selection & long video (Experiments 7–8)\n\nA **motion-gated** label-free verifier picks the best of N seeds "
                  "(a plain 'most consistent wins' rule would pick frozen clips). Chaining adds **anchor-similarity gating** against identity drift."),
    ("code", "17_exp7_best_of_n.py"),
    ("code", "18_exp8_chaining.py"),
    ("code", "19_exp8_plot.py"),
    ("md_inline", "## 7. Results"),
    ("code", "20_results.py"),
    ("code", "21_playback_summary.py"),
    ("md", "22_failure_analysis.md"),
]


# Memory study: setup/loading cells are SHARED with the baseline (one code path to the same loaded pipeline).
MEMORY_MANIFEST = [
    ("md", "m00_intro.md"),
    ("md_inline", "## 1. Setup\n\nPackage bootstrap, dependencies, GPU check, optional Hugging Face login."),
    ("bootstrap", None),
    ("code", "03_deps.py"),
    ("code", "04_gpu.py"),
    ("code", "05_hf_auth.py"),
    ("md_inline", "## 2. Configuration, model, helpers\n\n`SMOKE_TEST` swaps in a tiny random pipeline (validates the whole notebook on CPU); "
                  "`QUICK` halves the real run. The condition pipeline shares every module with the loaded pipeline (no second copy in VRAM)."),
    ("mcode", "m06_config.py"),
    ("code", "07_load.py"),
    ("mcode", "m08_helpers.py"),
    ("md_inline", "## 3. D1 × D2 — where memory lives, and how strongly (drift-recovery probe)\n\nThe handoff frame is a *degraded* copy of the anchor; "
                  "the memory token is the clean anchor. If the model uses out-of-window memory, the clip should drift back toward the anchor "
                  "without freezing. Controls: no memory, and the pipeline's own conditioning-noise knob."),
    ("mcode", "m10_probe.py"),
    ("md_inline", "## 4. D3 — memory guidance\n\n`v = v_without + w·(v_with − v_without)`, a classifier-free-guidance-style amplifier on the memory tokens "
                  "(training-free; one extra forward pass per step)."),
    ("mcode", "m11_guidance.py"),
    ("md_inline", "## 5. Long clips — chaining with memory vs a single pass (D6)\n\nReal drift this time: each segment is conditioned on the previous one."),
    ("mcode", "m12_chains.py"),
    ("md_inline", "## 6. Evaluation"),
    ("mcode", "m13_eval.py"),
]


# Research kit: same shared setup/load cells; memory-study config/helpers are reused and extended, not copied.
RESEARCH_MANIFEST = [
    ("rmd", "r00_intro.md"),
    ("md_inline", "## 1. Setup\n\nPackage bootstrap, dependencies, GPU check, optional Hugging Face login."),
    ("bootstrap", None),
    ("code", "03_deps.py"),
    ("code", "04_gpu.py"),
    ("code", "05_hf_auth.py"),
    ("md_inline", "## 2. Configuration, model, helpers\n\n`SMOKE_TEST` validates the whole notebook on a tiny random model; `QUICK` shrinks the real run; "
                  "`RUN_PARTS` selects which of R1-R4 to run. The planned number of generations is printed before each part."),
    ("mcode", "m06_config.py"),
    ("rcode", "r06_research_config.py"),
    ("code", "07_load.py"),
    ("mcode", "m08_helpers.py"),
    ("rcode", "r08_research_helpers.py"),
    ("md_inline", "## 3. R1 - release schedule\n\nMemory is shown to the model only during part of the denoising steps. Hypothesis H1: early-only memory keeps identity without freezing the clip."),
    ("rcode", "r10_release.py"),
    ("md_inline", "## 4. R2 - two-knob memory guidance\n\nMemory's effect is split into a static (temporal-mean) and a dynamic part, each with its own weight. H2 / H3."),
    ("rcode", "r11_split.py"),
    ("md_inline", "## 5. R3 - memory x conditioning noise\n\nIs memory better than the pipeline's own noise knob at the same noise level? H4."),
    ("rcode", "r12_noise.py"),
    ("md_inline", "## 6. R4 - feedback-driven memory over chains\n\nHippocampal keyframe bank (ported from HippoVoice) with benefit-gated reinforcement, a drift-triggered controller, and a keep-everything control. H5."),
    ("rcode", "r13_chains.py"),
    ("md_inline", "## 7. Verdicts\n\nPre-registered rules (`ltx_baseline/memory_hypotheses.py`) turn the numbers into SUPPORTED / NOT SUPPORTED / INCONCLUSIVE."),
    ("rcode", "r14_eval.py"),
]


# Avatar mode: same shared setup/load cells; memory-study config/helpers are reused (anchors, prompts, gen), avatar cells added.
AVATAR_MANIFEST = [
    ("amd", "a00_intro.md"),
    ("md_inline", "## 1. Setup\n\nPackage bootstrap, dependencies, GPU check, optional Hugging Face login."),
    ("bootstrap", None),
    ("code", "03_deps.py"),
    ("code", "04_gpu.py"),
    ("code", "05_hf_auth.py"),
    ("md_inline", "## 2. Configuration, model, helpers\n\n`SMOKE_TEST` validates the whole notebook on a tiny random model; `QUICK` shrinks the run; "
                  "`RUN_PARTS` selects `clips` and/or `chains`. The planned number of generations is printed before each part."),
    ("mcode", "m06_config.py"),
    ("acode", "a06_avatar_config.py"),
    ("code", "07_load.py"),
    ("mcode", "m08_helpers.py"),
    ("acode", "a08_avatar_helpers.py"),
    ("md_inline", "## 3. Single clips: plain vs paste vs pin\n\nThe change mask comes from the unconstrained clip; every variant is scored in that same region. A1 / A2."),
    ("acode", "a10_clips.py"),
    ("md_inline", "## 4. Chains: naive vs avatar chaining\n\nEvery segment: draft, mask, hold everything outside the mask at the hand-off. A3."),
    ("acode", "a12_chains.py"),
    ("md_inline", "## 4b. Face box + memory tokens\n\nBackground pasted back to frame 0; frame 0 re-injected as a memory token to hold the face itself. "
                  "Scored on the face crop (DINOv2) and on flow inside the box. B1 / B2. Part `facemem`."),
    ("acode", "a11_facemem.py"),
    ("md_inline", "## 4c. Tracked and gated face chains\n\nThe region follows the head; each segment keeps the best of N candidates by face identity "
                  "(motion floor, head inside). Judged on a held-out metric too. C1. Part `gated`."),
    ("acode", "a13_gated.py"),
    ("md_inline", "## 4d. New identities\n\nTwo public-domain portraits the method was not developed on, each run through naive, hold, memory and the full method. "
                  "D1 / D2. Part `idents`."),
    ("acode", "a15_identities.py"),
    ("md_inline", "## 4e. Adaptive memory, the restart baseline, long chains\n\nMemory strength set from the drift of the hand-off face (E1), against "
                  "restarting every segment from the photo (E2), and 24 s chains (F1 / F2). Parts `adapt`, `long`."),
    ("acode", "a16_adaptive.py"),
    ("md_inline", "## 5. Verdicts\n\nPre-registered rules (`ltx_baseline/avatar_hypotheses.py`) turn the numbers into SUPPORTED / NOT SUPPORTED / INCONCLUSIVE."),
    ("acode", "a14_eval.py"),
]


def bootstrap_cell() -> str:
    files = {name: (ROOT / "ltx_baseline" / name).read_text(encoding="utf-8").replace("\r\n", "\n") for name in PACKAGE_FILES}
    body = ",\n".join(f"    {name!r}: {src!r}" for name, src in files.items())
    return (
        "# --- 0. Install the tested harness package (embedded; generated by scripts/build_notebook.py) ----\n"
        "# These are the exact files the unit tests run. Edit ltx_baseline/, rebuild, don't edit this cell.\n"
        "import pathlib, sys\n"
        "_PKG = {\n" + body + "\n}\n"
        "_root = pathlib.Path('ltx_baseline')\n"
        "if pathlib.Path('scripts/build_notebook.py').exists():\n"
        "    print('running inside the repo checkout -> using the on-disk ltx_baseline/ (not overwriting it)')\n"
        "else:\n"
        "    _root.mkdir(exist_ok=True)\n"
        "    for _n, _src in _PKG.items():\n"
        "        (_root / _n).write_text(_src, encoding='utf-8')\n"
        "    print(f'ltx_baseline written: {len(_PKG)} modules')\n"
        "if '.' not in sys.path:\n"
        "    sys.path.insert(0, '.')\n"
    )


def _read(path: pathlib.Path) -> str:
    return path.read_text(encoding="utf-8").replace("\r\n", "\n")


def build(which: str = "baseline") -> nbf.NotebookNode:
    manifest = {"memory": MEMORY_MANIFEST, "research": RESEARCH_MANIFEST, "avatar": AVATAR_MANIFEST}.get(which, MANIFEST)
    nb = nbf.v4.new_notebook()
    cells = []
    for kind, ref in manifest:
        if kind == "md":
            cells.append(nbf.v4.new_markdown_cell(_read((MEMORY_CELLS if which == "memory" else CELLS) / ref)))
        elif kind == "rmd":
            cells.append(nbf.v4.new_markdown_cell(_read(RESEARCH_CELLS / ref)))
        elif kind == "amd":
            cells.append(nbf.v4.new_markdown_cell(_read(AVATAR_CELLS / ref)))
        elif kind == "acode":
            cells.append(nbf.v4.new_code_cell(_read(AVATAR_CELLS / ref)))
        elif kind == "md_inline":
            cells.append(nbf.v4.new_markdown_cell(ref))
        elif kind == "code":
            cells.append(nbf.v4.new_code_cell(_read(CELLS / ref)))
        elif kind == "mcode":
            cells.append(nbf.v4.new_code_cell(_read(MEMORY_CELLS / ref)))
        elif kind == "rcode":
            cells.append(nbf.v4.new_code_cell(_read(RESEARCH_CELLS / ref)))
        elif kind == "bootstrap":
            cells.append(nbf.v4.new_code_cell(bootstrap_cell()))
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "language": "python", "sourceType": "notebook"},
    }
    nb["nbformat"], nb["nbformat_minor"] = 4, 5
    return nb


if __name__ == "__main__":
    for which in sys.argv[1:] or list(OUTPUTS):
        nb = build(which)
        nbf.validate(nb)
        out = OUTPUTS[which]
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            nbf.write(nb, f)
        print(f"wrote {out.relative_to(ROOT)}: {len(nb.cells)} cells")
