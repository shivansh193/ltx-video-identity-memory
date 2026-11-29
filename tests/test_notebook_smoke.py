"""Runs EVERY cell of the built notebook, top to bottom, in SMOKE_TEST mode (tiny random
pipeline, CPU). This is the closest thing to "does the Kaggle run work" that doesn't need a GPU:
it catches NameErrors, cell-ordering bugs, wrong kwargs and broken JSON before GPU time is spent.

What it does NOT prove: that interventions improve video, or that the real 2B/13B/LTX-2 weights load
(those paths are bypassed by the tiny pipeline).
"""
import ast
import json
import pathlib
import subprocess
import sys

import nbformat
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
NBS = {"baseline": ROOT / "notebooks" / "ltxv_2b_distilled_baseline.ipynb",
       "memory": ROOT / "notebooks" / "ltxv_memory_study.ipynb",
       "research": ROOT / "notebooks" / "ltxv_memory_research.ipynb",
       "avatar": ROOT / "notebooks" / "ltxv_avatar.ipynb"}
NB = NBS["baseline"]


@pytest.mark.parametrize("which", list(NBS))
def test_notebook_is_up_to_date_with_its_sources(which):
    """The committed .ipynb must equal a fresh build (otherwise someone edited a cell file or the
    package and forgot `python scripts/build_notebook.py`)."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_notebook
    fresh = build_notebook.build(which)
    committed = nbformat.read(NBS[which], 4)
    assert [c.source for c in fresh.cells] == [c.source for c in committed.cells]


@pytest.mark.parametrize("which", list(NBS))
def test_every_code_cell_parses(which):
    nb = nbformat.read(NBS[which], 4)
    nbformat.validate(nb)
    for i, c in enumerate(nb.cells):
        if c.cell_type == "code":
            ast.parse(c.source, filename=f"cell{i}")


RUNNER = r'''
import sys, json, pathlib, nbformat
nb = nbformat.read(sys.argv[1], 4)
ns = {"__name__": "__main__", "SMOKE_TEST": True, "SKIP_INSTALL": True}
for i, c in enumerate(nb.cells):
    if c.cell_type != "code":
        continue
    try:
        exec(compile(c.source, f"cell{i}", "exec"), ns)
    except Exception:
        import traceback; traceback.print_exc()
        print(f"FAILED_CELL {i}"); sys.exit(1)
print("ALL_CELLS_OK")
'''


@pytest.mark.slow
def test_notebook_runs_end_to_end_in_smoke_mode(tmp_path):
    runner = tmp_path / "run.py"
    runner.write_text(RUNNER, encoding="utf-8")
    env = {**__import__("os").environ, "PYTHONPATH": "", "PYTHONIOENCODING": "utf-8", "MPLBACKEND": "Agg"}
    p = subprocess.run([sys.executable, str(runner), str(NB)], cwd=tmp_path, capture_output=True, text=True,
                       env=env, timeout=1500)
    tail = (p.stdout + "\n" + p.stderr)[-6000:]
    assert "ALL_CELLS_OK" in p.stdout, tail

    res = json.loads((tmp_path / "results_smoke.json").read_text(encoding="utf-8"))
    for key, minimum in [("experiment_1_prompt_quality", 4), ("experiment_2_temporal_consistency", 2),
                         ("experiment_4_prompt_expansion", 4), ("experiment_5_motion_recovery", 4),
                         ("experiment_6_variance_guidance", 2), ("experiment_7_best_of_n", 2),
                         ("experiment_8_chaining", 3)]:
        assert len(res[key]) >= minimum, (key, len(res[key]), tail)
    assert res["experiment_3_distilled_vs_full"] == []
    # interventions actually engaged (not silently falling back to baseline):
    assert all(r["note"] is None for r in res["experiment_5_motion_recovery"])
    guided = [r for r in res["experiment_6_variance_guidance"] if r["lambda"] > 0]
    assert guided and all(r["guided_steps"] > 0 and not r["guidance_errors"] for r in guided)
    assert (tmp_path / "outputs_smoke" / "human_rating_sheet.csv").exists()


@pytest.mark.slow
def test_memory_notebook_runs_end_to_end_in_smoke_mode(tmp_path):
    runner = tmp_path / "run.py"
    runner.write_text(RUNNER, encoding="utf-8")
    env = {**__import__("os").environ, "PYTHONPATH": "", "PYTHONIOENCODING": "utf-8", "MPLBACKEND": "Agg"}
    p = subprocess.run([sys.executable, str(runner), str(NBS["memory"])], cwd=tmp_path, capture_output=True, text=True,
                       env=env, timeout=1500)
    tail = (p.stdout + "\n" + p.stderr)[-6000:]
    assert "ALL_CELLS_OK" in p.stdout, tail

    res = json.loads((tmp_path / "memory_results_smoke.json").read_text(encoding="utf-8"))
    probe = res["probe"]
    conds = {r["condition"] for r in probe}
    assert "none" in conds and any(c.startswith("mem[") for c in conds), conds
    assert any(c.startswith("none_noise") for c in conds), conds
    # memory tokens really were added (not silently dropped) and every probe row has the evaluation fields
    assert all(r["n_extra"] > 0 for r in probe if r["condition"].startswith("mem["))
    assert all(r["n_extra"] == 0 for r in probe if r["condition"] == "none")
    assert all({"res_recovery", "motion_retention", "res_anchor_late"} <= set(r) for r in probe)
    # chains + single-pass control both ran and have identity curves
    variants = {r["variant"] for r in res["chains"]}
    assert {"none", "anchor", "single-pass x1.0"} <= variants, variants
    assert all("res_curve" in r for r in res["chains"] if "error" not in r), tail
    assert (tmp_path / "memory_outputs_smoke" / "human_rating_sheet.csv").exists() or not res["meta"]["probe_best"]
    if res["meta"]["probe_best"] and res["meta"]["guided_best_w"] is not None:
        assert res["guidance"] and all(r["guided_steps"] > 0 and not r["guidance_errors"] for r in res["guidance"]), res["guidance"]


@pytest.mark.slow
def test_research_notebook_runs_end_to_end_in_smoke_mode(tmp_path):
    runner = tmp_path / "run.py"
    runner.write_text(RUNNER, encoding="utf-8")
    env = {**__import__("os").environ, "PYTHONPATH": "", "PYTHONIOENCODING": "utf-8", "MPLBACKEND": "Agg"}
    p = subprocess.run([sys.executable, str(runner), str(NBS["research"])], cwd=tmp_path, capture_output=True, text=True,
                       env=env, timeout=1800)
    tail = (p.stdout + "\n" + p.stderr)[-6000:]
    assert "ALL_CELLS_OK" in p.stdout, tail

    res = json.loads((tmp_path / "memory_research_results_smoke.json").read_text(encoding="utf-8"))
    assert res["meta"]["units"] >= 3                                           # enough units for a hypothesis to be decidable
    # R1: the release schedule really ran (not silently a no-op) and the trace shows which steps hid the memory
    rel = [r for r in res["release"] if r.get("window") == [0.0, 0.5]]
    assert rel and all(r["trace"] == ["plain", "released", "released"] or "released" in r["trace"] for r in rel), rel[:1]
    assert all(not r.get("modulator_errors") for r in res["release"] + res["split"])
    # R2: split guidance engaged on every guided row
    guided = [r for r in res["split"] if (r["w_dc"], r["w_ac"]) != (1.0, 1.0)]
    assert guided and all(set(r["trace"]) == {"guided"} for r in guided), guided[:1]
    # R3: matched-noise baselines exist for every noise level
    assert {r["condition"] for r in res["noise"] if not r["is_memory"]} == {f"none|n{n}" for n in (0.0, 0.15)}
    # R4: every declared policy ran, the bank kept its anchor, the controller adapted
    variants = {r["variant"] for r in res["chains"]}
    assert {"naive", "anchor_fixed", "controller", "hippo", "keepall", "anchor_prev", "anchor_fixed+release50", "anchor_fixed+damp"} <= variants, variants
    hippo = [r for r in res["chains"] if r["variant"] == "hippo"]
    assert hippo and all(any(e["role"] == "anchor" for e in r["bank"]) for r in hippo)
    # verdicts: all five hypotheses reported; a smoke run uses random weights, so no verdict may be trusted
    assert [h["id"] for h in res["report"]] == ["H1", "H2", "H3", "H4", "H5"]
    assert (tmp_path / "memory_research_REPORT_smoke.md").exists()


@pytest.mark.slow
def test_avatar_notebook_runs_end_to_end_in_smoke_mode(tmp_path):
    runner = tmp_path / "run.py"
    runner.write_text(RUNNER, encoding="utf-8")
    env = {**__import__("os").environ, "PYTHONPATH": "", "PYTHONIOENCODING": "utf-8", "MPLBACKEND": "Agg"}
    p = subprocess.run([sys.executable, str(runner), str(NBS["avatar"])], cwd=tmp_path, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=env, timeout=1800)
    tail = (p.stdout + "\n" + p.stderr)[-6000:]
    assert "ALL_CELLS_OK" in p.stdout, tail

    res = json.loads((tmp_path / "avatar_results_smoke.json").read_text(encoding="utf-8"))
    assert res["meta"]["units"] >= 3 and res["meta"]["chain_units"] >= 2                # enough units for a verdict to be decidable
    clips = {(r["image"], r["variant"]): r for r in res["clips"]}
    variants = {v for _, v in clips}
    assert {"plain", "composite", "pin_only", "pin"} <= variants, variants
    # the paste makes the outside exact. (On random weights every pixel moves, so the change mask covers the frame and there is
    # no background to compare: that the pin holds the pinned region is tested against the real pipeline in test_avatar.py.)
    assert all(r["bg_drift_mean"] < 1.0 for (u, v), r in clips.items() if v in ("composite", "pin")), [(k, r["bg_drift_mean"]) for k, r in clips.items()]
    # chains: every declared variant ran and the avatar chains held the background
    chains = {(r["image"], r["variant"]): r for r in res["chains"]}
    assert {v for _, v in chains} == {"naive", "avatar_composite", "avatar_pin"}
    assert all(r["bg_drift_end"] < 1.0 for (i, v), r in chains.items() if v != "naive"), [(k, r["bg_drift_end"]) for k, r in chains.items()]
    assert [h["id"] for h in res["verdicts"]] == ["A1", "A2", "A3", "B1", "B2", "C1", "D1", "D2", "E1", "E2", "F1", "F2", "G1", "G2"]
    # face box + memory: every variant ran, memory variants really carried extra tokens, the base did not, rows have the face metrics
    fc = res["face_clips"]
    assert {r["variant"] for r in fc} == {"base", "past1.0", "past0.5", "early1.0", "early0.5"}, {r["variant"] for r in fc}
    assert all(r["n_extra"] > 0 for r in fc if r["variant"] != "base") and all(r["n_extra"] == 0 for r in fc if r["variant"] == "base")
    assert all({"face_late", "face_motion", "bg_drift_mean"} <= set(r) for r in fc)
    assert all(r["bg_drift_mean"] < 1.0 for r in fc)                                # pasted outside the face box
    assert {r["variant"] for r in res["face_chains"]} == {"base", "past1.0", "early1.0"}
    # tracked + gated chains: every variant ran, candidates were really compared, the held-out metric exists, the paste held the background
    gc = res["gated_chains"]
    assert {r["variant"] for r in gc} == {"base", "fixed", "tracked", "gated", "gated_tracked"}, {r["variant"] for r in gc}
    assert all("face_heldout" in r and "face_last" in r and r["selection"] for r in gc)
    nc = res["naive_chains"]
    assert nc and all(r["variant"] == "naive" and "face_last" in r and "whole_last" in r for r in nc)
    assert all(len(seg["ident"]) == 2 for r in gc if r["variant"] == "gated" for seg in r["selection"])
    assert all(len(seg["ident"]) == 1 for r in gc if r["variant"] == "fixed" for seg in r["selection"])
    ic = res["identity_chains"]
    assert {r["variant"] for r in ic} == {"naive", "base", "fixed", "gated_tracked"}, {r["variant"] for r in ic}
    assert len({r["img"] for r in ic}) >= 2 and all("face_heldout" in r and "face_min" in r for r in ic)
    assert all(r["bg_drift_mean"] < 1.0 for r in ic if r["variant"] != "naive")
    ac = res["adapt_chains"]
    assert {r["variant"] for r in ac} == {"naive", "restart", "fixed", "adaptive"}, {r["variant"] for r in ac}
    assert all("jump_ratio" in r and "face_heldout" in r and r["strengths"] for r in ac)
    # the restart baseline starts every segment from the photo, the adaptive chain logs a strength per segment, always-on memory is 1.0 everywhere
    assert all(g["strength"] == 1.0 for r in ac if r["variant"] == "fixed" for g in r["strengths"])
    assert all(g["strength"] == 0.0 for r in ac if r["variant"] in ("naive", "restart") for g in r["strengths"])
    assert all(0.0 <= g["strength"] <= 1.0 for r in ac if r["variant"] == "adaptive" for g in r["strengths"])
    lc = res["long_chains"]
    assert {r["variant"] for r in lc} == {"naive", "fixed", "adaptive"} and all(r["kind"] == "long" for r in lc)
    gf = res["adaptfr_chains"]
    assert {r["variant"] for r in gf} == {"fixed", "adaptive", "adaptive_fr"} and all("fr_last" in r and r["strengths"] for r in gf)
    assert all(g["strength"] == 1.0 for r in gf if r["variant"] == "fixed" for g in r["strengths"])
    assert all(0.0 <= g["strength"] <= 1.0 for r in gf if r["variant"] == "adaptive_fr" for g in r["strengths"])
    assert all(r["num_frames"] > min(x["num_frames"] for x in ac) for r in lc)                     # longer than the 12 s chains
    assert "WARNING: the pin ran" not in p.stdout
