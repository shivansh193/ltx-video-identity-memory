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
NB = ROOT / "notebooks" / "ltxv_2b_distilled_baseline.ipynb"


def test_notebook_is_up_to_date_with_its_sources():
    """The committed .ipynb must equal a fresh build (otherwise someone edited a cell file or the
    package and forgot `python scripts/build_notebook.py`)."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_notebook
    fresh = build_notebook.build()
    committed = nbformat.read(NB, 4)
    assert [c.source for c in fresh.cells] == [c.source for c in committed.cells]


def test_every_code_cell_parses():
    nb = nbformat.read(NB, 4)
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
