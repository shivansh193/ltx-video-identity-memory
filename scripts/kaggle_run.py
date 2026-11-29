"""Push a notebook to Kaggle as a private T4 kernel, check on it, and pull the results back.

    python scripts/kaggle_run.py push  research --smoke            # dry run: builds the folder, prints the command
    python scripts/kaggle_run.py push  research --smoke --go       # actually pushes (this STARTS a Kaggle run)
    python scripts/kaggle_run.py push  research --parts release split --go
    python scripts/kaggle_run.py push  research --quick --go
    python scripts/kaggle_run.py status research
    python scripts/kaggle_run.py pull   research                   # -> results/kaggle_research/

Why it exists: the notebooks read their switches (SMOKE_TEST, QUICK, RUN_PARTS) from globals, so one
injected first cell is all it takes to run a subset or a smoke pass without editing the notebook.
Nothing here is run automatically; `push` without --go changes nothing on Kaggle. The Kaggle CLI must
already be authenticated (`kaggle config view`).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import tempfile

import nbformat

ROOT = pathlib.Path(__file__).resolve().parent.parent
NOTEBOOKS = {"baseline": "ltxv_2b_distilled_baseline.ipynb", "memory": "ltxv_memory_study.ipynb",
             "research": "ltxv_memory_research.ipynb", "avatar": "ltxv_avatar.ipynb"}
PARTS = {"release", "split", "noise", "chains"}                 # research
AVATAR_PARTS = {"clips", "chains", "facemem", "gated", "naive", "idents", "adapt", "long", "adaptfr"}
ALL_PARTS = {"research": PARTS, "avatar": AVATAR_PARTS}


def kaggle_user() -> str:
    out = subprocess.run(["kaggle", "config", "view"], capture_output=True, text=True).stdout
    for line in out.splitlines():
        if line.strip().startswith("- username:"):
            return line.split(":", 1)[1].strip()
    raise SystemExit("could not read the Kaggle username from `kaggle config view` -- is the CLI authenticated?")


def slug_for(nb: str, parts, smoke: bool, quick: bool) -> str:
    base = {"baseline": "ltxv-baseline", "memory": "ltxv-memory-study", "research": "ltxv-memory-research", "avatar": "ltxv-avatar"}[nb]
    tag = "-smoke" if smoke else "-quick" if quick else ""
    if parts and set(parts) != ALL_PARTS.get(nb, set()):
        tag += "-" + "-".join(sorted(parts))
    return base + tag


def build_folder(nb: str, parts, smoke: bool, quick: bool, slug: str, user: str) -> pathlib.Path:
    folder = pathlib.Path(tempfile.mkdtemp(prefix="kaggle_run_"))
    src = nbformat.read(ROOT / "notebooks" / NOTEBOOKS[nb], 4)
    lines = []
    if smoke:
        lines.append("SMOKE_TEST = True")
    if quick:
        lines.append("QUICK = True")
    if parts:
        allowed = ALL_PARTS.get(nb)
        if allowed is None or set(parts) - allowed:
            raise SystemExit(f"--parts only applies to the research or avatar notebook; for {nb} it must be among {sorted(allowed or [])}")
        lines.append(f"RUN_PARTS = {sorted(parts)!r}")
    diag = (ROOT / "scripts" / "kaggle_diag_header.py").read_text(encoding="utf-8")
    header = "# injected by scripts/kaggle_run.py -- the notebook reads these switches from globals\n" + "\n".join(lines) + "\n\n" + diag
    src.cells.insert(0, nbformat.v4.new_code_cell(header))
    code_file = NOTEBOOKS[nb]
    nbformat.write(src, folder / code_file)
    meta = {"id": f"{user}/{slug}", "title": slug, "code_file": code_file, "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
            "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": []}
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return folder


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["push", "status", "pull"])
    ap.add_argument("notebook", choices=sorted(NOTEBOOKS))
    ap.add_argument("--smoke", action="store_true", help="SMOKE_TEST = True (tiny random model; validates the notebook on Kaggle)")
    ap.add_argument("--quick", action="store_true", help="QUICK = True (roughly half-size run)")
    ap.add_argument("--parts", nargs="+", help="research: any of " + " ".join(sorted(PARTS)) + " | avatar: any of " + " ".join(sorted(AVATAR_PARTS)))
    ap.add_argument("--go", action="store_true", help="really push (starts a Kaggle run). Without it nothing leaves this machine.")
    a = ap.parse_args()
    if a.smoke and a.quick:
        ap.error("--smoke and --quick are exclusive")
    user = kaggle_user()
    slug = slug_for(a.notebook, a.parts, a.smoke, a.quick)
    ref = f"{user}/{slug}"
    if a.action == "status":
        return subprocess.run(["kaggle", "kernels", "status", ref]).returncode
    if a.action == "pull":
        out = ROOT / "results" / f"kaggle_{slug}"
        out.mkdir(parents=True, exist_ok=True)
        return subprocess.run(["kaggle", "kernels", "output", ref, "-p", str(out)]).returncode
    folder = build_folder(a.notebook, a.parts, a.smoke, a.quick, slug, user)
    cmd = ["kaggle", "kernels", "push", "-p", str(folder), "--accelerator", "NvidiaTeslaT4"]
    print(f"kernel   : https://www.kaggle.com/code/{ref}  (private, T4, internet on)")
    print(f"folder   : {folder}")
    print("command  :", " ".join(cmd))
    if not a.go:
        print("\nDRY RUN -- nothing was pushed. Add --go to start the run.")
        return 0
    return subprocess.run(cmd).returncode


if __name__ == "__main__":
    sys.exit(main())
