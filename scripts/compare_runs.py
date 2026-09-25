"""Compare every archived results.json under results/ -- no GPU needed.

Run after archiving a new run (2B, 13B, whatever comes next) to regenerate the
comparison table that feeds the write-up for mam. Usage:

    python scripts/compare_runs.py
    python scripts/compare_runs.py --out results/comparison.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def load_runs(results_dir: Path) -> list[dict]:
    runs = []
    for path in sorted(results_dir.glob("*.json")):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        data["_file"] = path.name
        runs.append(data)
    return runs


def exp1_rows(run: dict) -> list[dict]:
    label = run["_file"]
    rows = []
    for rec in run.get("experiment_1_prompt_quality", []):
        rows.append({
            "run": label,
            "prompt": rec["prompt_label"],
            "words": rec["prompt_word_count"],
            "gen_time_s": rec["generation_time_sec"],
        })
    return rows


def exp2_rows(run: dict) -> list[dict]:
    label = run["_file"]
    rows = []
    for rec in run.get("experiment_2_temporal_consistency", []):
        rows.append({
            "run": label,
            "clip": rec["duration_label"],
            "resolution": rec["resolution"],
            "frames": rec["num_frames"],
            "gen_time_s": rec["generation_time_sec"],
            "flow_mean": rec.get("flow_mag_mean"),
            "flow_var": rec.get("consistency_score_flow_var"),
            "flow_cv": rec.get("consistency_score_flow_cv"),
        })
    return rows


def _fmt_table(rows: list[dict], cols: list[str]) -> str:
    if not rows:
        return "(no data)\n"
    widths = {c: max(len(c), *(len(str(r.get(c, ""))) for r in rows)) for c in cols}
    lines = [
        " | ".join(c.ljust(widths[c]) for c in cols),
        "-|-".join("-" * widths[c] for c in cols),
    ]
    for r in rows:
        lines.append(" | ".join(str(r.get(c, "")).ljust(widths[c]) for c in cols))
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    ap.add_argument("--out", type=Path, default=None, help="also write a markdown copy here")
    args = ap.parse_args()

    runs = load_runs(args.results_dir)
    if not runs:
        raise SystemExit(f"no *.json files found under {args.results_dir}")

    print(f"loaded {len(runs)} run(s) from {args.results_dir}\n")

    e1 = [row for run in runs for row in exp1_rows(run)]
    e2 = [row for run in runs for row in exp2_rows(run)]

    print("== Experiment 1: prompt length vs generation time ==")
    print(_fmt_table(e1, ["run", "prompt", "words", "gen_time_s"]))

    print("== Experiment 2: duration vs motion / consistency ==")
    print(_fmt_table(e2, ["run", "clip", "resolution", "frames", "gen_time_s",
                           "flow_mean", "flow_var", "flow_cv"]))

    # model-identity summary, when present (2B run2 onward)
    print("== Model identity (where recorded) ==")
    for run in runs:
        meta = run.get("meta", {})
        if "identity_ok" in meta:
            print(f"  {run['_file']}: identity_ok={meta['identity_ok']} "
                  f"params={meta.get('transformer_params_billion')}B "
                  f"source={meta.get('resolved_source')}")
        else:
            print(f"  {run['_file']}: (not recorded -- pre-verification run)")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write("# Run comparison\n\n")
            f.write(f"Generated from {len(runs)} file(s) in `{args.results_dir}`.\n\n")
            f.write("## Experiment 1 -- prompt length vs generation time\n\n```\n")
            f.write(_fmt_table(e1, ["run", "prompt", "words", "gen_time_s"]))
            f.write("```\n\n## Experiment 2 -- duration vs motion / consistency\n\n```\n")
            f.write(_fmt_table(e2, ["run", "clip", "resolution", "frames", "gen_time_s",
                                     "flow_mean", "flow_var", "flow_cv"]))
            f.write("```\n")
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
