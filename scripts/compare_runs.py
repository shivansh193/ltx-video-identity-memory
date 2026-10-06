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
            "flow_cv": rec.get("flow_cv", rec.get("consistency_score_flow_cv")),
            "feat_sim_mean": rec.get("feat_sim_mean"),
        })
    return rows


def exp3_rows(run: dict) -> list[dict]:
    label = run["_file"]
    rows = []
    for rec in run.get("experiment_3_distilled_vs_full", []):
        rows.append({
            "run": label,
            "model": rec.get("model_key"),
            "params_b": rec.get("transformer_params_billion"),
            "identity_ok": rec.get("identity_ok"),
            "gen_time_s": rec.get("generation_time_sec"),
            "flow_mean": rec.get("flow_mag_mean"),
            "flow_cv": rec.get("flow_cv"),
            "feat_sim_mean": rec.get("feat_sim_mean"),
        })
    return rows


def exp4_rows(run: dict) -> list[dict]:
    label = run["_file"]
    rows = []
    for rec in run.get("experiment_4_prompt_expansion", []):
        rows.append({
            "run": label,
            "variant": rec.get("variant"),
            "words": rec.get("prompt_word_count"),
            "gen_time_s": rec.get("generation_time_sec"),
        })
    return rows


def _mean(vals):
    vals = [v for v in vals if isinstance(v, (int, float))]
    return round(sum(vals) / len(vals), 4) if vals else None


def exp5_rows(run: dict) -> list[dict]:
    recs = run.get("experiment_5_motion_recovery", [])
    out = []
    for cond in dict.fromkeys(r["condition"] for r in recs):
        rs = [r for r in recs if r["condition"] == cond]
        out.append({"run": run["_file"], "condition": cond, "n": len(rs),
                    "motion_px": _mean([r.get("flow_mag_mean") for r in rs]), "flow_cv": _mean([r.get("flow_cv") for r in rs]),
                    "feat_sim_min": _mean([r.get("feat_sim_min") for r in rs]),
                    "anchor_sim_min": _mean([r.get("anchor_sim_min") for r in rs])})
    return out


def exp6_rows(run: dict) -> list[dict]:
    recs = run.get("experiment_6_variance_guidance", [])
    out = []
    for lam in dict.fromkeys(r["lambda"] for r in recs):
        rs = [r for r in recs if r["lambda"] == lam]
        out.append({"run": run["_file"], "lambda": lam, "n": len(rs),
                    "motion_px": _mean([r.get("flow_mag_mean") for r in rs]), "flow_cv": _mean([r.get("flow_cv") for r in rs]),
                    "feat_sim_min": _mean([r.get("feat_sim_min") for r in rs]),
                    "anchor_sim_min": _mean([r.get("anchor_sim_min") for r in rs])})
    return out


def exp7_rows(run: dict) -> list[dict]:
    return [{"run": run["_file"], "prompt": r["prompt_label"], "n": r["n"], "selected_seed": r["selected_seed"],
             "dino_selected": r.get("heldout_dino_selected"), "dino_mean": r.get("heldout_dino_mean"),
             "dino_default_seed": r.get("heldout_dino_default_seed")}
            for r in run.get("experiment_7_best_of_n", [])]


def exp8_rows(run: dict) -> list[dict]:
    return [{"run": run["_file"], "variant": r["variant"], "frames": r["num_frames"],
             "anchor_last": _mean([r.get("anchor_sim_last")]), "anchor_min": _mean([r.get("anchor_sim_min")]),
             "flow_cv": _mean([r.get("flow_cv")]), "seam_x": _mean([r.get("seam_jump_ratio")]),
             "dino": _mean([r.get("dino_subject_consistency")])}
            for r in run.get("experiment_8_chaining", [])]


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
    e3 = [row for run in runs for row in exp3_rows(run)]
    e4 = [row for run in runs for row in exp4_rows(run)]
    e5 = [row for run in runs for row in exp5_rows(run)]
    e6 = [row for run in runs for row in exp6_rows(run)]
    e7 = [row for run in runs for row in exp7_rows(run)]
    e8 = [row for run in runs for row in exp8_rows(run)]
    NEW = [
        ("Experiment 5: motion recovery (low-pass conditioning x motion-aware prompt)", e5,
         ["run", "condition", "n", "motion_px", "flow_cv", "feat_sim_min", "anchor_sim_min"]),
        ("Experiment 6: temporal-variance guidance", e6,
         ["run", "lambda", "n", "motion_px", "flow_cv", "feat_sim_min", "anchor_sim_min"]),
        ("Experiment 7: verifier-gated best-of-N (held-out DINOv2)", e7,
         ["run", "prompt", "n", "selected_seed", "dino_selected", "dino_mean", "dino_default_seed"]),
        ("Experiment 8: chaining vs single-shot", e8,
         ["run", "variant", "frames", "anchor_last", "anchor_min", "flow_cv", "seam_x", "dino"]),
    ]

    print("== Experiment 1: prompt length vs generation time ==")
    print(_fmt_table(e1, ["run", "prompt", "words", "gen_time_s"]))

    print("== Experiment 2: duration vs motion / consistency ==")
    print(_fmt_table(e2, ["run", "clip", "resolution", "frames", "gen_time_s",
                           "flow_mean", "flow_var", "flow_cv", "feat_sim_mean"]))

    if e3:
        print("== Experiment 3: distilled vs full head-to-head ==")
        print(_fmt_table(e3, ["run", "model", "params_b", "identity_ok", "gen_time_s",
                               "flow_mean", "flow_cv", "feat_sim_mean"]))

    if e4:
        print("== Experiment 4: prompt expansion ==")
        print(_fmt_table(e4, ["run", "variant", "words", "gen_time_s"]))

    for title, rows, cols in NEW:
        if rows:
            print(f"== {title} ==")
            print(_fmt_table(rows, cols))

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
                                     "flow_mean", "flow_var", "flow_cv", "feat_sim_mean"]))
            f.write("```\n")
            if e3:
                f.write("\n## Experiment 3 -- distilled vs full head-to-head\n\n```\n")
                f.write(_fmt_table(e3, ["run", "model", "params_b", "identity_ok", "gen_time_s",
                                         "flow_mean", "flow_cv", "feat_sim_mean"]))
                f.write("```\n")
            if e4:
                f.write("\n## Experiment 4 -- prompt expansion\n\n```\n")
                f.write(_fmt_table(e4, ["run", "variant", "words", "gen_time_s"]))
                f.write("```\n")
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
