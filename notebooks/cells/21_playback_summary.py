# --- Summary tables + a few embedded clips --------------------------------------------------
import pandas as pd

try:
    from IPython.display import display, Video
except ImportError:                       # plain-python harness
    display = print
    Video = None


def table(records, cols, by=None):
    if not records:
        return None
    df = pd.DataFrame(records)
    cols = [c for c in cols if c in df.columns]
    if by:
        return df.groupby(by, sort=False)[[c for c in cols if c not in by]].mean(numeric_only=True).round(3)
    return df[cols].round(3)


for title, recs, cols, by in [
    ("Exp1  prompt length (mean over seeds)", exp1_records, ["prompt_label", "generation_time_sec", "flow_mag_mean", "flow_cv", "feat_sim_min"], ["prompt_label"]),
    ("Exp2  duration", [r for r in exp2_records if "error" not in r], ["duration_label", "generation_time_sec", "flow_mag_mean", "flow_cv", "feat_sim_min", "anchor_sim_last"], None),
    ("Exp3  distilled vs full", exp3_records, ["model_key", "transformer_params_billion", "generation_time_sec", "flow_mag_mean", "flow_cv", "feat_sim_min"], None),
    ("Exp4  prompt expansion (mean over seeds)", exp4_records, ["variant", "generation_time_sec", "flow_mag_mean", "flow_cv", "feat_sim_min"], ["variant"]),
    ("Exp5  motion recovery (mean)", exp5_records, ["condition", "flow_mag_mean", "flow_cv", "feat_sim_min", "anchor_sim_min"], ["condition"]),
    ("Exp6  variance guidance (mean)", exp6_records, ["lambda", "flow_mag_mean", "flow_cv", "feat_sim_min", "anchor_sim_min"], ["lambda"]),
    ("Exp8  chaining", exp8_records, ["variant", "num_frames", "anchor_sim_last", "anchor_sim_min", "flow_cv", "seam_jump_ratio", "dino_subject_consistency"], None),
]:
    t = table(recs, cols, by)
    if t is not None:
        print(f"\n{title}")
        display(t)

if Video is not None and not SMOKE_TEST:
    for rec in (exp2_records + exp8_records):
        if rec.get("output_path"):
            print("\n", rec.get("duration_label") or rec.get("variant"), rec["output_path"])
            try:
                display(Video(rec["output_path"], embed=True, width=IMG_W))
            except Exception as e:  # noqa: BLE001
                print("  (could not embed:", e, ")")
