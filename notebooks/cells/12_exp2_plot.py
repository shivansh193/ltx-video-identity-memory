# --- Experiment 2: timelines -----------------------------------------------------------
# Top: pixel motion per step. Middle: consecutive-frame appearance similarity. Bottom: similarity
# to the ANCHOR image -- a steady decline here with a flat middle panel is slow identity drift.
import matplotlib
if SMOKE_TEST:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

ok2 = [r for r in exp2_records if "error" not in r]
if ok2:
    fig, ax = plt.subplots(3, 1, figsize=(10, 9))
    for r in ok2:
        t = lambda s: [i / FPS for i in range(len(s))]
        ax[0].plot(t(r["per_step_flow_mag"]), r["per_step_flow_mag"], lw=1.2, label=f"{r['duration_label']} (CV={r['flow_cv']:.2f})")
        ax[1].plot(t(r["per_step_feat_sim"]), r["per_step_feat_sim"], lw=1.2, label=f"{r['duration_label']} (min={r['feat_sim_min']:.3f})")
        ax[2].plot(t(r["per_frame_anchor_sim"]), r["per_frame_anchor_sim"], lw=1.2, label=f"{r['duration_label']} (last={r['anchor_sim_last']:.3f})")
    for a, yl, ti in zip(ax, ["flow px/step @256x160", "adjacent-frame similarity", "similarity to anchor image"],
                         ["Pixel motion", "Appearance stability", "Identity drift vs. anchor"]):
        a.set_ylabel(yl); a.set_title(ti); a.grid(alpha=.3); a.legend()
    ax[2].set_xlabel("time into clip (s)")
    plt.tight_layout(); plt.savefig(OUT_DIR / "exp2_timelines.png", dpi=110); plt.show()
else:
    print("no exp2 data to plot")
