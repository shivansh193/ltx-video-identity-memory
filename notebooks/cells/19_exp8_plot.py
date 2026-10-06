# --- Experiment 8: identity-drift curves ----------------------------------------------------
import matplotlib
if SMOKE_TEST:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

if exp8_records:
    fig, ax = plt.subplots(figsize=(10, 4))
    for r in exp8_records:
        ax.plot([i / FPS for i in range(len(r["per_frame_anchor_sim"]))], r["per_frame_anchor_sim"], lw=1.3,
                label=f"{r['variant']} (last={r['anchor_sim_last']:.3f})")
    for b in exp8_records[-1]["boundaries"][1:]:
        ax.axvline(b / FPS, color="grey", ls=":", lw=1)
    ax.set_xlabel("time (s)"); ax.set_ylabel("similarity to the original image")
    ax.set_title("Identity drift over a long clip (higher & flatter = better; dotted = segment seams)")
    ax.grid(alpha=.3); ax.legend(); plt.tight_layout()
    plt.savefig(OUT_DIR / "exp8_identity_drift.png", dpi=110); plt.show()
else:
    print("no exp8 data to plot")
