# --- Evaluation: tables, plots, blind human sheet, verdict, results.json ------------------------------------
import matplotlib
if SMOKE_TEST:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from ltx_baseline.selection import write_blind_rating_sheet

all_probe = probe_rows + guided_rows
ok_chain = [r for r in chain_rows if "error" not in r]

# ---- plot 1: probe trade-off (recovery vs motion retention), Pareto front marked ----
if all_probe:
    df = pd.DataFrame(all_probe)
    agg = df.groupby("condition", sort=False)[[SELECT_METRIC, "motion_retention"]].mean()
    pts = list(zip(agg["motion_retention"], agg[SELECT_METRIC]))
    front = set(pareto_front(pts))
    fig, ax = plt.subplots(figsize=(8, 6))
    for i, (cond, (x, y)) in enumerate(zip(agg.index, pts)):
        col = "tab:red" if cond.startswith("none") else ("tab:green" if "+MG" in cond else "tab:blue")
        ax.scatter(x, y, c=col, s=60 if i in front else 25, edgecolors="k" if i in front else "none")
        if i in front or cond == "none":
            ax.annotate(cond, (x, y), fontsize=7, xytext=(4, 3), textcoords="offset points")
    ax.axvline(MOTION_FLOOR, color="grey", ls=":"); ax.axhline(0, color="grey", ls=":")
    ax.set_xlabel("motion retention (vs no memory)"); ax.set_ylabel(f"drift recovery ({SELECT_METRIC})")
    ax.set_title("Probe: red = no memory / noise controls, blue = memory token, green = + memory guidance")
    ax.grid(alpha=.3); plt.tight_layout(); plt.savefig(OUT_DIR / "probe_tradeoff.png", dpi=110); plt.show()

# ---- plot 2: strength sweep at the best placement (D2) ----
if probe_best:
    p_star = _COND.match(probe_best).group(1)
    sw = df[df.condition.str.startswith(f"mem[{p_star}]@")].copy()
    sw["s"] = sw.condition.str.extract(r"@([\d.]+)")[0].astype(float)
    g = sw.groupby("s")[[SELECT_METRIC, "motion_retention"]].mean().sort_index()
    fig, ax = plt.subplots(figsize=(6, 4)); ax.plot(g.index, g[SELECT_METRIC], "o-", label="recovery")
    ax.plot(g.index, g["motion_retention"], "s--", label="motion retention")
    ax.set_xlabel(f"memory strength at placement '{p_star}'"); ax.legend(); ax.grid(alpha=.3)
    ax.set_title("D2: strength = how much the model may correct the memory"); plt.tight_layout()
    plt.savefig(OUT_DIR / "strength_sweep.png", dpi=110); plt.show()

# ---- plot 3: chains + single-pass identity curves (D6) ----
if ok_chain:
    fig, ax = plt.subplots(figsize=(10, 4.5))
    key = "dino_curve" if all("dino_curve" in r for r in ok_chain) else "res_curve"
    for r in ok_chain:
        if r["image"] == CHAIN_IMAGES[0]:
            ax.plot([i / FPS for i in range(len(r[key]))], r[key], lw=1.3, ls="--" if r["kind"] == "single" else "-", label=f"{r['variant']} (last={r[key.replace('curve', 'last')]:.3f})")
    for b in ok_chain[0]["boundaries"][1:]:
        ax.axvline(b / FPS, color="grey", ls=":", lw=.8)
    ax.set_xlabel("time (s)"); ax.set_ylabel(f"similarity to the original image ({key.split('_')[0]})")
    ax.set_title("Identity over a long clip: chains with memory vs single pass (dashed). Dotted = segment seams")
    ax.grid(alpha=.3); ax.legend(fontsize=7); plt.tight_layout(); plt.savefig(OUT_DIR / "chain_identity.png", dpi=110); plt.show()
    t = pd.DataFrame(ok_chain)[["image", "variant", "res_last", "dino_last", "motion", "flow_cv", "seam_ratio", "seconds"]].round(3)
    print("\nChains vs single pass (similarity to the original image over the last quarter; higher = less drift):")
    display(t) if "display" in globals() else print(t)

# ---- blind human A/B sheet: best memory vs no memory (probe) and best chain vs naive chain ----
pairs = []
if probe_best:
    for img_name in PROBE_IMAGES:
        pairs.append((save_clip(probe_frames[(img_name, probe_best)], f"ab_probe_{img_name}_memory"),
                      save_clip(probe_frames[(img_name, "none")], f"ab_probe_{img_name}_none")))
for img_name in CHAIN_IMAGES:
    cand = [r for r in ok_chain if r["image"] == img_name and r["kind"] == "chain" and r["variant"] != "none"]
    if cand and (img_name, "none") in chain_frames:
        best_c = max(cand, key=lambda r: r.get("dino_last", r["res_last"]))
        pairs.append((save_clip(chain_frames[(img_name, best_c["variant"])], f"ab_chain_{img_name}_best"),
                      save_clip(chain_frames[(img_name, "none")], f"ab_chain_{img_name}_naive")))
if pairs:
    write_blind_rating_sheet(OUT_DIR / "human_rating_sheet.csv", pairs)
    print(f"\nblind A/B sheet: {OUT_DIR / 'human_rating_sheet.csv'}  ({len(pairs)} pairs; fill 'preferred' A/B/tie BEFORE opening *_KEY.csv)")

# ---- verdict (rule-based, deliberately conservative) ----
print("\n=== VERDICT (probe) ===")
if probe_best:
    mem = [r for r in all_probe if r["condition"] == probe_best]
    rec = float(np.mean([r[SELECT_METRIC] for r in mem])); ret = float(np.mean([r["motion_retention"] for r in mem]))
    imp = paired_summary(all_probe, "none", SELECT_METRIC, margin=0.02)[probe_best]
    noise_best = max((float(np.mean([r[SELECT_METRIC] for r in all_probe if r["condition"] == c])) for c in set(r["condition"] for r in all_probe if r["condition"].startswith("none_noise"))), default=float("nan"))
    print(f"best memory config {probe_best}: recovery {rec:+.2f} (1 = back to the anchor), motion retention {ret:.2f}, improved {imp['improved']}/{imp['n']} images")
    print(f"strongest simple alternative (more cond. noise): recovery {noise_best:+.2f}")
    verdict = ("memory tokens are used and beat the noise baseline" if rec > 0.1 and imp["improved"] > imp["n"] / 2 and rec > noise_best
               else "weak or no evidence that memory tokens help here")
    print("->", verdict, "| caution: N images =", imp["n"], ", one seed; check the clips and the human sheet before believing it.")
else:
    print("no memory config kept the motion floor on every image -> memory tokens did not help in this protocol (a legitimate negative result)")

results = {"meta": {"smoke": SMOKE_TEST, "quick": QUICK, "model": ACTIVE_MODEL, "steps": NUM_STEPS, "fps": FPS,
                    "resolution": f"{IMG_W}x{IMG_H}", "seed": SEED, "drift_level": DRIFT_LEVEL, "motion_floor": MOTION_FLOOR,
                    "select_metric": SELECT_METRIC, "probe_best": probe_best, "probe_ranked": probe_ranked,
                    "guided_best_w": guided_best_w, "chain_cfg": cfg_name, "memory_helps_probe": memory_helps_probe,
                    "placement_offset": PLACEMENT_OFFSET, "images": PROBE_IMAGES, "chain_images": CHAIN_IMAGES,
                    "gpu": torch.cuda.get_device_name(0) if CUDA else None},
           "probe": probe_rows, "guidance": guided_rows, "chains": chain_rows}
RESULTS_PATH = "memory_results_smoke.json" if SMOKE_TEST else "memory_results.json"
with open(RESULTS_PATH, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print("\nwrote", RESULTS_PATH)
