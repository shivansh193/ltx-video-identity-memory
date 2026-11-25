# --- Evaluation: pre-registered verdicts, trade-off plots, blind A/B sheet, report -------------------------
import matplotlib
if SMOKE_TEST:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ltx_baseline.selection import write_blind_rating_sheet


def not_run(hid, claim):
    return {"id": hid, "claim": claim, "rule": "", "verdict": "INCONCLUSIVE", "evidence": "part not run", "details": {}}


report = [
    h1_release(rows["release"], metric_release) if rows["release"] else not_run("H1", "Early-only memory keeps identity without freezing"),
    h2_dynamic_damped(rows["split"], metric_split) if rows["split"] else not_run("H2", "Damping the dynamic part of a freezing memory restores motion"),
    h3_static_boost(rows["split"], metric_split, SPLIT_REF_STATIC) if rows["split"] else not_run("H3", "Boosting only the static part improves identity cheaply"),
    h4_beats_noise(rows["noise"], metric_noise) if rows["noise"] else not_run("H4", "Memory helps beyond the conditioning-noise knob"),
    h5_chains(chain_rows) if chain_rows else not_run("H5", "Feedback-driven policies beat naive chaining at matched motion"),
]
print("=== VERDICTS (rules fixed before the run; ltx_baseline/memory_hypotheses.py) ===")
for h in report:
    print(f"{h['id']}  {h['verdict']:14} {h['claim']}\n      {h['evidence']}")
print("\nCaution: units =", len(UNITS), "(image x seed); chain units =", len(CHAIN_UNITS), "-- a pilot. Look at the clips and fill the blind sheet before believing any verdict.")

# ---- plot 1: every condition of R1-R3 on (worst-unit motion kept) x (mean recovery) ----
pts = []
for group, metric in (("release", metric_release), ("split", metric_split), ("noise", metric_noise)):
    if rows[group]:
        df = pd.DataFrame(rows[group])
        g = df[df.condition != "none"].groupby("condition")
        for cond, d in g:
            if not cond.startswith("none"):
                pts.append((group, cond, float(d["motion_retention"].min()), float(d[metric].mean())))
if pts:
    fig, ax = plt.subplots(figsize=(9, 6.5))
    ax.axvspan(MOTION_FLOOR, max(1.6, max(p[2] for p in pts) + 0.1), ymin=0.0, alpha=0.06, color="green")
    ax.axvline(MOTION_FLOOR, color="grey", ls=":"); ax.axhline(0, color="grey", ls=":")
    marks = {"release": "o", "split": "s", "noise": "^"}
    for group, cond, x, y in pts:
        ax.scatter(x, y, marker=marks[group], c="tab:green" if x >= MOTION_FLOOR and y >= 0.25 else "tab:blue", alpha=.8, s=45)
    for group, cond, x, y in sorted(pts, key=lambda p: -p[3])[:6] + [p for p in pts if p[2] >= MOTION_FLOOR and p[3] >= 0.25]:
        ax.annotate(cond, (x, y), fontsize=6, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel(f"worst-unit motion kept (floor {MOTION_FLOOR})"); ax.set_ylabel(f"mean identity recovery ({metric_release})")
    ax.set_title("R1 (o) release, R2 (square) split guidance, R3 (triangle) noise grid. Green = passes the pre-registered bar")
    ax.grid(alpha=.3); plt.tight_layout(); plt.savefig(OUT_DIR / "research_tradeoff.png", dpi=110); plt.show()

# ---- hypervolume: one number per family for the whole identity/motion curve above the floor ----
hv_rows = []
for group, metric, fam in (("release", metric_release, lambda r: r.get("placement")), ("split", metric_split, lambda r: f"{r.get('placement')}@{r.get('strength')}"),
                           ("noise", metric_noise, lambda r: f"{r.get('placement')}@{r.get('strength')}")):
    fams = {}
    for r in rows[group]:
        if r.get("placement"):
            fams.setdefault(fam(r), {}).setdefault(r["condition"], []).append(r)
    for f, conds in fams.items():
        points = [(min(x["motion_retention"] for x in rs), float(np.mean([x[metric] for x in rs]))) for rs in conds.values()]
        hv_rows.append({"group": group, "family": f, "hypervolume": round(hypervolume(points, (MOTION_FLOOR, 0.0)), 4), "n_conditions": len(points)})
if hv_rows:
    print("\nHypervolume above (motion floor, recovery 0) -- how much useful trade-off a family reaches (0 = none):")
    show(pd.DataFrame(hv_rows))

# ---- chain identity curves ----
ok_chain = [r for r in chain_rows if "error" not in r]
if ok_chain:
    fig, ax = plt.subplots(figsize=(10, 4.5))
    first = ok_chain[0]["image"]
    for r in ok_chain:
        if r["image"] == first:
            ax.plot([i / FPS for i in range(len(r["identity_curve"]))], r["identity_curve"], lw=1.2,
                    label=f"{r['variant']} (motion {r['motion']:.2f})")
    ax.set_xlabel("time (s)"); ax.set_ylabel(f"identity vs. original ({ok_chain[0]['identity_key']})")
    ax.set_title("R4: identity over a chain, by memory policy (compare at similar motion)")
    ax.grid(alpha=.3); ax.legend(fontsize=6); plt.tight_layout(); plt.savefig(OUT_DIR / "research_chains.png", dpi=110); plt.show()

# ---- blind A/B sheet: for each group, the best qualifying config vs. no memory; best chain vs. naive ----
pairs, pair_desc = [], []
for group, metric in (("release", metric_release), ("split", metric_split), ("noise", metric_noise)):
    if not rows[group]:
        continue
    df = pd.DataFrame([r for r in rows[group] if r.get("is_memory", r["condition"] != "none") and not r["condition"].startswith("none")])
    if df.empty:
        continue
    g = df.groupby("condition").agg(rec=(metric, "mean"), worst=("motion_retention", "min"))
    g = g[g.worst >= MOTION_FLOOR]
    if g.empty:
        continue
    best = g.rec.idxmax()
    for img, seed in UNITS[:2]:
        u = uid(img, seed)
        base = "none" if group != "noise" else "none|n" + str(next(r["noise"] for r in rows[group] if r["condition"] == best))
        if (group, u, best) in clip_store and (group, u, base) in clip_store:
            pairs.append((copy_clip(clip_store[(group, u, best)], f"ab_{group}_{img}_s{seed}_candidate"),
                          copy_clip(clip_store[(group, u, base)], f"ab_{group}_{img}_s{seed}_none")))
            pair_desc.append(f"{group}: {best} vs {base} ({u})")
naive_u = {r["image"]: r for r in ok_chain if r["variant"] == "naive"}
for u, nv in naive_u.items():
    key = "dino_last" if "dino_last" in nv else "res_last"
    cands = [r for r in ok_chain if r["image"] == u and r["variant"] != "naive" and 0.8 <= r["motion"] / max(nv["motion"], 1e-9) <= 1.25]
    if cands:
        best_c = max(cands, key=lambda r: r[key])
        pairs.append((copy_clip(chain_clips[(u, best_c["variant"])], f"ab_chain_{u.replace('#', '_')}_best"),
                      copy_clip(chain_clips[(u, "naive")], f"ab_chain_{u.replace('#', '_')}_naive")))
        pair_desc.append(f"chains: {best_c['variant']} vs naive ({u})")
if pairs:
    write_blind_rating_sheet(OUT_DIR / "human_rating_sheet.csv", pairs)
    (OUT_DIR / "human_rating_pairs.txt").write_text("\n".join(f"{i}: {d}" for i, d in enumerate(pair_desc)), encoding="utf-8")
    print(f"\nblind A/B sheet: {OUT_DIR / 'human_rating_sheet.csv'} ({len(pairs)} pairs). Rate BEFORE opening *_KEY.csv; pair descriptions are in "
          "human_rating_pairs.txt (which also names the configs -- don't read it before rating).")
else:
    print("\nno qualifying configuration or matched-motion chain -> no A/B pairs written (nothing earned a human comparison)")

# ---- report + results ----
meta = {"smoke": SMOKE_TEST, "quick": QUICK, "model": ACTIVE_MODEL, "steps": NUM_STEPS, "fps": FPS, "resolution": f"{IMG_W}x{IMG_H}",
        "seeds": SEEDS, "images": RES_IMAGES, "units": len(UNITS), "chain_units": len(CHAIN_UNITS), "drift_level": DRIFT_LEVEL,
        "motion_floor": MOTION_FLOOR, "parts": sorted(RUN_PARTS), "gpu": torch.cuda.get_device_name(0) if CUDA else None,
        "metrics": {"release": metric_release, "split": metric_split, "noise": metric_noise}}
md = ["# Memory research kit: verdicts", "",
      f"Model `{ACTIVE_MODEL}`, {IMG_W}x{IMG_H} @ {FPS} fps, {NUM_STEPS} steps; units = {len(UNITS)} (image x seed), chain units = {len(CHAIN_UNITS)}. "
      "A pilot: verdicts are decision-rule outputs, not significance tests.", "", format_report(report), ""]
for group, metric in (("release", metric_release), ("split", metric_split), ("noise", metric_noise)):
    if rows[group]:
        md += [f"## {group}", "", "```", summary_table(group, metric).to_string(), "```", ""]
if hv_rows:
    md += ["## hypervolume", "", "```", pd.DataFrame(hv_rows).to_string(index=False), "```", ""]
REPORT_PATH = "memory_research_REPORT_smoke.md" if SMOKE_TEST else "memory_research_REPORT.md"
open(REPORT_PATH, "w", encoding="utf-8").write("\n".join(md))
RESULTS_PATH = "memory_research_results_smoke.json" if SMOKE_TEST else "memory_research_results.json"
with open(RESULTS_PATH, "w", encoding="utf-8") as f:
    json.dump({"meta": meta, "report": report, "release": rows["release"], "split": rows["split"], "noise": rows["noise"],
               "chains": chain_rows, "hypervolume": hv_rows}, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print("\nwrote", RESULTS_PATH, "and", REPORT_PATH)
