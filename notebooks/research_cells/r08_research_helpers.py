# --- Research helpers: units, one runner for every probe-style cell, tables --------------------------
import pandas as pd

from ltx_baseline.memory_eval import (finalize_rows, hypervolume, paired_bootstrap_ci, qualifying)
from ltx_baseline.memory_hypotheses import (format_report, h1_release, h2_dynamic_damped, h3_static_boost,
                                            h4_beats_noise, h5_chains)
from ltx_baseline.memory_modulation import MemoryModulator, latent_token_shape
from ltx_baseline.memory_policy import ChainVariant, MemoryController, run_policy_chain

SEEDS = SEEDS_RESEARCH
RES_IMAGES = IMAGE_NAMES[:N_UNIT_IMAGES]
UNITS = [(img, seed) for seed in SEEDS for img in RES_IMAGES]
PROBE_N = frames_for(PROBE_SECONDS)
PROBE_P = placements(PROBE_N, PLACEMENT_OFFSET)
SHAPE = latent_token_shape(pipe, PROBE_N, IMG_H, IMG_W)
drifted = {img: simulate_drift(anchors[img], DRIFT_LEVEL) for img in RES_IMAGES}
rows = {"release": [], "split": [], "noise": []}
clip_store = {}                                     # (group, unit, condition) -> frames, for the A/B sheet


def uid(img, seed):
    return f"{img}#s{seed}"


def show(df):
    display(df) if "display" in globals() else print(df.to_string())


def run_cell(group, img, seed, cname, items, *, noise=DEFAULT_COND_NOISE, window=None, w_dc=1.0, w_ac=1.0, meta=None):
    """One probe clip: degraded handoff + memory items, optional MemoryModulator. Skips rows already done."""
    unit = uid(img, seed)
    if any(r["image"] == unit and r["condition"] == cname for r in rows[group]):
        return
    ne = n_extra(items)
    needs_mod = ne > 0 and ((window is not None and tuple(window) != (0.0, 1.0)) or w_dc != 1.0 or w_ac != 1.0)
    mod = MemoryModulator(cpipe, ne, NUM_STEPS, window=window or (0.0, 1.0), w_dc=w_dc, w_ac=w_ac, shape=SHAPE) if needs_mod else None
    if mod is not None:
        with mod:
            frames, secs = gen(drifted[img], items, prompts[img], seed, PROBE_N, noise=noise)
    else:
        frames, secs = gen(drifted[img], items, prompts[img], seed, PROBE_N, noise=noise)
    m = probe_summary(frames, anchors[img], drifted[img], with_dino=True)
    m.update(group=group, image=unit, img=img, seed=seed, condition=cname, seconds=round(secs, 2), n_extra=ne, noise=noise,
             window=list(window) if window is not None else None, w_dc=w_dc, w_ac=w_ac, placement=None, strength=None,
             is_memory=bool(items))
    m.update(meta or {})
    if mod is not None:
        m["trace"], m["modulator_errors"] = mod.stats["trace"], mod.stats["errors"][:2]
    rows[group].append(m)
    clip_store[(group, unit, cname)] = frames


def mem_items(img, pos, strength):
    return [MemoryItem(anchors[img], PROBE_P[pos], strength)]


def summary_table(group, metric, order=None):
    df = pd.DataFrame(rows[group])
    g = df.groupby("condition", sort=False)
    out = pd.DataFrame({
        "recovery": g[metric].mean(), "motion_kept(mean)": g["motion_retention"].mean(),
        "motion_kept(worst unit)": g["motion_retention"].min(), "units": g.size()}).round(3)
    out["keeps_motion_everywhere"] = out["motion_kept(worst unit)"] >= MOTION_FLOOR
    return out


def plan(n_gen, sec, label):
    print(f"[{label}] planned generations: {n_gen}  (~{n_gen * sec / 60:.0f} min at ~{sec}s each; estimate, never timed)")
