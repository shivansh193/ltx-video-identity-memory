"""Generate the figures and the number macros for the IEEE report (report/endsem.tex) from the Kaggle result folders.

    python scripts/make_report_assets.py

Reads  results/kaggle_ltxv-avatar-gated/ (base, fixed, gated_tracked chains) and results/kaggle_ltxv-avatar-naive/ (naive chains).
Writes report/figures/*.pdf and report/generated/{numbers,table_main,table_chains}.tex. No number in the paper's results section is typed by hand:
the prose uses the macros defined here, so the text cannot disagree with the data.
"""
from __future__ import annotations

import json
import pathlib

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
GATED, NAIVE = ROOT / "results" / "kaggle_ltxv-avatar-gated", ROOT / "results" / "kaggle_ltxv-avatar-naive"
FIG, GEN = ROOT / "report" / "figures", ROOT / "report" / "generated"
V = ["naive", "base", "fixed", "gated_tracked"]
NAME = {"naive": "Naive chaining", "base": "+ background hold", "fixed": "+ memory token", "gated_tracked": "+ tracking, best-of-3"}
SHORT = {"naive": "Naive", "base": "Hold", "fixed": "Memory", "gated_tracked": "Full"}
MACRO = {"naive": "Naive", "base": "Hold", "fixed": "Mem", "gated_tracked": "Full"}
STYLE = {"naive": ("#b3382a", "-"), "base": ("#6b7a8f", "--"), "fixed": ("#3d55c4", "-."), "gated_tracked": ("#0b7f72", "-")}
FPS = 24
plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "legend.fontsize": 6, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "font.family": "serif"})


def load():
    g = json.loads((GATED / "avatar_results.json").read_text(encoding="utf-8"))["gated_chains"]
    n = json.loads((NAIVE / "avatar_results.json").read_text(encoding="utf-8"))["naive_chains"] if (NAIVE / "avatar_results.json").exists() else []
    chains = sorted({r["image"] for r in g}, key=lambda u: int(u.split("#g")[1]))
    rows = {(r["image"], r["variant"]): r for r in g}
    rows.update({(r["image"], "naive"): r for r in n})
    vid = {(r["image"], r["variant"]): GATED / "memory_outputs" / f"gated_{i:03d}.mp4" for i, r in enumerate(g)}
    vid.update({(r["image"], "naive"): NAIVE / "memory_outputs" / f"naive_{i:03d}.mp4" for i, r in enumerate(n)})
    return chains, rows, vid, g


def frames(path):
    cap, out = cv2.VideoCapture(str(path)), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    return out


def fig_identity(chains, rows):
    fig, ax = plt.subplots(figsize=(3.45, 2.25))
    t = np.arange(len(rows[(chains[0], V[0])]["face_curve"])) / FPS
    for v in V:
        c = np.array([rows[(u, v)]["face_curve"] for u in chains])
        col, ls = STYLE[v]
        ax.fill_between(t, c.min(0), c.max(0), color=col, alpha=0.13, lw=0)
        ax.plot(t, c.mean(0), color=col, ls=ls, lw=1.2, label=NAME[v])
    for s in (3, 6, 9):
        ax.axvline(s, color="0.6", lw=0.5, ls=":")
    ax.set_xlabel("time (s); dotted lines are hand-offs"); ax.set_ylabel("face-crop DINOv2 identity")
    ax.set_xlim(0, 12); ax.legend(loc="lower left", frameon=False, ncol=1)
    fig.tight_layout(pad=0.3); fig.savefig(FIG / "fig_identity.pdf"); fig.savefig(FIG / "fig_identity.png", dpi=300); plt.close(fig)


def fig_ladder(chains, rows):
    keys = [("face_last", "late identity"), ("face_min", "worst frame"), ("face_heldout", "held-out (ResNet18)")]
    fig, ax = plt.subplots(figsize=(3.45, 2.1))
    w = 0.2
    for j, v in enumerate(V):
        col, _ = STYLE[v]
        m = [np.mean([rows[(u, v)][k] for u in chains]) for k, _ in keys]
        x = np.arange(len(keys)) + (j - (len(V) - 1) / 2) * w
        ax.bar(x, m, w * 0.92, color=col, label=SHORT[v] if False else NAME[v])
        for i, (k, _) in enumerate(keys):
            ax.scatter([x[i]] * len(chains), [rows[(u, v)][k] for u in chains], s=4, color="k", zorder=3, lw=0)
    ax.set_xticks(range(len(keys))); ax.set_xticklabels([k[1] for k in keys])
    ax.set_ylim(0.3, 1.0); ax.set_ylabel("identity to frame 0"); ax.legend(frameon=False, ncol=2, loc="upper left", columnspacing=0.8, handlelength=1)
    fig.tight_layout(pad=0.3); fig.savefig(FIG / "fig_ladder.pdf"); fig.savefig(FIG / "fig_ladder.png", dpi=300); plt.close(fig)


def fig_filmstrip(chains, rows, vid, g):
    u = chains[0]
    box = [int(round(x)) for x in next(r for r in g if r["image"] == u and r["variant"] == "fixed")["selection"][0]["box"]]
    x0, y0, x1, y1 = max(box[0], 0), max(box[1], 0), min(box[2], 512), min(box[3], 320)
    times = [0.0, 3.0, 6.0, 9.0, 11.95]
    fig, axes = plt.subplots(len(V), len(times), figsize=(7.0, 1.2 * len(V)))
    for i, v in enumerate(V):
        fr = frames(vid[(u, v)])
        for j, t in enumerate(times):
            f = fr[min(int(round(t * FPS)), len(fr) - 1)]
            axes[i, j].imshow(f[y0:y1, x0:x1]); axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
            for s in axes[i, j].spines.values():
                s.set_visible(False)
            if i == 0:
                axes[i, j].set_title(f"{t:.0f} s" if j < len(times) - 1 else "12 s", fontsize=7)
            if j == 0:
                axes[i, j].set_ylabel(NAME[v], fontsize=6.5, rotation=90, labelpad=3)
    fig.tight_layout(pad=0.2, h_pad=0.15, w_pad=0.15); fig.savefig(FIG / "fig_filmstrip.pdf", dpi=200); fig.savefig(FIG / "fig_filmstrip.png", dpi=250); plt.close(fig)


def write_tex(chains, rows):
    def m(v, k):
        return float(np.mean([rows[(u, v)][k] for u in chains]))
    lines = ["% generated by scripts/make_report_assets.py -- do not edit"]
    for v in V:
        for k, n in [("face_last", "Late"), ("face_min", "Worst"), ("face_heldout", "Held"), ("face_motion", "Motion"), ("bg_drift_end", "Bg")]:
            val = f"{m(v, k):.1f}" if n == "Bg" else f"{m(v, k):.2f}"
            lines.append("\\newcommand{\\" + MACRO[v] + n + "}{" + val + "}")
    have = "naive" in V
    d = lambda a, b, k: m(b, k) - m(a, k)
    PEND = "[naive run pending]"
    def nc(name, val):
        return "\\newcommand{\\" + name + "}{" + str(val) + "}"
    for k, n in [("face_last", "Late"), ("face_min", "Worst"), ("face_heldout", "Held")]:
        lines.append(nc("DeltaHold" + n, f"{d('naive', 'base', k):+.2f}" if have else PEND))
        lines.append(nc("DeltaMem" + n, f"{d('base', 'fixed', k):+.2f}"))
        lines.append(nc("DeltaFull" + n, f"{d('fixed', 'gated_tracked', k):+.2f}"))
        lines.append(nc("DeltaTotal" + n, f"{d('naive', 'gated_tracked', k):+.2f}" if have else PEND))
    if have:
        lines.append(nc("MotionRatioFull", f"{m('gated_tracked', 'face_motion') / m('naive', 'face_motion'):.2f}"))
        lines.append(nc("MotionRatioMem", f"{m('fixed', 'face_motion') / m('naive', 'face_motion'):.2f}"))
        lines.append(nc("NaiveBgStart", f"{np.mean([rows[(u, 'naive')]['bg_drift_mean'] for u in chains]):.1f}"))
    else:
        lines += [nc(n, PEND) for n in ("MotionRatioFull", "MotionRatioMem", "NaiveBgStart", "NaiveLate", "NaiveWorst", "NaiveHeld", "NaiveMotion", "NaiveBg")]
    (GEN / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # main table: mean over the 3 chains
    t = ["\\begin{tabular}{@{}lccccc@{}}", "\\toprule", "Method & Late & Worst & Held-out & Motion & BG drift \\\\", "\\midrule"]
    for v in V:
        t.append(f"{NAME[v]} & {m(v, 'face_last'):.2f} & {m(v, 'face_min'):.2f} & {m(v, 'face_heldout'):.2f} & {m(v, 'face_motion'):.3f} & {m(v, 'bg_drift_end'):.1f} \\\\")
    t += ["\\bottomrule", "\\end{tabular}"]
    (GEN / "table_main.tex").write_text("\n".join(t) + "\n", encoding="utf-8")

    # per-chain table: late identity and worst frame
    c = ["\\begin{tabular}{@{}l" + "cc" * len(chains) + "@{}}", "\\toprule",
         "Method & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{Chain {i + 1}}}" for i in range(len(chains))) + " \\\\",
         " & " + " & ".join("late & worst" for _ in chains) + " \\\\", "\\midrule"]
    for v in V:
        c.append(NAME[v] + " & " + " & ".join(f"{rows[(u, v)]['face_last']:.2f} & {rows[(u, v)]['face_min']:.2f}" for u in chains) + " \\\\")
    c += ["\\bottomrule", "\\end{tabular}"]
    (GEN / "table_chains.tex").write_text("\n".join(c) + "\n", encoding="utf-8")


IDENT = ROOT / "results" / "kaggle_ltxv-avatar-idents"
ID_SHORT = {"cockrell": "Ck", "jemison": "Jm"}
ID_TITLE = {"cockrell": "Identity 2", "jemison": "Identity 3"}


def write_identities():
    """Table, number macros and a filmstrip for the two replication identities (results/kaggle_ltxv-avatar-idents)."""
    path = IDENT / "avatar_results.json"
    if not path.exists():
        for n in ("table_ident.tex", "ident_numbers.tex"):
            (GEN / n).write_text("% no identity run yet\n", encoding="utf-8")
        return
    rows = json.loads(path.read_text(encoding="utf-8"))["identity_chains"]
    names = list(dict.fromkeys(r["img"] for r in rows))

    def m(nm, v, k):
        return float(np.mean([r[k] for r in rows if r["img"] == nm and r["variant"] == v]))

    def nc(name, val):
        return "\\newcommand{\\" + name + "}{" + str(val) + "}"

    lines = ["% generated by scripts/make_report_assets.py -- do not edit"]
    for nm in names:
        s = ID_SHORT.get(nm, nm[:2].title())
        for v in V:
            for k, n in [("face_last", "Late"), ("face_min", "Worst"), ("face_heldout", "Held"), ("face_motion", "Motion")]:
                lines.append(nc(f"{s}{MACRO[v]}{n}", f"{m(nm, v, k):.2f}"))
        for a, b, tag in (("naive", "fixed", "Mem"), ("naive", "gated_tracked", "Full")):
            lines.append(nc(f"{s}Delta{tag}Late", f"{m(nm, b, 'face_last') - m(nm, a, 'face_last'):+.2f}"))
            lines.append(nc(f"{s}Delta{tag}Held", f"{m(nm, b, 'face_heldout') - m(nm, a, 'face_heldout'):+.2f}"))
            lines.append(nc(f"{s}Ratio{tag}", f"{m(nm, b, 'face_motion') / m(nm, a, 'face_motion'):.2f}"))
    (GEN / "ident_numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    t = ["\\begin{tabular}{@{}llccccc@{}}", "\\toprule", "Identity & Method & Late & Worst & Held-out & Motion & BG drift \\\\", "\\midrule"]
    for i, nm in enumerate(names):
        for j, v in enumerate(V):
            lead = ID_TITLE.get(nm, nm) if j == 0 else ""
            t.append(f"{lead} & {NAME[v]} & {m(nm, v, 'face_last'):.2f} & {m(nm, v, 'face_min'):.2f} & {m(nm, v, 'face_heldout'):.2f} & "
                     f"{m(nm, v, 'face_motion'):.3f} & {m(nm, v, 'bg_drift_end'):.1f} \\\\")
        if i < len(names) - 1:
            t.append("\\midrule")
    t += ["\\bottomrule", "\\end{tabular}"]
    (GEN / "table_ident.tex").write_text("\n".join(t) + "\n", encoding="utf-8")

    # filmstrip: naive against the full method, first chain of each identity
    times = [0.0, 3.0, 6.0, 9.0, 11.95]
    fig, axes = plt.subplots(2 * len(names), len(times), figsize=(7.0, 1.15 * 2 * len(names)))
    A_box = {"cockrell": (0, 0, 512, 320), "jemison": (0, 0, 512, 320)}
    for i, nm in enumerate(names):
        for k, v in enumerate(("naive", "gated_tracked")):
            idx = next(n for n, r in enumerate(rows) if r["img"] == nm and r["variant"] == v and r["image"].endswith("#g0"))
            fr = frames(IDENT / "memory_outputs" / f"ident_{idx:03d}.mp4")
            box = next((r["selection"][0]["box"] for r in rows if r["img"] == nm and r["variant"] == "fixed" and r["image"].endswith("#g0")), A_box[nm])
            x0, y0, x1, y1 = max(int(box[0]), 0), max(int(box[1]), 0), min(int(box[2]), 512), min(int(box[3]), 320)
            for j, t_ in enumerate(times):
                ax = axes[2 * i + k, j]
                ax.imshow(fr[min(int(round(t_ * FPS)), len(fr) - 1)][y0:y1, x0:x1]); ax.set_xticks([]); ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(False)
                if i == 0 and k == 0:
                    ax.set_title(f"{t_:.0f} s" if j < len(times) - 1 else "12 s", fontsize=7)
                if j == 0:
                    ax.set_ylabel(f"{ID_TITLE.get(nm, nm)}\n{'naive' if v == 'naive' else 'full'}", fontsize=6.5, rotation=90, labelpad=3)
    fig.tight_layout(pad=0.2, h_pad=0.15, w_pad=0.15)
    fig.savefig(FIG / "fig_ident_strip.pdf", dpi=200); fig.savefig(FIG / "fig_ident_strip.png", dpi=250); plt.close(fig)


def write_fr():
    """Table and macros from results/rescore_facenet.json (face-recognition re-score of every finished chain clip)."""
    path = ROOT / "results" / "rescore_facenet.json"
    if not path.exists():
        (GEN / "table_fr.tex").write_text("% no re-score yet\n", encoding="utf-8")
        (GEN / "fr_numbers.tex").write_text("% no re-score yet\n", encoding="utf-8")
        return
    d = json.loads(path.read_text(encoding="utf-8"))
    rows = d["rows"]
    idents = [("portrait", "Identity 1", "Pt"), ("cockrell", "Identity 2", "Ck"), ("jemison", "Identity 3", "Jm")]

    def m(ident, v, k):
        return float(np.mean([r[k] for r in rows if r["identity"] == ident and r["variant"] == v]))

    lines = ["% generated by scripts/make_report_assets.py -- do not edit"]
    t = ["\\begin{tabular}{@{}llcccc@{}}", "\\toprule", "Identity & Method & FR late & FR worst & DINOv2 late & DINOv2 worst \\\\", "\\midrule"]
    dino = {}
    gated = json.loads((GATED / "avatar_results.json").read_text(encoding="utf-8"))["gated_chains"]
    naive = json.loads((NAIVE / "avatar_results.json").read_text(encoding="utf-8"))["naive_chains"] if (NAIVE / "avatar_results.json").exists() else []
    ids = json.loads((IDENT / "avatar_results.json").read_text(encoding="utf-8"))["identity_chains"] if (IDENT / "avatar_results.json").exists() else []
    for r in gated + naive:
        dino.setdefault(("portrait", r["variant"]), []).append((r["face_last"], r["face_min"]))
    for r in ids:
        dino.setdefault((r["img"], r["variant"]), []).append((r["face_last"], r["face_min"]))
    for i, (ident, title, s) in enumerate(idents):
        for j, v in enumerate(V):
            if not any(r["identity"] == ident and r["variant"] == v for r in rows):
                continue
            dl = np.mean([a for a, _ in dino[(ident, v)]]); dw = np.mean([b for _, b in dino[(ident, v)]])
            t.append(f"{title if j == 0 else ''} & {NAME[v]} & {m(ident, v, 'fr_late'):.2f} & {m(ident, v, 'fr_min'):.2f} & {dl:.2f} & {dw:.2f} \\\\")
            lines.append("\\newcommand{\\" + f"{s}Fr{MACRO[v]}Late" + "}{" + f"{m(ident, v, 'fr_late'):.2f}" + "}")
        lines.append("\\newcommand{\\" + f"{s}FrDeltaMem" + "}{" + f"{m(ident, 'fixed', 'fr_late') - m(ident, 'naive', 'fr_late'):+.2f}" + "}")
        lines.append("\\newcommand{\\" + f"{s}FrDeltaFull" + "}{" + f"{m(ident, 'gated_tracked', 'fr_late') - m(ident, 'naive', 'fr_late'):+.2f}" + "}")
        lines.append("\\newcommand{\\" + f"{s}FrDeltaHold" + "}{" + f"{m(ident, 'base', 'fr_late') - m(ident, 'naive', 'fr_late'):+.2f}" + "}")
        if i < len(idents) - 1:
            t.append("\\midrule")
    t += ["\\bottomrule", "\\end{tabular}"]
    cross = list(d["cross_identity_reference_similarity"].values())
    lines.append("\\newcommand{\\FrCrossLow}{" + f"{min(cross):.2f}" + "}")
    lines.append("\\newcommand{\\FrCrossHigh}{" + f"{max(cross):.2f}" + "}")
    (GEN / "table_fr.tex").write_text("\n".join(t) + "\n", encoding="utf-8")
    (GEN / "fr_numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


ADAPT = ROOT / "results" / "kaggle_ltxv-avatar-adapt-long"
ADAPTFR = ROOT / "results" / "kaggle_ltxv-avatar-adaptfr"
AD_NAME = {"naive": "Naive chaining", "restart": "Restart every segment", "fixed": "Memory, always on", "adaptive": "Memory, adaptive",
           "adaptive_fr": "Memory, adaptive (FaceNet)"}
AD_TITLE = {"portrait": "Identity 1", "cockrell": "Identity 2", "jemison": "Identity 3"}
AD_SHORT = {"portrait": "Pt", "cockrell": "Ck", "jemison": "Jm"}
AD_MAC = {"naive": "Naive", "restart": "Restart", "fixed": "Fixed", "adaptive": "Adapt", "adaptive_fr": "AdaptFr"}


def write_adapt():
    """Tables, macros and a figure for the adaptive-memory / restart / long-chain run (results/kaggle_ltxv-avatar-adapt-long)."""
    path = ADAPT / "avatar_results.json"
    if not path.exists():
        for n in ("table_adapt.tex", "table_long.tex", "adapt_numbers.tex"):
            (GEN / n).write_text("% no adaptive run yet\n", encoding="utf-8")
        return
    res = json.loads(path.read_text(encoding="utf-8"))
    ad, lg = res.get("adapt_chains", []), res.get("long_chains", [])

    def nc(name, val):
        return "\\newcommand{\\" + name + "}{" + str(val) + "}"

    def mean(rows, ident, v, k):
        vals = [r[k] for r in rows if r["img"] == ident and r["variant"] == v and r.get(k) is not None]
        return float(np.mean(vals)) if vals else float("nan")

    has_fr = any(r.get("fr_last") is not None for r in ad)
    idents = [i for i in AD_TITLE if any(r["img"] == i for r in ad)]
    lines = ["% generated by scripts/make_report_assets.py -- do not edit"]
    cols = "Identity & Method & Late & Worst & " + ("FR late & " if has_fr else "") + "Motion & Seam jump \\\\"
    t = ["\\begin{tabular}{@{}ll" + "c" * (5 + int(has_fr)) + "@{}}", "\\toprule", cols, "\\midrule"]
    for i, ident in enumerate(idents):
        for j, v in enumerate(["naive", "restart", "fixed", "adaptive"]):
            fr = f" {mean(ad, ident, v, 'fr_last'):.2f} &" if has_fr else ""
            t.append(f"{AD_TITLE[ident] if j == 0 else ''} & {AD_NAME[v]} & {mean(ad, ident, v, 'face_last'):.2f} & {mean(ad, ident, v, 'face_min'):.2f} &{fr} "
                     f"{mean(ad, ident, v, 'face_motion'):.3f} & {mean(ad, ident, v, 'jump_ratio'):.1f} \\\\")
            s = AD_SHORT[ident] + AD_MAC[v]
            lines += [nc(s + "Late", f"{mean(ad, ident, v, 'face_last'):.2f}"), nc(s + "Worst", f"{mean(ad, ident, v, 'face_min'):.2f}"),
                      nc(s + "Motion", f"{mean(ad, ident, v, 'face_motion'):.3f}"), nc(s + "Jump", f"{mean(ad, ident, v, 'jump_ratio'):.1f}")]
            if has_fr:
                lines.append(nc(s + "Fr", f"{mean(ad, ident, v, 'fr_last'):.2f}"))
        strengths = [g["strength"] for r in ad if r["img"] == ident and r["variant"] == "adaptive" for g in r["strengths"]]
        used = [x for x in strengths if x > 0]
        lines += [nc(AD_SHORT[ident] + "AdMeanStrength", f"{np.mean(strengths):.2f}" if strengths else "0"),
                  nc(AD_SHORT[ident] + "AdTokenShare", f"{100 * len(used) / max(len(strengths), 1):.0f}")]
        if i < len(idents) - 1:
            t.append("\\midrule")
    t += ["\\bottomrule", "\\end{tabular}"]
    (GEN / "table_adapt.tex").write_text("\n".join(t) + "\n", encoding="utf-8")

    lids = [i for i in AD_TITLE if any(r["img"] == i for r in lg)]
    cols = "Identity & Method & Late & Worst & " + ("FR late & " if has_fr else "") + "Motion \\\\"
    t = ["\\begin{tabular}{@{}ll" + "c" * (4 + int(has_fr)) + "@{}}", "\\toprule", cols, "\\midrule"]
    for i, ident in enumerate(lids):
        for j, v in enumerate(["naive", "fixed", "adaptive"]):
            fr = f" {mean(lg, ident, v, 'fr_last'):.2f} &" if has_fr else ""
            t.append(f"{AD_TITLE[ident] if j == 0 else ''} & {AD_NAME[v]} & {mean(lg, ident, v, 'face_last'):.2f} & {mean(lg, ident, v, 'face_min'):.2f} &{fr} "
                     f"{mean(lg, ident, v, 'face_motion'):.3f} \\\\")
            s = AD_SHORT[ident] + "Long" + AD_MAC[v]
            lines += [nc(s + "Late", f"{mean(lg, ident, v, 'face_last'):.2f}"), nc(s + "Worst", f"{mean(lg, ident, v, 'face_min'):.2f}")]
            if has_fr:
                lines.append(nc(s + "Fr", f"{mean(lg, ident, v, 'fr_last'):.2f}"))
        if i < len(lids) - 1:
            t.append("\\midrule")
    t += ["\\bottomrule", "\\end{tabular}"]
    (GEN / "table_long.tex").write_text("\n".join(t) + "\n", encoding="utf-8")
    (GEN / "adapt_numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    if lg:
        fig, axes = plt.subplots(1, len(lids), figsize=(7.0, 2.2), squeeze=False, sharey=True)
        sty = {"naive": STYLE["naive"], "fixed": STYLE["fixed"], "adaptive": STYLE["gated_tracked"]}
        for k, ident in enumerate(lids):
            for r in (x for x in lg if x["img"] == ident):
                col, ls = sty[r["variant"]]
                axes[0, k].plot(np.arange(len(r["face_curve"])) / FPS, r["face_curve"], color=col, ls=ls, lw=1.1, label=AD_NAME[r["variant"]])
            for s_ in range(3, 24, 3):
                axes[0, k].axvline(s_, color="0.8", lw=0.4, ls=":")
            axes[0, k].set_title(AD_TITLE[ident], fontsize=7); axes[0, k].set_xlabel("time (s)")
        axes[0, 0].set_ylabel("face-crop DINOv2 identity"); axes[0, 0].legend(frameon=False, fontsize=5.5, loc="lower left")
        fig.tight_layout(pad=0.3); fig.savefig(FIG / "fig_long.pdf"); fig.savefig(FIG / "fig_long.png", dpi=300); plt.close(fig)


def write_adaptfr():
    """Table and macros for the FaceNet-driven adaptive-memory run (results/kaggle_ltxv-avatar-adaptfr)."""
    path = ADAPTFR / "avatar_results.json"
    if not path.exists():
        for n in ("table_adaptfr.tex", "adaptfr_numbers.tex"):
            (GEN / n).write_text("% no FaceNet-driven run yet\n", encoding="utf-8")
        return
    rows = json.loads(path.read_text(encoding="utf-8")).get("adaptfr_chains", [])

    def nc(name, val):
        return "\\newcommand{\\" + name + "}{" + str(val) + "}"

    def mean(ident, v, k):
        vals = [r[k] for r in rows if r["img"] == ident and r["variant"] == v and r.get(k) is not None]
        return float(np.mean(vals)) if vals else float("nan")

    def share(ident, v):
        st = [g["strength"] for r in rows if r["img"] == ident and r["variant"] == v for g in r["strengths"]]
        return 100 * sum(1 for x in st if x > 0) / max(len(st), 1), (float(np.mean(st)) if st else 0.0)

    idents = [i for i in AD_TITLE if any(r["img"] == i for r in rows)]
    variants = ["fixed", "adaptive", "adaptive_fr"]
    lines = ["% generated by scripts/make_report_assets.py -- do not edit"]
    t = ["\\begin{tabular}{@{}llccccc@{}}", "\\toprule", "Identity & Method & FR late & DINOv2 late & Motion & Token used (\\%) & Mean strength \\\\", "\\midrule"]
    for i, ident in enumerate(idents):
        for j, v in enumerate(variants):
            sh, ms = share(ident, v)
            t.append(f"{AD_TITLE[ident] if j == 0 else ''} & {AD_NAME[v]} & {mean(ident, v, 'fr_last'):.2f} & {mean(ident, v, 'face_last'):.2f} & "
                     f"{mean(ident, v, 'face_motion'):.3f} & {sh:.0f} & {ms:.2f} \\\\")
            m = AD_SHORT[ident] + "Afr" + AD_MAC[v]
            lines += [nc(m + "Fr", f"{mean(ident, v, 'fr_last'):.2f}"), nc(m + "Dino", f"{mean(ident, v, 'face_last'):.2f}"),
                      nc(m + "Motion", f"{mean(ident, v, 'face_motion'):.3f}"), nc(m + "Share", f"{sh:.0f}"), nc(m + "Strength", f"{ms:.2f}")]
        if i < len(idents) - 1:
            t.append("\\midrule")
    t += ["\\bottomrule", "\\end{tabular}"]
    (GEN / "table_adaptfr.tex").write_text("\n".join(t) + "\n", encoding="utf-8")
    (GEN / "adaptfr_numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    FIG.mkdir(parents=True, exist_ok=True); GEN.mkdir(parents=True, exist_ok=True)
    chains, rows, vid, g = load()
    if not any(k[1] == "naive" for k in rows):
        V.remove("naive"); print("NOTE: no naive run found; building without the naive reference")
    fig_identity(chains, rows); fig_ladder(chains, rows); fig_filmstrip(chains, rows, vid, g); write_tex(chains, rows)
    write_identities()
    write_fr()
    write_adapt()
    write_adaptfr()
    print("wrote", sorted(p.name for p in FIG.iterdir()), sorted(p.name for p in GEN.iterdir()))


if __name__ == "__main__":
    main()
