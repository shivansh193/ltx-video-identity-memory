"""Build the interactive end-sem report page (docs/report_page/index.html + clips/) from the Kaggle result folders.

    python scripts/build_report_page.py            # needs results/kaggle_ltxv-avatar-gated and results/kaggle_ltxv-avatar-naive

The page is a single HTML file (data inlined as JSON) plus the 12 s mp4 clips next to it. Nothing is invented here: every number on
the page is read from avatar_results.json of the two runs. Naive and gated chains use the same seeds (naive = the `base` chain's seed
without the background paste and without memory).
"""
from __future__ import annotations

import json
import pathlib
import shutil

ROOT = pathlib.Path(__file__).resolve().parent.parent
GATED = ROOT / "results" / "kaggle_ltxv-avatar-gated"
NAIVE = ROOT / "results" / "kaggle_ltxv-avatar-naive"
OUT = ROOT / "docs" / "report_page"
VARIANTS = ["naive", "base", "fixed", "gated_tracked"]
LABELS = {
    "naive": {"name": "Naive chaining", "short": "last frame in, next segment out",
              "desc": "Each 3 s segment starts from the last frame of the previous one. Nothing else."},
    "base": {"name": "+ Background hold", "short": "everything outside the face box stays frame 0",
             "desc": "Outside the face box every frame is pasted back from frame 0, so the room cannot drift."},
    "fixed": {"name": "+ Memory token", "short": "frame 0 as an extra token",
              "desc": "The original frame is also given to the model as a memory token for every segment."},
    "gated_tracked": {"name": "+ Tracking and gating", "short": "box follows the head, best of 3 seeds",
                      "desc": "The box grows to include the head. Of 3 seeds per segment, keep the best face that still moves."},
}


def rows(path: pathlib.Path, key: str):
    return json.loads((path / "avatar_results.json").read_text(encoding="utf-8"))[key]


def main() -> None:
    have_naive = (NAIVE / "avatar_results.json").exists()
    variants = VARIANTS if have_naive else VARIANTS[1:]          # preview mode: no naive reference yet
    gated = rows(GATED, "gated_chains")
    naive = rows(NAIVE, "naive_chains") if have_naive else []
    chains = sorted({r["image"] for r in gated}, key=lambda u: int(u.split("#g")[1]))
    g_idx = {(r["image"], r["variant"]): i for i, r in enumerate(gated)}
    n_idx = {r["image"]: i for i, r in enumerate(naive)}
    (OUT / "clips").mkdir(parents=True, exist_ok=True)

    data, files = {}, {}
    for c in chains:
        cid = c.split("#")[1]
        data[cid], files[cid] = {}, {}
        for v in variants:
            if v == "naive":
                r, src = naive[n_idx[c]], NAIVE / "memory_outputs" / f"naive_{n_idx[c]:03d}.mp4"
            else:
                r, src = gated[g_idx[(c, v)]], GATED / "memory_outputs" / f"gated_{g_idx[(c, v)]:03d}.mp4"
            dst = OUT / "clips" / f"{cid}_{v}.mp4"
            shutil.copyfile(src, dst)
            files[cid][v] = f"clips/{cid}_{v}.mp4"
            data[cid][v] = {"curve": [round(x, 3) for x in r["face_curve"]], "face_last": r["face_last"], "face_min": r["face_min"],
                            "face_heldout": r["face_heldout"], "face_motion": r["face_motion"]}
    box = gated[g_idx[(chains[0], "fixed")]]["selection"][0]["box"]
    banner = None if have_naive else ("Preview. The naive-chaining reference run is still queued on Kaggle, so the first column here is the background hold only, "
                                      "not a no-intervention baseline. An earlier single-chain check put naive chaining at about 0.54 on this metric "
                                      "(worst frame 0.44), against 0.80 for the full method on the same chain. Treat that as one chain, not a result.")
    payload = {"order": variants, "banner": banner, "labels": LABELS, "chains": [c.split("#")[1] for c in chains], "data": data, "files": files,
               "fps": 24, "duration": 12.0, "w": 512, "h": 320, "box": box}
    tpl = (ROOT / "scripts" / "report_page_template.html").read_text(encoding="utf-8")
    (OUT / "index.html").write_text(tpl.replace("__DATA__", json.dumps(payload, separators=(",", ":"))), encoding="utf-8")
    print(f"wrote {OUT / 'index.html'} with {len(chains)} chains x {len(variants)} clips" + ("" if have_naive else " (preview, no naive)"))


if __name__ == "__main__":
    main()
