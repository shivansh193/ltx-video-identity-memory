"""Re-score every finished chain clip with a face-recognition model (FaceNet, VGGFace2) instead of DINOv2 / ResNet18.

    python scripts/rescore_with_facenet.py            # -> results/rescore_facenet.json and a printed table

Needs no generation: it decodes the pulled mp4 clips, crops the reference face box (the same box the notebooks used) and compares each frame's crop with
the crop of the reference image. Late = mean over the last 25% of frames, worst = minimum. Also prints what two DIFFERENT people score against each
other, so the scale of the numbers can be read.
"""
from __future__ import annotations

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
from PIL import Image

from ltx_baseline.avatar import face_box
from ltx_baseline.eval_face import fr_similarity_curve, load_facenet

ROOT = pathlib.Path(__file__).resolve().parent.parent
RES = ROOT / "results"
W, H = 512, 320


def crop_resize(img, w, h, vertical=0.5):
    iw, ih = img.size
    target = w / h
    if iw / ih > target:
        nw = int(round(ih * target)); x0 = (iw - nw) // 2; box = (x0, 0, x0 + nw, ih)
    else:
        nh = int(round(iw / target)); y0 = int(round((ih - nh) * vertical)); box = (0, y0, iw, y0 + nh)
    return img.crop(box).resize((w, h), Image.LANCZOS)


def anchors():
    from skimage import data as sk
    out = {"portrait": crop_resize(Image.fromarray(np.asarray(sk.astronaut()).astype("uint8")).convert("RGB"), W, H, 0.0)}
    out["cockrell"] = crop_resize(Image.open(ROOT / "assets" / "identities" / "cockrell.jpg").convert("RGB"), W, H, 0.0)
    out["jemison"] = crop_resize(Image.open(ROOT / "assets" / "identities" / "jemison.jpg").convert("RGB"), W, H, 0.12)
    return out


def frames(path):
    cap, out = cv2.VideoCapture(str(path)), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
    return out


def clip_list():
    """(identity, chain id, variant, mp4 path) for every chain clip we have."""
    items = []
    g = json.loads((RES / "kaggle_ltxv-avatar-gated" / "avatar_results.json").read_text(encoding="utf-8"))["gated_chains"]
    for i, r in enumerate(g):
        items.append(("portrait", r["image"], r["variant"], RES / "kaggle_ltxv-avatar-gated" / "memory_outputs" / f"gated_{i:03d}.mp4"))
    n = json.loads((RES / "kaggle_ltxv-avatar-naive" / "avatar_results.json").read_text(encoding="utf-8"))["naive_chains"]
    for i, r in enumerate(n):
        items.append(("portrait", r["image"], "naive", RES / "kaggle_ltxv-avatar-naive" / "memory_outputs" / f"naive_{i:03d}.mp4"))
    d = json.loads((RES / "kaggle_ltxv-avatar-idents" / "avatar_results.json").read_text(encoding="utf-8"))["identity_chains"]
    for i, r in enumerate(d):
        items.append((r["img"], r["image"], r["variant"], RES / "kaggle_ltxv-avatar-idents" / "memory_outputs" / f"ident_{i:03d}.mp4"))
    return items


def main():
    embed = load_facenet()
    if embed is None:
        raise SystemExit("facenet-pytorch (and its weights) are required: pip install --no-deps facenet-pytorch")
    A = anchors()
    boxes = {k: face_box(v) for k, v in A.items()}
    print("face boxes:", {k: [round(x) for x in b] for k, b in boxes.items()})
    ref = {k: A[k].crop(tuple(int(round(x)) for x in boxes[k])) for k in A}
    # scale: what different people score against each other (reference crops)
    names = list(ref)
    cross = {f"{a}|{b}": fr_similarity_curve(embed, [ref[a]], ref[b])[0] for i, a in enumerate(names) for b in names[i + 1:]}
    rows = []
    for ident, chain, variant, path in clip_list():
        fr = frames(path)
        box = tuple(int(round(x)) for x in boxes[ident])
        crops = [f.crop(box) for f in fr]
        sims = fr_similarity_curve(embed, crops, ref[ident])
        q = max(1, len(sims) // 4)
        rows.append({"identity": ident, "chain": chain, "variant": variant, "fr_late": float(np.mean(sims[-q:])), "fr_min": float(min(sims)), "n": len(sims)})
        print(f"{ident:9s} {chain:14s} {variant:14s} FR late {rows[-1]['fr_late']:.3f} worst {rows[-1]['fr_min']:.3f}")
    out = {"model": "facenet InceptionResnetV1 / vggface2", "cross_identity_reference_similarity": cross, "rows": rows}
    (RES / "rescore_facenet.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("\ndifferent-person similarity of the reference crops:", {k: round(v, 3) for k, v in cross.items()})
    print("\nmean over chains (FR late / worst):")
    for ident in names:
        for v in ("naive", "base", "fixed", "tracked", "gated", "gated_tracked"):
            rs = [r for r in rows if r["identity"] == ident and r["variant"] == v]
            if rs:
                print(f"  {ident:9s} {v:14s} {np.mean([r['fr_late'] for r in rs]):.3f} / {np.mean([r['fr_min'] for r in rs]):.3f}  (n={len(rs)})")


if __name__ == "__main__":
    main()
