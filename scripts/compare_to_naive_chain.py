"""Same metrics for every portrait chain at seed offset 0: naive chaining (run 2) vs the memory / tracked / gated variants."""
import sys
sys.path.insert(0, r"C:\Development\LTX-Vid_gen")
import cv2
import numpy as np
from PIL import Image
from skimage import data as sk

from ltx_baseline.avatar import avatar_metrics, box_mask, face_box, masked_flow
from ltx_baseline.eval_dino import dino_similarity_curve
from ltx_baseline.eval_features import anchor_similarity_curve
from ltx_baseline.memory_eval import late_mean

R = r"C:\Development\LTX-Vid_gen\results"


def crop_resize(img, w, h, vertical=0.0):
    W, H = img.size
    t = w / h
    if W / H > t:
        nw = int(round(H * t)); x0 = (W - nw) // 2; box = (x0, 0, x0 + nw, H)
    else:
        nh = int(round(W / t)); y0 = int(round((H - nh) * vertical)); box = (0, y0, W, y0 + nh)
    return img.crop(box).resize((w, h), Image.LANCZOS)


def frames(p):
    c = cv2.VideoCapture(p); out = []
    while True:
        ok, f = c.read()
        if not ok:
            break
        out.append(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
    return out


A = crop_resize(Image.fromarray(np.asarray(sk.astronaut()).astype("uint8")).convert("RGB"), 512, 320, 0.0)
box = face_box(A)
m = box_mask(320, 512, box, feather=9)
crop = lambda im: im.crop(tuple(int(round(v)) for v in box))
print("face box", [round(v) for v in box])
V = ["base", "fixed", "tracked", "gated", "gated_tracked"]
runs = {"naive chaining (start, no mask, no memory)": f"{R}/kaggle_ltxv-avatar/memory_outputs/chain_000.mp4"}
for v in V:
    runs[v] = f"{R}/kaggle_ltxv-avatar-gated/memory_outputs/gated_{V.index(v):03d}.mp4"
for name, p in runs.items():
    fr = frames(p)
    cr = [crop(f) for f in fr]
    d = dino_similarity_curve(cr, crop(A))
    h = anchor_similarity_curve(cr, crop(A))["per_frame_anchor_sim"]
    g = dino_similarity_curve(fr, A)
    am = avatar_metrics(fr, A, m, region=m)
    print(f"{name:46} frames {len(fr)} | face DINO late {late_mean(d):.3f} min {min(d):.3f} | held-out {late_mean(h):.3f} | "
          f"whole-frame DINO late {late_mean(g):.3f} | face motion {masked_flow(fr, m):.3f} | bg drift mean {am['bg_drift_mean']:.2f} end {am['bg_drift_end']:.2f}")
