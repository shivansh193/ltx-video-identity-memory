"""Build the blind A/B rating form (docs/rating_form/) from the pulled Kaggle clips.

    python scripts/build_rating_form.py

Pairs (per chain): the full method vs naive chaining, and the full method vs the memory-token-only chain. A/B order and the pair order are
shuffled with a fixed seed; clip files get neutral names so the page does not reveal which method is which. The key that unmasks the
answers is written to results/human_rating_endsem_KEY.json (not published with the page).
"""
from __future__ import annotations

import json
import pathlib
import random
import shutil

import cv2

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "docs" / "report_page" / "clips"
OUT = ROOT / "docs" / "rating_form"
KEY = ROOT / "results" / "human_rating_endsem_KEY.json"
CHAINS = ["g0", "g100", "g200"]
PAIRS = [("gated_tracked", "naive"), ("gated_tracked", "fixed")]      # (ours, comparison)


def main() -> None:
    rng = random.Random(20261128)
    (OUT / "clips").mkdir(parents=True, exist_ok=True)
    for f in (OUT / "clips").glob("*.mp4"):
        f.unlink()
    items = [(c, a, b) for c in CHAINS for a, b in PAIRS]
    rng.shuffle(items)
    pairs, key = [], []
    for n, (c, ours, other) in enumerate(items, 1):
        slots = [ours, other]
        rng.shuffle(slots)
        for tag, variant in zip("ab", slots):
            shutil.copyfile(SRC / f"{c}_{variant}.mp4", OUT / "clips" / f"p{n}_{tag}.mp4")
        pairs.append({"id": n, "a": f"clips/p{n}_a.mp4", "b": f"clips/p{n}_b.mp4"})
        key.append({"pair": n, "chain": c, "A": slots[0], "B": slots[1], "ours": ours, "comparison": other})
    cap = cv2.VideoCapture(str(SRC / "g0_naive.mp4"))
    ok, frame = cap.read()
    assert ok, "could not read the reference frame"
    cv2.imwrite(str(OUT / "ref.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    tpl = (ROOT / "scripts" / "rating_form_template.html").read_text(encoding="utf-8")
    html = tpl.replace("__N__", str(len(pairs))).replace("__DATA__", json.dumps({"pairs": pairs}, separators=(",", ":")).replace("<", "\\u003c"))
    (OUT / "index.html").write_text(html, encoding="utf-8")
    KEY.write_text(json.dumps({"seed": 20261128, "pairs": key}, indent=1), encoding="utf-8")
    print(f"wrote {OUT / 'index.html'} with {len(pairs)} pairs; key -> {KEY}")


if __name__ == "__main__":
    main()
