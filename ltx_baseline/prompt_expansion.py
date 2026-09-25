"""Deterministic, rule-based prompt expansion -- the "prompt efficiency" improvement pitch.

Run 2 found prompt length is ~free at inference (5 vs 82 words moved generation time by
~5%, noise-level) but never tested whether an *automatically* expanded prompt recovers the
quality a hand-written long prompt gets. This module is the cheapest possible version of
that intervention: no model, no download, no GPU -- template assembly, seeded off the input
text so it's reproducible. Swap in a small LM later; this is the baseline the LM has to beat.
"""
from __future__ import annotations

import hashlib
import random

# Each category mirrors a clause in the hand-written "long" prompt used in Experiment 1
# (see notebooks/ltxv_2b_distilled_baseline.ipynb PROMPTS["long"]): lighting, motion,
# camera, then a fixed technical/style suffix.
_LIGHTING = [
    "soft golden-hour light with long warm shadows",
    "overcast diffuse daylight, even and shadowless",
    "bright midday sun with crisp highlights",
    "cool blue dusk light with a faint haze",
    "warm interior light spilling from off-frame",
]

_MOTION = [
    "a light breeze moving through the scene in slow rippling waves",
    "gentle ambient motion, nothing hurried, drifting at its own pace",
    "steady continuous motion, sustained and even",
    "quick bursts of motion punctuated by brief stillness",
    "slow drifting motion, almost imperceptible frame to frame",
]

_CAMERA = [
    "a slow smooth dolly-in with a subtle handheld float",
    "a static locked-off frame, no camera movement",
    "a slow lateral tracking shot following the subject",
    "a gentle push-in with a shallow rack focus",
    "a slight low-angle tilt, unhurried",
]

_STYLE_SUFFIX = (
    "cinematic colour grade, shallow depth of field, photorealistic, "
    "35mm film look, natural motion, no text, no watermark"
)


def _stable_seed(text: str) -> int:
    """Hash-based seed so expansion is reproducible across processes.

    (Python's builtin hash() is salted per-process unless PYTHONHASHSEED is fixed;
    md5 is not, so the same short prompt always expands the same way.)
    """
    return int(hashlib.md5(text.strip().lower().encode("utf-8")).hexdigest(), 16)


def expand_prompt(short_prompt: str, variant: int = 0) -> str:
    """Deterministically expand a short prompt into a long-style one.

    variant: bump this (0, 1, 2, ...) to get a different-but-still-deterministic
    expansion of the same short prompt, e.g. for a multi-seed sweep.
    """
    rng = random.Random(_stable_seed(short_prompt) + variant)
    lighting = rng.choice(_LIGHTING)
    motion = rng.choice(_MOTION)
    camera = rng.choice(_CAMERA)
    core = short_prompt.strip().rstrip(".")
    return f"{core}, {lighting}, {motion}, {camera}, {_STYLE_SUFFIX}"


def expansion_stats(short_prompt: str, expanded_prompt: str) -> dict:
    sw, ew = len(short_prompt.split()), len(expanded_prompt.split())
    return {
        "short_words": sw,
        "expanded_words": ew,
        "expansion_ratio": round(ew / sw, 2) if sw else None,
    }
