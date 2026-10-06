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


# ---------------------------------------------------------------------------------------
# Motion-aware expansion.
#
# Run 2 showed the distilled 2B freezing on a calm prompt, and the generic templates above can
# make that WORSE: _MOTION/_CAMERA include "almost imperceptible frame to frame" and "a static
# locked-off frame, no camera movement". This expander first checks whether the prompt already
# carries a motion cue; if not it injects an *active* motion + camera clause, written in the
# chronological "subject action, then camera" order Lightricks' prompting guidance recommends.
# ---------------------------------------------------------------------------------------
import re

# (?<![a-z]) = "not preceded by a letter": a word-START anchor, so "pan" matches "pans" but not
# "expanded"/"japan", "run" matches "running" but not "grunge".
_MOTION_CUE = re.compile(
    r"(?<![a-z])(mov\w*|walk\w*|run\w*|flow\w*|drift\w*|sway\w*|ripple\w*|rotat\w*|spin\w*|"
    r"pan|pans|panning|dolly\w*|track\w*|zoom\w*|fly\w*|flies|glid\w*|wav\w*|swirl\w*|rush\w*|"
    r"speed\w*|race\w*|racing|drive\w*|driving|jump\w*|danc\w*|swim\w*|fall\w*|rise\w*|rising|"
    r"bloom\w*|blow\w*|billow\w*|crash\w*|roll\w*|orbit\w*|push\w*|pull\w*|travel\w*)", re.I)

_ACTIVE_MOTION = [
    "the grass and leaves sway and ripple continuously in a steady wind, clouds drifting across the sky",
    "everything in the scene is in gentle but clearly visible motion, subjects moving at an even pace",
    "the main subject moves steadily through the frame while the background shifts with parallax",
    "water, foliage and light shimmer and flow continuously, with smooth uninterrupted movement",
]
_ACTIVE_CAMERA = [
    "the camera slowly dollies forward in one smooth continuous move",
    "the camera tracks steadily to the right, keeping the subject in frame",
    "the camera glides in a slow arc around the subject",
    "the camera pushes in steadily with a slight upward tilt",
]


def has_motion_cue(prompt: str) -> bool:
    return bool(_MOTION_CUE.search(prompt))


def motion_aware_expand(short_prompt: str, variant: int = 0) -> str:
    """Add detail like expand_prompt, but guarantee an active motion + camera clause.
    If the prompt already describes motion we keep its wording and only add camera + style."""
    rng = random.Random(_stable_seed(short_prompt) + 7919 + variant)
    core = short_prompt.strip().rstrip(".")
    parts = [core]
    if not has_motion_cue(core):
        parts.append(rng.choice(_ACTIVE_MOTION))
    parts.append(rng.choice(_ACTIVE_CAMERA))
    parts.append(rng.choice(_LIGHTING))
    parts.append(_STYLE_SUFFIX)
    return ", ".join(parts)
