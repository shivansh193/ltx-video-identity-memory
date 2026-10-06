from ltx_baseline.prompt_expansion import expand_prompt, expansion_stats


def test_expansion_is_deterministic():
    a = expand_prompt("sunny green hills, gentle wind")
    b = expand_prompt("sunny green hills, gentle wind")
    assert a == b


def test_expansion_adds_substantial_detail():
    short = "sunny green hills, gentle wind"
    expanded = expand_prompt(short)
    stats = expansion_stats(short, expanded)
    assert stats["short_words"] == 5
    assert stats["expanded_words"] >= stats["short_words"] * 3
    assert stats["expansion_ratio"] >= 3.0


def test_expansion_preserves_the_original_subject():
    short = "a red sports car on a coastal road"
    expanded = expand_prompt(short)
    assert expanded.startswith(short)


def test_variant_changes_the_expansion_but_stays_deterministic():
    short = "a lighthouse at dusk"
    v0a = expand_prompt(short, variant=0)
    v0b = expand_prompt(short, variant=0)
    v1 = expand_prompt(short, variant=1)
    assert v0a == v0b
    assert v0a != v1
    assert v1.startswith(short)


def test_different_prompts_get_different_expansions():
    # Guards against a constant-output bug (e.g. the hash seed not depending on the input).
    e1 = expand_prompt("a lighthouse at dusk")
    e2 = expand_prompt("a dog running on a beach")
    assert e1 != e2


# ------------------------------------------------------------------ motion-aware expansion
import pytest

from ltx_baseline.prompt_expansion import has_motion_cue, motion_aware_expand


@pytest.mark.parametrize("prompt,expected", [
    ("sunny green hills, gentle wind", False),
    ("a red car speeds along a coastal road", True),
    ("waves crash on the shore", True),
    ("the camera pans left", True),
    ("an expanded view of Japan", False),      # 'pan' inside a word must not count
    ("grunge texture", False),                  # 'run' inside a word must not count
])
def test_motion_cue_detection_uses_word_starts(prompt, expected):
    assert has_motion_cue(prompt) is expected


def test_motion_aware_expansion_injects_motion_only_when_missing():
    calm = motion_aware_expand("sunny green hills, gentle wind")
    assert calm.startswith("sunny green hills, gentle wind")
    assert has_motion_cue(calm) and "camera" in calm
    moving = motion_aware_expand("a red car speeds along a coastal road")
    assert moving.startswith("a red car speeds along a coastal road, the camera")   # kept, no extra motion clause


def test_motion_aware_expansion_never_asks_for_stillness():
    for p in ["a quiet lake", "sunny green hills, gentle wind", "a lighthouse at dusk"]:
        for v in range(8):
            out = motion_aware_expand(p, variant=v).lower()
            assert "static" not in out and "imperceptible" not in out


def test_motion_aware_is_deterministic():
    assert motion_aware_expand("a quiet lake") == motion_aware_expand("a quiet lake")
