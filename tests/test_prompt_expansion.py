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
