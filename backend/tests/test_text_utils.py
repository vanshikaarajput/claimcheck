from text_utils import (
    clean_claim_text,
    content_terms,
    fix_typos,
    required_terms,
    split_sentences,
    stem,
)


def test_clean_claim_text_strips_wrapping_quotes():
    assert clean_claim_text('"water boils at 100 degree celcius"') == (
        "water boils at 100 degree celcius"
    )
    assert clean_claim_text("  \u201cWater boils\u201d  ") == "Water boils"
    assert clean_claim_text("It's fine") == "It's fine"


def test_fix_typos():
    assert fix_typos("100 degrees Celcius") == "100 degrees celsius"


def test_stem_groups_word_forms():
    assert stem("boils") == stem("boiling") == stem("boiled") == "boil"
    assert stem("freezes") == stem("freezing") == stem("freeze")


def test_subject_terms_drop_property_and_conditions():
    assert content_terms(
        "Water boils at 100 degrees Celsius at sea level", subject_only=True
    ) == {"water"}


def test_required_terms():
    assert required_terms(0) == 0
    assert required_terms(1) == 1
    assert required_terms(2) == 2
    assert required_terms(5) == 3


def test_split_sentences_keeps_abbreviations_together():
    text = "Water boils at 100 \u00b0C, e.g. at sea level. It freezes at 0 \u00b0C."
    assert len(split_sentences(text)) == 2
