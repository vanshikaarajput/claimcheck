"""
Deterministic evaluator tests. Ollama is replaced by a function that fails the
test if it is ever called, so these cases prove the RULES decide the outcome.
"""

import httpx
import pytest

import evidence_llm_evaluator as ev


@pytest.fixture(autouse=True)
def reset_state():
    ev.reset_ollama_state()
    yield
    ev.reset_ollama_state()


@pytest.fixture
def no_llm(monkeypatch):
    def _fail(claim, sentence):
        raise AssertionError(f"LLM must not be called for: {sentence}")

    monkeypatch.setattr(ev, "evaluate_with_ollama", _fail)


def judge(claim, sentence):
    return ev.evaluate_sentence_with_llm(claim, sentence)


BOIL = "Water boils at 100 \u00b0C at 1 atm pressure."
FREEZE = "Water freezes at 100 \u00b0C at 1 atm pressure."
UNIVERSAL = "Water always boils at exactly 100 degrees Celsius at every altitude."


# ---------- the reported bug ----------

BUG_CLAIM = '"water boils at 100 degree celcius"'

CELSIUS_HISTORY = (
    "Throughout the 19th and the first half of the 20th centuries, the scale "
    "was based on 0 \u00b0C for the freezing point of water and 100 \u00b0C for "
    "the boiling point of water at 1 atm pressure."
)

ANDERS_REVERSED = (
    "In 1742, Swedish astronomer Anders Celsius (1701\u20131744) created a "
    "temperature scale that was the reverse of the modern Celsius scale, in "
    "which 0 represented the boiling point of water, while 100 represented "
    "the freezing point of water."
)


def test_reported_bug_historical_sentence_is_not_a_contradiction(no_llm):
    result = judge(BUG_CLAIM, CELSIUS_HISTORY)
    assert result["classification"] != "CONTRADICT"
    assert result["strength"] == "WEAK"
    assert result["tag"] == "historical"


def test_reversed_original_proposal_is_irrelevant(no_llm):
    result = judge(BUG_CLAIM, ANDERS_REVERSED)
    assert result["classification"] == "IRRELEVANT"
    assert result["tag"] == "historical"


def test_typo_quotes_and_singular_degree_still_match(no_llm):
    result = judge(
        BUG_CLAIM,
        "At standard atmospheric pressure, water boils at 100 \u00b0C (212 \u00b0F).",
    )
    assert (result["classification"], result["strength"]) == ("SUPPORT", "DIRECT")


# ---------- required case 1 ----------

def test_case1_boils_at_100_supported(no_llm):
    result = judge(BOIL, "At standard atmospheric pressure, water boils at 100 \u00b0C.")
    assert (result["classification"], result["strength"]) == ("SUPPORT", "DIRECT")


def test_boiling_point_given_in_fahrenheit_supports_celsius_claim(no_llm):
    result = judge(BOIL, "Water boils at 212 \u00b0F at sea level.")
    assert result["classification"] == "SUPPORT"


def test_slightly_precise_value_still_supports(no_llm):
    result = judge("Water boils at 100 degrees Celsius.", "Water boils at 99.97 \u00b0C at 1 atm.")
    assert result["classification"] == "SUPPORT"


# ---------- required case 2 ----------

def test_case2_freezes_at_100_contradicted(no_llm):
    result = judge(
        FREEZE,
        "At standard atmospheric pressure, the normal freezing point of water is 0 \u00b0C.",
    )
    assert (result["classification"], result["strength"]) == ("CONTRADICT", "DIRECT")


# ---------- required case 3 ----------

@pytest.mark.parametrize(
    "sentence",
    [
        "At higher altitudes the boiling point of water is lower because atmospheric pressure decreases.",
        "The boiling point of a liquid varies with the surrounding pressure.",
        "At the summit of Mount Everest, water boils at about 68 \u00b0C.",
    ],
)
def test_case3_universal_claim_contradicted(no_llm, sentence):
    result = judge(UNIVERSAL, sentence)
    assert result["classification"] == "CONTRADICT"
    assert result["strength"] in {"DIRECT", "STRONG"}


def test_universal_claim_not_supported_by_one_condition(no_llm):
    result = judge(UNIVERSAL, "Water boils at 100 \u00b0C at sea level.")
    assert result["classification"] == "IRRELEVANT"


# ---------- required case 5 : history vs present ----------

def test_case5_mixed_sentence_uses_current_part(no_llm):
    result = judge(
        BUG_CLAIM,
        "Originally Celsius set 0 for boiling and 100 for freezing, but today "
        "water boils at 100 \u00b0C at 1 atm.",
    )
    assert (result["classification"], result["strength"]) == ("SUPPORT", "DIRECT")


def test_case5_historical_value_does_not_contradict_present_claim(no_llm):
    result = judge(
        BUG_CLAIM,
        "In 1700 water was believed to boil at 60 \u00b0C, an estimate that was "
        "later replaced.",
    )
    assert result["classification"] != "CONTRADICT"


# ---------- misleading keyword / context matches ----------

def test_other_subject_is_not_a_contradiction(no_llm):
    result = judge(BUG_CLAIM, "Ethanol boils at 78 \u00b0C at 1 atm.")
    assert result["classification"] == "IRRELEVANT"


def test_altitude_value_does_not_contradict_unqualified_claim(no_llm):
    result = judge(BUG_CLAIM, "At the summit of Mount Everest, water boils at about 68 \u00b0C.")
    assert result["classification"] == "IRRELEVANT"
    assert result["tag"] == "condition_mismatch"


def test_sea_level_claim_vs_high_altitude_evidence_is_irrelevant(no_llm):
    result = judge(
        "Water boils at 100 \u00b0C at sea level.",
        "Water boils at 93 \u00b0C at high altitude.",
    )
    assert result["classification"] == "IRRELEVANT"


def test_freezing_point_does_not_contradict_boiling_claim(no_llm):
    result = judge(BUG_CLAIM, "The freezing point of water is 0 \u00b0C.")
    assert result["classification"] != "CONTRADICT"


def test_title_or_album_mention_is_not_proof(no_llm):
    result = judge(BUG_CLAIM, "Boiling Point is the third studio album by a band.")
    assert result["classification"] == "IRRELEVANT"


def test_unrelated_sentence_is_off_topic(no_llm):
    result = judge("The Eiffel Tower is located in Paris.", "Water boils at 100 \u00b0C at sea level.")
    assert (result["classification"], result["tag"]) == ("IRRELEVANT", "off_topic")


def test_myth_sentence_about_something_else_is_not_a_rule_contradiction():
    # The rules must NOT call this a contradiction; it is left to the
    # semantic fallback (None), which is told to treat it as irrelevant.
    assert ev.deterministic_evaluation(
        ev.clean_claim_text(BUG_CLAIM),
        "The myth that adding salt makes water boil faster was debunked.",
    ) is None


def test_explicit_debunking_of_the_claim_itself_contradicts(no_llm):
    result = judge(
        "Lightning never strikes the same place twice.",
        "The idea that lightning never strikes the same place twice is false.",
    )
    assert result["classification"] == "CONTRADICT"


def test_near_miss_is_not_decisive(no_llm):
    result = judge("Water boils at 100 degrees Celsius.", "Water boils at 97 \u00b0C at 1 atm.")
    assert result["strength"] == "WEAK"


def test_exact_claim_with_different_value_contradicts(no_llm):
    result = judge(
        "Water boils at exactly 90 degrees Celsius at sea level.",
        "Water boils at 100 \u00b0C at sea level.",
    )
    assert result["classification"] == "CONTRADICT"


# ---------- regression: substring bugs in the old code ----------

def test_small_is_not_the_word_all(no_llm):
    assert not ev.has_universal_scope("A small bird eats seeds")
    assert ev.has_universal_scope("All birds eat seeds")


def test_men_is_not_inside_women(no_llm):
    assert ev.are_conditions_conflicting("Women live longer", "Men live shorter")
    assert not ev.are_conditions_conflicting("Women live longer", "Women live to 80")


def test_negated_claim_is_left_to_the_semantic_fallback():
    assert ev.deterministic_evaluation(
        "Water does not boil at 100 degrees Celsius.",
        "Water boils at 100 \u00b0C at 1 atm.",
    ) is None


def test_universal_counterexample_sleep_example(no_llm):
    result = judge(
        "All humans need exactly 8 hours of sleep.",
        "Some adults function well with less than 8 hours of sleep.",
    )
    assert result["classification"] == "CONTRADICT"


# ---------- result shape ----------

@pytest.mark.parametrize(
    "claim,sentence",
    [
        (BOIL, "At standard atmospheric pressure, water boils at 100 \u00b0C."),
        (BOIL, ""),
        ("", "Water boils at 100 \u00b0C."),
        (BOIL, "Completely unrelated text about football."),
    ],
)
def test_every_result_has_required_fields(no_llm, claim, sentence):
    result = judge(claim, sentence)
    assert result["classification"] in {"SUPPORT", "CONTRADICT", "IRRELEVANT"}
    assert result["strength"] in {"DIRECT", "STRONG", "WEAK"}
    assert isinstance(result["reason"], str) and result["reason"]
    if result["classification"] == "IRRELEVANT":
        assert result["strength"] == "WEAK"


# ---------- Ollama semantic fallback (required case 6 + validation) ----------

AMBIGUOUS = "Boiling water is used to sterilise surgical instruments."
NONNUMERIC_CLAIM = "Boiling water sterilises surgical instruments."


class FakeResponse:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError(
                "error", request=httpx.Request("POST", "http://x"), response=self
            )

    def json(self):
        return self._payload


def llm_returns(monkeypatch, text):
    monkeypatch.setattr(
        ev.httpx, "post", lambda *a, **k: FakeResponse({"response": text})
    )


def test_ambiguous_sentence_goes_to_llm_and_is_validated(monkeypatch):
    llm_returns(
        monkeypatch,
        '{"classification": "support", "strength": "STRONG", "reason": "Explicit."}',
    )
    result = judge(NONNUMERIC_CLAIM, AMBIGUOUS)
    assert result["method"] == "llm"
    assert result["classification"] == "SUPPORT"
    assert result["strength"] == "STRONG"


def test_numeric_claim_supported_by_sentence_without_number_is_weak(monkeypatch):
    llm_returns(
        monkeypatch,
        '{"classification": "SUPPORT", "strength": "STRONG", "reason": "x"}',
    )
    assert judge(BUG_CLAIM, AMBIGUOUS)["strength"] == "WEAK"


def test_llm_can_never_return_direct_strength(monkeypatch):
    llm_returns(monkeypatch, '{"classification": "SUPPORT", "strength": "DIRECT", "reason": "x"}')
    assert judge(NONNUMERIC_CLAIM, AMBIGUOUS)["strength"] == "STRONG"


def test_hedged_sentence_is_capped_to_weak(monkeypatch):
    llm_returns(monkeypatch, '{"classification": "SUPPORT", "strength": "STRONG", "reason": "x"}')
    result = judge(
        NONNUMERIC_CLAIM,
        "Boiling water might possibly be used to sterilise surgical instruments.",
    )
    assert result["strength"] == "WEAK"


@pytest.mark.parametrize(
    "text",
    [
        "not json at all",
        "[1, 2, 3]",
        '{"reason": "no classification"}',
        '{"classification": "MAYBE", "strength": "STRONG", "reason": "x"}',
        "",
    ],
)
def test_malformed_llm_output_is_a_safe_fallback(monkeypatch, text):
    llm_returns(monkeypatch, text)
    result = judge(BUG_CLAIM, AMBIGUOUS)
    assert result["classification"] == "IRRELEVANT"
    assert result["strength"] == "WEAK"
    assert result["method"] == "fallback"
    assert result["llm_error"] == "invalid_response"


def test_missing_reason_and_strength_get_defaults(monkeypatch):
    llm_returns(monkeypatch, '{"classification": "CONTRADICT"}')
    result = judge(BUG_CLAIM, AMBIGUOUS)
    assert result["classification"] == "CONTRADICT"
    assert result["strength"] == "WEAK"
    assert result["reason"]


def test_json_wrapped_in_text_is_still_parsed(monkeypatch):
    llm_returns(
        monkeypatch,
        'Sure! {"classification": "IRRELEVANT", "strength": "WEAK", "reason": "n/a"} done',
    )
    assert judge(BUG_CLAIM, AMBIGUOUS)["classification"] == "IRRELEVANT"


def test_case6_ollama_timeout_is_a_safe_fallback(monkeypatch):
    def boom(*a, **k):
        raise httpx.ReadTimeout("timed out")

    monkeypatch.setattr(ev.httpx, "post", boom)
    result = judge(BUG_CLAIM, AMBIGUOUS)
    assert result["classification"] == "IRRELEVANT"
    assert result["method"] == "fallback"
    assert result["llm_error"] == "timeout"


def test_case6_ollama_not_running_is_a_safe_fallback(monkeypatch):
    def boom(*a, **k):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(ev.httpx, "post", boom)
    result = judge(BUG_CLAIM, AMBIGUOUS)
    assert result["method"] == "fallback"
    assert result["llm_error"] == "unavailable"


def test_http_error_is_a_safe_fallback(monkeypatch):
    monkeypatch.setattr(
        ev.httpx, "post", lambda *a, **k: FakeResponse({}, status=500)
    )
    assert judge(BUG_CLAIM, AMBIGUOUS)["llm_error"] == "http_error"


def test_unexpected_exception_is_a_safe_fallback(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("weird")

    monkeypatch.setattr(ev.httpx, "post", boom)
    assert judge(BUG_CLAIM, AMBIGUOUS)["llm_error"] == "error"


def test_circuit_breaker_stops_repeated_slow_calls(monkeypatch):
    calls = []

    def boom(*a, **k):
        calls.append(1)
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(ev.httpx, "post", boom)

    for _ in range(5):
        ev.evaluate_with_ollama(BUG_CLAIM, AMBIGUOUS + str(len(calls)))

    assert len(calls) == 1


def test_llm_budget_is_respected(no_llm):
    result = ev.evaluate_sentence_with_llm(BUG_CLAIM, AMBIGUOUS, allow_llm=False)
    assert result["method"] == "skipped"
    assert result["classification"] == "IRRELEVANT"


def test_llm_results_are_cached(monkeypatch):
    calls = []

    def post(*a, **k):
        calls.append(1)
        return FakeResponse(
            {"response": '{"classification": "IRRELEVANT", "strength": "WEAK", "reason": "x"}'}
        )

    monkeypatch.setattr(ev.httpx, "post", post)
    judge(BUG_CLAIM, AMBIGUOUS)
    judge(BUG_CLAIM, AMBIGUOUS)
    assert len(calls) == 1


def test_used_to_in_present_tense_text_is_not_historical(no_llm):
    result = judge(
        BOIL,
        "Under normal atmospheric pressure water boils at 100 \u00b0C, a fact used to calibrate thermometers.",
    )
    assert (result["classification"], result["strength"]) == ("SUPPORT", "DIRECT")
